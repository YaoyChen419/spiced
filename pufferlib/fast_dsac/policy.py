"""Inference wrapper: native actor sampling, frozen observation statistics."""
import torch
from torch import nn
from torch.amp import autocast

from .settings import ARCHITECTURES, RECURRENT_ARCHITECTURES, SHARED_ARCHITECTURE, IDM_ARCHITECTURE, checkpoint_model_spec, validate_selection, validate_timeout_selection, memory_from_spec
from .checkpoint import read_checkpoint, resolve_path, validate_spaces
from .config import BaseArgs
from .networks import Actor
from .utils import EmpiricalNormalization


@torch.no_grad()
def recurrent_action(collect_actions, observations, state, *, deterministic=False):
    """Adapt the common (actions,h/c) interface to per-rollout inference state.

    The callable may use independent or shared memory. This adapter owns no
    network parameters and never resets memory on its own.
    """
    if not isinstance(state, dict):
        raise ValueError("Recurrent inference requires a per-rollout state dictionary")
    if ("lstm_h" in state) != ("lstm_c" in state):
        raise ValueError("Recurrent inference requires both h and c")
    memory = None if "lstm_h" not in state else (state["lstm_h"], state["lstm_c"])
    actions, (h, c) = collect_actions(observations, memory, is_deterministic=deterministic)
    state["lstm_h"], state["lstm_c"] = h.float(), c.float()
    return actions.float()


class FastDSACPolicy(nn.Module):
    is_continuous = True

    def __init__(self, checkpoint, device, mode="stochastic"):
        super().__init__()
        if mode not in ("stochastic", "mean"):
            raise ValueError("FastDSAC evaluation mode must be stochastic or mean")
        self.mode = mode
        self.device = torch.device(device)
        torch.set_float32_matmul_precision("high")
        args = BaseArgs(**checkpoint["args"])
        spec = checkpoint_model_spec(checkpoint)
        self.model_spec = spec
        self.is_recurrent = spec["architecture"] in RECURRENT_ARCHITECTURES
        self.amp_enabled = args.amp and self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
        n_obs = checkpoint["spaces"]["observation_shape"][0]
        n_act = checkpoint["spaces"]["action_shape"][0]
        self.uses_policy_mean = spec['architecture'] == IDM_ARCHITECTURE
        if self.uses_policy_mean:
            from .idm_models import IDMRecurrentPolicy
            self.actor = IDMRecurrentPolicy(args, spec, self.device)
        else:
            actor_cls, encoder_kwargs = Actor, {}
            if spec["architecture"] == ARCHITECTURES["drive"] or self.is_recurrent:
                from .models import DriveActor
                actor_cls = DriveActor
                if self.is_recurrent:
                    from .models import RecurrentActor
                    actor_cls = RecurrentActor
                    encoder_kwargs["memory_config"] = memory_from_spec(spec)["actor"]
                encoder_kwargs["encoder_config"] = spec["actor_encoder"]
            self.actor = actor_cls(n_obs=n_obs, n_act=n_act, num_envs=args.num_envs,
                               hidden_dim=args.actor_hidden_dim, std_min=args.std_min,
                               std_max=args.std_max, log_std_init=args.log_std_init, device=self.device,
                               **encoder_kwargs)
        if self.is_recurrent:
            self.hidden_size = self.actor.hidden_size
        self.normalizer = (EmpiricalNormalization(shape=n_obs, device=self.device)
                           if args.obs_normalization else nn.Identity())
        if self.uses_policy_mean:
            actor_state = {key: value for key, value in checkpoint['modules']['shared_model'].items()
                           if key.startswith(('memory.', 'actor_head.'))}
        elif spec["architecture"] == SHARED_ARCHITECTURE:
            # Construct only policy memory and heads, never inference Q/Target modules.
            saved = checkpoint["modules"]["shared_model"]
            actor_state = {key.removeprefix("actor_head."): value for key, value in saved.items()
                           if key.startswith(("memory.", "actor_head."))}
        else:
            actor_state = checkpoint["modules"]["actor"]
        self.actor.load_state_dict(actor_state, strict=True)
        self.normalizer.load_state_dict(checkpoint["modules"]["obs_normalizer"], strict=True)
        self.eval()

    @torch.no_grad()
    def act(self, observations, state=None, deterministic=None):
        mean = self.mode == "mean" if deterministic is None else deterministic
        with autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
            # eval() freezes the native normalizer; sampling calls the upstream actor directly.
            if self.uses_policy_mean:
                if not isinstance(state, dict) or ("lstm_h" in state) != ("lstm_c" in state):
                    raise ValueError("IDM inference requires a per-rollout state dictionary with paired h/c")
                memory = None if 'lstm_h' not in state else (state['lstm_h'], state['lstm_c'])
                actions, (h, c), policy_mean = self.actor.collect_actions_with_mean(
                    self.normalizer(observations), memory, is_deterministic=mean)
                state['lstm_h'], state['lstm_c'], state['policy_mean'] = h.float(), c.float(), policy_mean.float()
            elif self.is_recurrent:
                actions = recurrent_action(
                    self.actor.collect_actions, self.normalizer(observations),
                    state, deterministic=mean)
            else:
                actions, _ = self.actor.get_actions(self.normalizer(observations), is_deterministic=mean)
        return actions.float()


def load_policy(config, vecenv):
    checkpoint = read_checkpoint(resolve_path(config))
    validate_spaces(checkpoint, vecenv.driver_env)
    validate_selection(config.get("fastdsac_network"), checkpoint_model_spec(checkpoint))
    validate_timeout_selection(config, checkpoint)
    return FastDSACPolicy(checkpoint, config["train"]["device"],
                          config.get("fastdsac_eval_mode", "stochastic"))
