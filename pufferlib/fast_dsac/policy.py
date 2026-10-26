"""Inference wrapper: native actor sampling, frozen observation statistics."""
import torch
from torch import nn
from torch.amp import autocast

from .architecture import ARCHITECTURES, checkpoint_model_spec, validate_selection
from .checkpoint import read_checkpoint, resolve_path, validate_spaces
from .config import BaseArgs
from .networks import Actor
from .utils import EmpiricalNormalization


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
        self.amp_enabled = args.amp and self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
        n_obs = checkpoint["spaces"]["observation_shape"][0]
        n_act = checkpoint["spaces"]["action_shape"][0]
        actor_cls, encoder_kwargs = Actor, {}
        if spec["architecture"] == ARCHITECTURES["drive"]:
            from .drive_networks import DriveActor
            actor_cls = DriveActor
            encoder_kwargs["encoder_config"] = spec["actor_encoder"]
        self.actor = actor_cls(n_obs=n_obs, n_act=n_act, num_envs=args.num_envs,
                           hidden_dim=args.actor_hidden_dim, std_min=args.std_min,
                           std_max=args.std_max, log_std_init=args.log_std_init, device=self.device,
                           **encoder_kwargs)
        self.normalizer = (EmpiricalNormalization(shape=n_obs, device=self.device)
                           if args.obs_normalization else nn.Identity())
        self.actor.load_state_dict(checkpoint["modules"]["actor"], strict=True)
        self.normalizer.load_state_dict(checkpoint["modules"]["obs_normalizer"], strict=True)
        self.eval()

    @torch.no_grad()
    def act(self, observations, state=None, deterministic=None):
        mean = self.mode == "mean" if deterministic is None else deterministic
        with autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
            # eval() freezes the native normalizer; sampling calls the upstream actor directly.
            actions, _ = self.actor.get_actions(self.normalizer(observations), is_deterministic=mean)
        return actions.float()


def load_policy(config, vecenv):
    checkpoint = read_checkpoint(resolve_path(config))
    validate_spaces(checkpoint, vecenv.driver_env)
    validate_selection(config.get("fastdsac_network"), checkpoint_model_spec(checkpoint))
    return FastDSACPolicy(checkpoint, config["train"]["device"],
                          config.get("fastdsac_eval_mode", "stochastic"))
