"""SPiCED data/config/checkpoint adapter; learning runs in native/ upstream source."""
import math
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import torch
from .native.agent import (_init_flashsac_networks, _update_networks,
                           _build_truncated_zeta_cdf, _sample_flashsac_actions, _resolve_compile_mode)
from .native.reward_normalization import RewardNormalizer

UPSTREAM_COMMIT = "87edc9061150ae9e962dd84e6544e27a1554b3ab"


@dataclass
class Config:
    gamma: float = 0.99
    learning_rate: float = 3e-4
    end_learning_rate: float = 1.5e-4
    decay_updates: int = 1_000_000
    warmup_updates: int = 1
    actor_period: int = 2
    tau: float = 0.01
    initial_temperature: float = 0.01
    target_sigma: float = 0.15
    normalize_reward: bool = True
    use_amp: bool = True
    compile: bool = False
    compile_mode: str = "auto"



class Learner:
    def __init__(self, env, num_agents, config=None, device="cuda"):
        self.config = cfg = config or Config()
        self.device = torch.device(device)
        if cfg.actor_period < 1 or not 0 < cfg.tau <= 1 or cfg.decay_updates < 1:
            raise ValueError("Invalid FlashSAC update configuration")
        self.amp = cfg.use_amp and self.device.type == "cuda"
        action_dim = env.single_action_space.shape[0]
        # Configuration-name mapping only; initialization/optimizers/schedulers run upstream.
        self.native_config = SimpleNamespace(
            learning_rate_init=cfg.learning_rate, learning_rate_peak=cfg.learning_rate,
            learning_rate_end=cfg.end_learning_rate, learning_rate_warmup_step=cfg.warmup_updates,
            learning_rate_decay_step=cfg.decay_updates,
            actor_num_blocks=2, actor_hidden_dim=128, actor_bc_alpha=0.0,
            critic_num_blocks=2, critic_hidden_dim=256, critic_num_bins=101,
            critic_min_v=-5.0, critic_max_v=5.0, critic_target_update_tau=cfg.tau,
            temp_initial_value=cfg.initial_temperature,
            temp_target_entropy=0.5 * action_dim * math.log(2 * math.pi * math.e * cfg.target_sigma**2),
            gamma=cfg.gamma, n_step=1, use_amp=self.amp, use_compile=cfg.compile,
            compile_mode=_resolve_compile_mode(cfg.compile_mode))
        self.networks = _init_flashsac_networks(256, 256, action_dim, self.native_config, self.device, env)
        actor, critic, target, temperature = self.networks
        # Stable module state keys independent of the torch.compile execution wrapper.
        self.actor, self.critic, self.target, self.temperature = (
            getattr(bundle.network, "_orig_mod", bundle.network) for bundle in self.networks)
        self.optimizers = [bundle.optimizer for bundle in (actor, critic, temperature)]
        self.schedulers = [bundle.scheduler for bundle in (actor, critic, temperature)]
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp)
        self.normalizer = RewardNormalizer(cfg.gamma, 5.0, True, self.device)
        self.normalizer.G_r = torch.zeros(num_agents, device=self.device)
        self.update_step = 0
        self.actor_samples = self.critic_samples = 0
        self.h = torch.zeros(num_agents, 256, device=self.device)
        self.c = torch.zeros_like(self.h)
        self.noise = torch.randn(num_agents, action_dim, device=self.device)
        self.noise_count = torch.tensor(0, dtype=torch.int32, device=self.device)
        self.noise_n = torch.ones_like(self.noise_count)
        self.zeta_cdf = _build_truncated_zeta_cdf(mu=2.0, max_n=16).to(self.device)

    @torch.no_grad()
    def act(self, observations, agent_ids, memory_starts):
        ids = torch.as_tensor(agent_ids, device=self.device)
        starts = torch.as_tensor(memory_starts, device=self.device)
        h, c = self.h[ids].clone(), self.c[ids].clone()
        h[starts] = 0
        c[starts] = 0
        obs = torch.as_tensor(observations, device=self.device, dtype=torch.float32)
        h, c = self.actor.memory.step(obs, (h, c))
        self.h[ids], self.c[ids] = h, c
        # Keep the upstream full-vector noise clock; only returned IDs are sent to Drive.
        self.noise, actions, self.noise_count, self.noise_n = _sample_flashsac_actions(
            actor=self.networks[0], noise=self.noise, observations=self.h, temperature=1.0,
            cur_count=self.noise_count, cur_n=self.noise_n, zeta_cdf=self.zeta_cdf)
        return actions[ids].cpu().numpy()

    @torch.no_grad()
    def observe(self, batch):
        if not self.config.normalize_reward or not len(batch["agent_ids"]):
            return
        ids = torch.as_tensor(batch["agent_ids"], device=self.device)
        valid = torch.as_tensor(batch["valid"], device=self.device)
        truncated = torch.as_tensor(batch["truncated"], device=self.device)
        self.normalizer.G_r[ids[~valid & truncated]] = 0
        ids = ids[valid]
        if not len(ids):
            return
        reward = torch.as_tensor(batch["rewards"], device=self.device)[valid]
        terminated = torch.as_tensor(batch["terminated"], device=self.device)[valid]
        # Gather/scatter is the asynchronous-ID interface; statistics update is upstream.
        all_returns = self.normalizer.G_r
        self.normalizer.G_r = all_returns[ids]
        try:
            self.normalizer.update_reward_stats(reward, terminated, truncated[valid])
            all_returns[ids] = self.normalizer.G_r
        finally:
            self.normalizer.G_r = all_returns

    def _batch(self, sample):
        observations = torch.as_tensor(sample["observations"], device=self.device)
        following = torch.as_tensor(sample["next_observations"], device=self.device)
        mask = torch.as_tensor(sample["mask"], device=self.device, dtype=torch.bool)
        if not mask.any():
            raise ValueError("An update requires valid learning positions")
        rewards = torch.as_tensor(sample["rewards"], device=self.device)[mask]
        if self.config.normalize_reward:
            rewards = self.normalizer.normalize_rewards(rewards)
        batch = dict(observation=observations[mask], next_observation=following[mask],
                     actor_observation=observations[mask], actor_next_observation=following[mask],
                     action=torch.as_tensor(sample["actions"], device=self.device)[mask],
                     reward=rewards, terminated=torch.as_tensor(sample["terminated"], device=self.device)[mask].float(),
                     _sequence_observations=observations, _sequence_next_observations=following,
                     _sequence_mask=mask)
        if sample.get("prioritized", False):
            weights = torch.as_tensor(sample["weights"], device=self.device, dtype=torch.float32)
            batch["_per_weights"] = weights[:, None].expand_as(mask)[mask]
        return batch

    def update(self, critic_sample, actor_sample=None):
        batch = self._batch(critic_sample)
        actor_batch = self._batch(actor_sample) if actor_sample is not None else None
        do_actor = self.update_step % self.config.actor_period == 0
        actor, critic, target, temperature = self.networks
        # The directly migrated upstream orchestrator calls the upstream update_* functions.
        values = _update_networks(batch, actor, critic, target, temperature, self.native_config,
                                  do_actor, self.device, self.scaler, actor_batch=actor_batch)
        mask = batch["_sequence_mask"]
        errors = torch.zeros_like(mask, dtype=torch.float32)
        per_kl = values.pop("critic/per_kl", None)
        if per_kl is not None:
            errors[mask] = per_kl
        self.update_step += 1
        self.critic_samples += int(mask.sum())
        if do_actor:
            self.actor_samples += int((actor_batch if actor_batch is not None else batch)["_sequence_mask"].sum())
        names = {"actor/loss": "losses/policy_loss", "actor/entropy": "losses/entropy",
                 "actor/mean_action": "data/mean_action", "temperature/value": "ent_coef",
                 "temperature/loss": "losses/temperature_loss", "critic/loss": "losses/critic_loss",
                 "critic/max_entropy_bonus": "data/max_entropy_bonus"}
        logs = {names[key]: float(value.detach()) for key, value in values.items()}
        logs.update({"learning_rate": self.optimizers[1].param_groups[0]["lr"],
                     "data/critic_updates": self.update_step, "data/amp_scale": self.scaler.get_scale()})
        for index, name in ((0, "actor"), (1, "critic")):
            logs[f"data/{name}_optimizer_steps"] = float(
                next(iter(self.optimizers[index].state.values()), {}).get("step", 0))
        return logs, errors.cpu().numpy()

    def state_dict(self):
        rms = self.normalizer.G_rms
        return dict(format="spiced-flashsac-v3", upstream=UPSTREAM_COMMIT, config=asdict(self.config),
            actor=self.actor.state_dict(), critic=self.critic.state_dict(), target=self.target.state_dict(),
            temperature=self.temperature.state_dict(), optimizers=[o.state_dict() for o in self.optimizers],
            schedulers=[s.state_dict() for s in self.schedulers], scaler=self.scaler.state_dict(),
            update_step=self.update_step, actor_samples=self.actor_samples, critic_samples=self.critic_samples,
            normalizer=dict(G_r=self.normalizer.G_r, G_r_max=self.normalizer.G_r_max,
                            mean=rms.mean, var=rms.var, count=rms.count),
            runtime=dict(h=self.h, c=self.c, noise=self.noise, count=self.noise_count, n=self.noise_n))

    def load_state_dict(self, state):
        if state["format"] != "spiced-flashsac-v3" or state["upstream"] != UPSTREAM_COMMIT:
            raise ValueError("Training requires a v3 checkpoint from the directly migrated upstream update implementation")
        if state["config"] != asdict(self.config):
            raise ValueError("Training configuration differs from checkpoint")
        if state["runtime"]["h"].shape != self.h.shape:
            raise ValueError("Vehicle count differs from checkpoint runtime state")
        for name in ("actor", "critic", "target", "temperature"):
            getattr(self, name).load_state_dict(state[name])
        for optimizer, saved in zip(self.optimizers, state["optimizers"]):
            optimizer.load_state_dict(saved)
        for scheduler, saved in zip(self.schedulers, state["schedulers"]):
            scheduler.load_state_dict(saved)
        self.scaler.load_state_dict(state["scaler"])
        for name in ("update_step", "actor_samples", "critic_samples"):
            setattr(self, name, state[name])
        normalizer = state["normalizer"]
        self.normalizer.G_r = normalizer["G_r"].to(self.device)
        self.normalizer.G_r_max = normalizer["G_r_max"].to(self.device)
        for name in ("mean", "var", "count"):
            setattr(self.normalizer.G_rms, name, normalizer[name].to(self.device))
        for name, key in (("h", "h"), ("c", "c"), ("noise", "noise"),
                          ("noise_count", "count"), ("noise_n", "n")):
            setattr(self, name, state["runtime"][key].to(self.device))
