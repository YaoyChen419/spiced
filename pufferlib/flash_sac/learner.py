"""Native FlashSAC update equations behind the SPiCED recurrent data adapter."""
import copy
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from .models import Actor, Critic
from .native.network import FlashSACTemperature
from .native.reward_normalization import RewardNormalizer, _update_reward_stats
from .native.scheduler import warmup_cosine_decay_scheduler
from .native.targets import _compute_categorical_td_target, _select_min_q_log_probs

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


@torch.no_grad()
def project_weights(module):
    # Only native FlashSAC layers expose this method: never project Drive or LSTM weights.
    for child in module.modules():
        if hasattr(child, "normalize_parameters"):
            child.normalize_parameters()


class Learner:
    def __init__(self, env, num_agents, config=None, device="cuda"):
        self.config = cfg = config or Config()
        self.device = torch.device(device)
        if cfg.actor_period < 1 or not 0 < cfg.tau <= 1 or cfg.decay_updates < 1:
            raise ValueError("Invalid FlashSAC update configuration")
        self.actor = Actor(env).to(self.device)
        self.critic = Critic(env).to(self.device)
        project_weights(self.actor)
        project_weights(self.critic)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.temperature = FlashSACTemperature(cfg.initial_temperature).to(self.device)
        self.modules = (self.actor, self.critic, self.temperature)
        fused = self.device.type == "cuda"
        self.optimizers = [torch.optim.Adam(module.parameters(), lr=cfg.learning_rate, fused=fused)
                           for module in self.modules]
        schedule = warmup_cosine_decay_scheduler(cfg.learning_rate, cfg.learning_rate,
                    cfg.end_learning_rate, cfg.warmup_updates, cfg.decay_updates)
        self.schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, lambda step: schedule(step) / cfg.learning_rate)
                           for opt in self.optimizers]
        self.amp = cfg.use_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp)
        self.normalizer = RewardNormalizer(cfg.gamma, 5.0, True, self.device)
        self.normalizer.G_r = torch.zeros(num_agents, device=self.device)
        self.target_entropy = 0.5 * env.single_action_space.shape[0] * math.log(
            2 * math.pi * math.e * cfg.target_sigma**2)
        self.update_step = 0
        self.actor_samples = self.critic_samples = 0
        self.project_target = _compute_categorical_td_target
        self.select_min = _select_min_q_log_probs
        if cfg.compile:
            major, minor = (int(part) for part in torch.__version__.split(".")[:2])
            mode = cfg.compile_mode
            if mode == "auto":
                mode = "max-autotune" if (major, minor) >= (2, 9) else "reduce-overhead"
            # Compile native heads/kernels; platform sequence/state rules are unchanged.
            self.actor.head.compile(mode=mode)
            self.actor.head.get_mean_and_std = torch.compile(self.actor.head.get_mean_and_std, mode=mode)
            self.critic.values = torch.compile(self.critic.values, mode=mode)
            self.target.values = torch.compile(self.target.values, mode=mode)
            self.project_target = torch.compile(self.project_target, mode=mode)
            self.select_min = torch.compile(self.select_min, mode=mode)
        self.h = torch.zeros(num_agents, 256, device=self.device)
        self.c = torch.zeros_like(self.h)
        self.noise = torch.randn(num_agents, env.single_action_space.shape[0], device=self.device)
        self.noise_count = torch.tensor(0, dtype=torch.int32, device=self.device)
        self.noise_n = torch.ones_like(self.noise_count)
        ns = torch.arange(1, 17, dtype=torch.float32, device=self.device)
        pmf = ns.pow(-2.0)
        self.zeta_cdf = (pmf / pmf.sum()).cumsum(0)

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
        mean, std = self.actor.head.get_mean_and_std(h, training=False)
        # Upstream uses one scalar repeat schedule per vector interaction.
        # Only the noise cache is indexed by vehicle for the asynchronous interface.
        count, repeat = self.noise_count, self.noise_n
        reinit = (count == 0) | (count >= repeat)
        new_noise = torch.randn_like(self.noise)
        # Same truncated-zeta law and one common repeat draw per vector interaction as upstream.
        new_n = (torch.argmax((torch.rand((), device=self.device) < self.zeta_cdf).int()) + 1).int()
        # Refresh every slot together so asynchronously returned vehicles cannot keep stale noise.
        self.noise = torch.where(reinit, new_noise, self.noise)
        self.noise_n = torch.where(reinit, new_n, repeat)
        self.noise_count = torch.where(reinit, torch.zeros_like(count), count) + 1
        return torch.tanh(mean + std * self.noise[ids]).cpu().numpy()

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
        returns, maximum = _update_reward_stats(reward, terminated, truncated[valid],
            self.normalizer.G_r[ids], self.normalizer.G_r_max, self.config.gamma)
        self.normalizer.G_r[ids] = returns
        self.normalizer.G_r_max = maximum
        self.normalizer.G_rms.update(returns)

    def _batch(self, sample):
        return {k: torch.as_tensor(v, device=self.device) for k, v in sample.items()
                if k not in ("indices", "agent_ids", "probabilities")}

    def _step(self, loss, index, project=None):
        optimizer = self.optimizers[index]
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(optimizer)
        self.scaler.update()
        self.schedulers[index].step()
        if project is not None:
            project_weights(project)

    def update(self, critic_sample, actor_sample=None):
        cfg = self.config
        batch = self._batch(critic_sample)
        mask = batch["mask"].bool()
        if not mask.any():
            raise ValueError("An update requires valid learning positions")
        obs, following = batch["observations"], batch["next_observations"]
        logs = {}
        if self.update_step % cfg.actor_period == 0:
            actor_batch = self._batch(actor_sample if actor_sample is not None else critic_sample)
            amask = actor_batch["mask"].bool()
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                current, nxt = self.actor.memory.pairs(actor_batch["observations"], actor_batch["next_observations"])
                features = torch.cat((current[amask], nxt[amask]))
                actions_all, info = self.actor.head(features, training=True)
                actions, _ = actions_all.chunk(2)
                log_prob, _ = info["log_prob"].chunk(2)
                self.critic.requires_grad_(False)
                try:
                    qfeatures, _ = self.critic.pairs(actor_batch["observations"], actor_batch["next_observations"], amask)
                    qs, _ = self.critic.values(qfeatures, actions, training=False)
                    actor_loss = (self.temperature().detach() * log_prob - qs.min(0).values).mean()
                    entropy = -log_prob.mean()
                finally:
                    self.critic.requires_grad_(True)
            self._step(actor_loss, 0, self.actor)
            # Native temperature objective: alpha * (entropy - target_entropy), not log(alpha) loss.
            temperature_value = self.temperature().clone()
            temperature_loss = (temperature_value * (entropy.detach() - self.target_entropy)).mean()
            self.optimizers[2].zero_grad(set_to_none=True)
            temperature_loss.backward()
            self.optimizers[2].step()
            self.schedulers[2].step()
            self.actor_samples += int(amask.sum())
            logs.update({"losses/policy_loss": actor_loss.detach(), "losses/entropy": entropy.detach(),
                         "ent_coef": temperature_value.detach().squeeze(),
                         "losses/temperature_loss": temperature_loss.detach()})

        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            with torch.no_grad():
                _, actor_next = self.actor.memory.pairs(obs, following)
                next_actions, info = self.actor.head(actor_next[mask], training=False)
                next_actions = next_actions.clone()
                next_entropy = self.temperature() * info["log_prob"].clone()
                current_q, next_q = self.target.pairs(obs, following, mask)
                acts = torch.cat((batch["actions"][mask], next_actions))
                features = torch.cat((current_q, next_q), dim=1)
                tq, tinfo = self.target.values(features, acts, training=True)
                chosen = self.select_min(tq.chunk(2, dim=1)[1], tinfo["log_prob"].chunk(2, dim=1)[1])
                rewards = batch["rewards"][mask]
                if cfg.normalize_reward:
                    rewards = self.normalizer.normalize_rewards(rewards)
                targets = self.project_target(chosen, rewards, batch["terminated"][mask].float(),
                                              next_entropy, cfg.gamma, 101, -5.0, 5.0)
            current_q, next_q = self.critic.pairs(obs, following, mask)
            qs, qinfo = self.critic.values(torch.cat((current_q, next_q), dim=1), acts, training=True)
            log_probs = qinfo["log_prob"].chunk(2, dim=1)[0]
            ce = -(targets.unsqueeze(0) * log_probs).sum(-1)
            weights = batch["weights"].float()[:, None].expand_as(mask)[mask]
            critic_loss = (ce * weights.unsqueeze(0)).mean()
            # KL(target || prediction): entropy is subtracted only for detached PER priorities.
            target_entropy = -(targets.float() * targets.float().clamp_min(1e-30).log()).sum(-1)
            kl = (ce.mean(0) - target_entropy).clamp_min(0).detach().float()
        self._step(critic_loss, 1, self.critic)
        with torch.no_grad():
            # Native EMA updates parameters only. Target BN buffers update on its own cross-batch forward.
            torch._foreach_lerp_(list(self.target.parameters()), list(self.critic.parameters()), cfg.tau)
        self.update_step += 1
        self.critic_samples += int(mask.sum())
        errors = torch.zeros_like(mask, dtype=torch.float32)
        errors[mask] = kl
        logs.update({"losses/critic_loss": critic_loss.detach(), "data/max_entropy_bonus": next_entropy.max().detach(),
                     "learning_rate": self.optimizers[1].param_groups[0]["lr"],
                     "data/critic_updates": self.update_step, "data/amp_scale": self.scaler.get_scale()})
        for index, name in ((0, "actor"), (1, "critic")):
            # Adam's successful step counter excludes AMP-overflow skips.
            logs[f"data/{name}_optimizer_steps"] = next(iter(self.optimizers[index].state.values()), {}).get("step", 0)
        return {k: float(v) for k, v in logs.items()}, errors.cpu().numpy()

    def state_dict(self):
        rms = self.normalizer.G_rms
        return dict(format="spiced-flashsac-v2", upstream=UPSTREAM_COMMIT, config=asdict(self.config),
            actor=self.actor.state_dict(), critic=self.critic.state_dict(), target=self.target.state_dict(),
            temperature=self.temperature.state_dict(), optimizers=[o.state_dict() for o in self.optimizers],
            schedulers=[s.state_dict() for s in self.schedulers], scaler=self.scaler.state_dict(),
            update_step=self.update_step, actor_samples=self.actor_samples, critic_samples=self.critic_samples,
            normalizer=dict(G_r=self.normalizer.G_r, G_r_max=self.normalizer.G_r_max,
                            mean=rms.mean, var=rms.var, count=rms.count),
            runtime=dict(h=self.h, c=self.c, noise=self.noise, count=self.noise_count, n=self.noise_n))

    def load_state_dict(self, state):
        if state["format"] != "spiced-flashsac-v2" or state["upstream"] != UPSTREAM_COMMIT:
            raise ValueError("Training requires a v2 checkpoint: older runs used reward clipping/per-agent noise repeats")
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
