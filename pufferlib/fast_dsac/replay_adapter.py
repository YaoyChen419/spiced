"""One-step SPiCED validity metadata around the native replay storage.

Draws and gathers follow upstream SimpleReplayBuffer.sample; only platform
placeholder rows are removed before the unchanged learner consumes the batch.
See the adjacent LICENSE for the native replay's retained notices.
"""
import torch
from tensordict import TensorDict

from .utils import SimpleReplayBuffer


class DriveReplay(SimpleReplayBuffer):
    def __init__(self, num_agents, buffer_size, n_obs, n_act, gamma, device):
        super().__init__(num_agents, buffer_size, n_obs, n_act, n_obs,
                         n_steps=1, gamma=gamma, device=device)
        self.valid = torch.zeros((num_agents, buffer_size), dtype=torch.bool, device=device)
        self.last_sampled = 0

    @torch.no_grad()
    def extend(self, data, valid):
        slot = self.ptr % self.buffer_size
        super().extend(data)
        self.valid[:, slot] = valid

    @torch.no_grad()
    def sample(self, batch_size, *, return_locations=False):
        indices = torch.randint(
            0, min(self.buffer_size, self.ptr), (self.n_env, batch_size), device=self.device,
        )
        obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
        act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)
        observations = torch.gather(self.observations, 1, obs_indices).reshape(self.n_env * batch_size, self.n_obs)
        next_observations = torch.gather(self.next_observations, 1, obs_indices).reshape(self.n_env * batch_size, self.n_obs)
        actions = torch.gather(self.actions, 1, act_indices).reshape(self.n_env * batch_size, self.n_act)
        rewards = torch.gather(self.rewards, 1, indices).reshape(self.n_env * batch_size)
        dones = torch.gather(self.dones, 1, indices).reshape(self.n_env * batch_size)
        truncations = torch.gather(self.truncations, 1, indices).reshape(self.n_env * batch_size)
        effective_n_steps = torch.ones_like(dones)
        data = TensorDict({
            "observations": observations, "actions": actions,
            "next": {
                "observations": next_observations, "rewards": rewards,
                "dones": dones, "truncations": truncations,
                "effective_n_steps": effective_n_steps,
            },
        }, batch_size=[self.n_env * batch_size], device=self.device)
        self.last_sampled = data.numel()
        valid = torch.gather(self.valid, 1, indices).reshape(self.n_env * batch_size)
        # No rejection-resampling, priorities, padding loss, or fixed-size refill.
        data = data[valid]
        if return_locations:
            agents = torch.arange(self.n_env, device=self.device)[:, None].expand_as(indices)
            locations = torch.stack((agents.reshape(-1)[valid], indices.reshape(-1)[valid]), dim=1)
            return data, locations
        return data
