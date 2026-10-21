"""Shared platform components followed by the pinned native FlashSAC heads."""
import torch
from torch import nn
from pufferlib.models import LSTMWrapper
from pufferlib.ocean.torch import Drive
from .native.network import FlashSACActor, FlashSACDoubleCritic


class DriveMemory(nn.Module):
    def __init__(self, env):
        super().__init__()
        # Preserve the original constructor and wrapper initialization, then remove PPO heads.
        self.core = LSTMWrapper(env, Drive(env, input_size=64, hidden_size=256),
                                input_size=256, hidden_size=256)
        del self.core.policy.actor
        del self.core.policy.value_fn

    def step(self, obs, state):
        embedded = self.core.policy.encode_observations(obs)
        return self.core.cell(embedded, state)

    def pairs(self, obs, next_obs):
        """Zero-state fragments; each next state branches from the SAME preceding history."""
        batch, length, dim = obs.shape
        both = torch.cat((obs.reshape(-1, dim), next_obs.reshape(-1, dim)))
        embedded = self.core.policy.encode_observations(both)
        current, following = embedded.chunk(2)
        current = current.reshape(batch, length, -1)
        following = following.reshape(batch, length, -1)
        h = current.new_zeros(batch, 256)
        c = torch.zeros_like(h)
        hs, next_hs = [], []
        for t in range(length):
            h, c = self.core.cell(current[:, t], (h, c))
            next_h, _ = self.core.cell(following[:, t], (h, c))
            hs.append(h.float())
            next_hs.append(next_h.float())
        return torch.stack(hs, 1), torch.stack(next_hs, 1)


class Actor(nn.Module):
    hidden_size = 256

    def __init__(self, env):
        super().__init__()
        self.memory = DriveMemory(env)
        self.head = FlashSACActor(2, 256, 128, env.single_action_space.shape[0])

    @torch.no_grad()
    def sample_eval_actions(self, obs, state):
        prior = None if state.get("lstm_h") is None else (state["lstm_h"], state["lstm_c"])
        h, c = self.memory.step(obs, prior)
        state.update(lstm_h=h, lstm_c=c)
        mean, _ = self.head.get_mean_and_std(h.float(), training=False)
        return mean.tanh()


class Critic(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.memories = nn.ModuleList([DriveMemory(env), DriveMemory(env)])
        self.head = FlashSACDoubleCritic(2, 256 + env.single_action_space.shape[0],
                                       256, 101, -5.0, 5.0)

    def pairs(self, obs, next_obs, mask):
        pairs = [memory.pairs(obs, next_obs) for memory in self.memories]
        return tuple(torch.stack([pair[i][mask] for pair in pairs]) for i in (0, 1))

    def values(self, hidden, actions, training):
        # Same upstream ensemble operations; each Q receives its own platform representation.
        action = actions.unsqueeze(0).expand(2, -1, -1)
        x = self.head.embedder(torch.cat((hidden, action), -1), training)
        for block in self.head.encoder:
            x = block(x, training)
        return self.head.predictor(self.head.post_norm(x), training)
