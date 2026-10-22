"""Drive/LSTM input adapters for the directly migrated upstream networks."""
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



def replay_features(memory, context, mode):
    current, following = memory.pairs(context["_sequence_observations"],
                                      context["_sequence_next_observations"])
    mask = context["_sequence_mask"]
    if mode == "current":
        return current[mask]
    if mode == "next":
        return following[mask]
    if mode == "both":
        return torch.cat((current[mask], following[mask]))
    raise ValueError("Unknown recurrent input selection")


class Actor(nn.Module):
    hidden_size = 256

    def __init__(self, env, num_blocks=2, input_dim=256, hidden_dim=128, action_dim=None):
        super().__init__()
        self.memory = DriveMemory(env)
        self.head = FlashSACActor(num_blocks, input_dim, hidden_dim,
                                 env.single_action_space.shape[0] if action_dim is None else action_dim)

    def forward(self, observations, training, context=None, observation_mode=None):
        features = observations if context is None else replay_features(self.memory, context, observation_mode)
        return self.head(observations=features, training=training)

    def get_mean_and_std(self, observations, training):
        # Online LSTM stepping is owned by the asynchronous collector adapter.
        return self.head.get_mean_and_std(observations=observations, training=training)

    @torch.no_grad()
    def sample_eval_actions(self, obs, state):
        prior = None if state.get("lstm_h") is None else (state["lstm_h"], state["lstm_c"])
        h, c = self.memory.step(obs, prior)
        state.update(lstm_h=h, lstm_c=c)
        mean, _ = self.get_mean_and_std(h.float(), training=False)
        return mean.tanh()


class Critic(nn.Module):
    def __init__(self, env, num_blocks=2, input_dim=259, hidden_dim=256,
                 num_bins=101, min_v=-5.0, max_v=5.0, num_qs=2):
        super().__init__()
        self.memories = nn.ModuleList([DriveMemory(env) for _ in range(num_qs)])
        self.head = FlashSACDoubleCritic(num_blocks, input_dim, hidden_dim,
                                       num_bins, min_v, max_v, num_qs)

    def forward(self, observations, actions, training, context, observation_mode):
        features = torch.stack([replay_features(memory, context, observation_mode)
                                for memory in self.memories])
        return self.head(observations=features, actions=actions, training=training)
