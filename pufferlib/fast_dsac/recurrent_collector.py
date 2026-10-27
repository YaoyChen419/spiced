"""Full-vector recurrent collection; independent of gradient updates and replay sampling.

The callback protocol is policy(raw_observations, (h,c)) -> (raw_actions, (h,c)).
The caller owns native autocast settings. Entry-point selection follows in 3E/3F.
"""
import torch

import pufferlib
from .drive_adapter import DriveTransitions


class RecurrentCollector:
    def __init__(self, transitions: DriveTransitions, hidden_size, *, sequence_length=32,
                 memory_window_agent_steps=524288, timeout_bootstrap="ppo_proxy"):
        if type(hidden_size) is not int or hidden_size <= 0:
            raise pufferlib.APIUsageError("Recurrent hidden size must be a positive integer")
        if (type(sequence_length) is not int or sequence_length <= 0
                or type(memory_window_agent_steps) is not int or memory_window_agent_steps <= 0):
            raise pufferlib.APIUsageError("Memory row length and observation-slot window must be positive integers")
        if transitions.vecenv.agents_per_batch != transitions.num_agents:
            raise pufferlib.APIUsageError("Recurrent collection currently requires complete vector returns")
        if memory_window_agent_steps < transitions.num_agents * sequence_length:
            raise pufferlib.APIUsageError("The full-vector memory window must fit one complete BPTT row per agent")
        if timeout_bootstrap not in ("ppo_proxy", "final_observation"):
            raise pufferlib.APIUsageError("Unknown timeout bootstrap mode")
        self.transitions = transitions
        self.num_agents = transitions.num_agents
        self.hidden_size = hidden_size
        self.device = torch.device(transitions.device)
        self.sequence_length = sequence_length
        self.memory_window_agent_steps = memory_window_agent_steps
        self.timeout_bootstrap = timeout_bootstrap
        # Stable global ID banks, not receive-order state arrays.
        self.h = torch.zeros(self.num_agents, hidden_size, dtype=torch.float32, device=self.device)
        # Canonicalize unindexed cuda/cpu requests to the allocated bank device.
        self.device = self.h.device
        self.c = torch.zeros_like(self.h)
        self.ready = False

    @torch.no_grad()
    def reset(self, seed):
        observations = self.transitions.reset(seed)
        self.h.zero_()
        self.c.zero_()
        self.window_id = self.window_steps = self.window_slots = self.total_steps = 0
        self.last_window_slots = 0
        self.ready = True
        return observations

    @torch.no_grad()
    def step(self, policy):
        if not self.ready:
            raise pufferlib.APIUsageError("Reset recurrent collection before stepping")
        ids = torch.as_tensor(self.transitions.ids, device=self.device, dtype=torch.long)
        state = (self.h.index_select(0, ids), self.c.index_select(0, ids))
        # All slots advance memory, including dead/invalid learning context.
        actions, next_state = policy(self.transitions.observations, state)
        if actions.shape != (self.num_agents, self.transitions.n_act) or actions.device != self.device:
            raise pufferlib.APIUsageError("Recurrent policy action shape/device differs from collection")
        if len(next_state) != 2 or any(value.shape != (self.num_agents, self.hidden_size)
                                     or value.device != self.device or not value.is_floating_point()
                                     for value in next_state):
            raise pufferlib.APIUsageError("Recurrent policy must return floating h/c with shape [agents, hidden]")
        for bank, value in zip((self.h, self.c), next_state):
            bank.index_copy_(0, ids, value.float())
        window_id, position, collection_step = self.window_id, self.window_steps, self.total_steps
        data, valid = self.transitions.step(actions)
        if self.timeout_bootstrap == "ppo_proxy":
            # Keep actual collector observations; only the TD successor uses A instead of B/C.
            timeout = data["next"]["truncations"].bool()
            data["next"]["observations"] = torch.where(
                timeout[:, None], data["observations"], data["next"]["observations"],
            )
        self.total_steps += 1
        self.window_steps += 1
        if self.window_steps % self.sequence_length == 0:
            self.window_slots += self.num_agents * self.sequence_length
        closes_window = self.window_slots >= self.memory_window_agent_steps
        # DriveTransitions returns stable-ID rows. Metadata describes the old action window.
        for name, value in (("_collection_step", collection_step), ("_memory_window", window_id),
                            ("_memory_position", position),
                            ("_timeout_bootstrap", int(self.timeout_bootstrap == "final_observation"))):
            data[name] = torch.full((self.num_agents,), value, dtype=torch.long, device=self.device)
        data["_memory_end"] = torch.full((self.num_agents,), closes_window,
                                         dtype=torch.bool, device=self.device)
        if closes_window:
            self.last_window_slots = self.window_slots
            self.h.zero_()
            self.c.zero_()
            # The already-built transition/valid mask belongs to the old window.
            # This clears Python bookkeeping, not the simulator's removed entities.
            self.transitions.reset_memory_window()
            self.window_id += 1
            self.window_steps = self.window_slots = 0
        return data, valid
