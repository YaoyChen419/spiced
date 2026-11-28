"""One-step SPiCED validity metadata around the native replay storage.

Draws and gathers follow upstream SimpleReplayBuffer.sample; only platform
placeholder rows are removed before the unchanged learner consumes the batch.
See the adjacent LICENSE for the native replay's retained notices.
"""
import copy

import numpy as np
import torch
from tensordict import TensorDict

from .utils import SimpleReplayBuffer

# Matches the Drive C reference label outside the normalized action interval.
IDM_DX_INACTIVE = 2.0


class DriveReplay(SimpleReplayBuffer):
    def __init__(self, num_agents, buffer_size, n_obs, n_act, gamma, device, *, compact_successors=False):
        super().__init__(num_agents, buffer_size, n_obs, n_act, n_obs,
                         n_steps=1, gamma=gamma, device=device, store_next_observations=not compact_successors)
        if compact_successors:
            self.latest_next_observations = torch.zeros((num_agents, n_obs), device=device,
                                                        dtype=self.observations.dtype)
            self.latest_slots = torch.full((num_agents,), -1, dtype=torch.long, device=device)
        self.valid = torch.zeros((num_agents, buffer_size), dtype=torch.bool, device=device)
        self.last_sampled = 0
        self.worker_views = None
        self.is_worker_view = False
        self.idm_dx_limit = None
        self.mobil_boundaries = None

    def enable_mobil(self):
        if self.ptr or self.worker_views is not None or self.is_worker_view:
            raise ValueError("Enable MOBIL labels before partitioning an empty replay")
        self.mobil_boundaries = torch.zeros((self.n_env, self.buffer_size, 16),
                                            dtype=torch.float32, device=self.device)

    def enable_idm_dx(self):
        if self.ptr or self.worker_views is not None or self.is_worker_view:
            raise ValueError("Enable IDM labels before partitioning an empty replay")
        self.idm_dx_limit = torch.full((self.n_env, self.buffer_size), IDM_DX_INACTIVE,
                                       dtype=torch.float32, device=self.device)

    def partition_workers(self, agents_per_worker):
        """Reuse native per-agent rings through worker-local views, without copies.

        Global sampling/priority feedback still see one pool. Only writes and
        recurrent clocks are worker-local, as in the FastTD3 integration.
        """
        if (self.ptr or self.worker_views is not None or type(agents_per_worker) is not int
                or agents_per_worker <= 0 or self.n_env % agents_per_worker):
            raise ValueError("Partition an empty replay into complete worker groups")
        self.agents_per_worker = agents_per_worker
        workers = self.n_env // agents_per_worker
        clock_fields = ("collection_steps", "memory_windows", "memory_positions", "memory_ends")
        for name in clock_fields:
            if hasattr(self, name):
                value = getattr(self, name)
                setattr(self, name, value.expand(workers, -1).clone())
        self.worker_views = []
        raw_fields = ("observations", "actions", "rewards", "dones", "truncations", "next_observations", "valid",
                      "latest_next_observations", "latest_slots", "idm_dx_limit", "mobil_boundaries")
        for worker in range(workers):
            view = copy.copy(self)
            view.worker_views = None
            view.is_worker_view = True
            view.n_env = agents_per_worker
            region = slice(worker * agents_per_worker, (worker + 1) * agents_per_worker)
            for name in raw_fields:
                value = getattr(self, name, None)
                if value is not None:
                    setattr(view, name, value[region])
            for name in clock_fields:
                if hasattr(self, name):
                    setattr(view, name, getattr(self, name)[worker])
            if hasattr(self, "segments"):
                view.segments = copy.copy(self.segments)
                view.segments.num_agents = agents_per_worker
                for name in ("mass", "ready", "ready_cpu", "segment_lengths", "generations", "generations_cpu", "owners",
                             "starts", "lengths", "learning_counts"):
                    setattr(view.segments, name, getattr(self.segments, name)[region])
                view.segments.agents = self.segments.agents[:agents_per_worker]
            self.worker_views.append(view)

    @torch.no_grad()
    def extend_workers(self, data, valid, ids, *, metadata=None, cpu_events=None):
        """Write only arrived worker transitions; never synthesize missing rows."""
        if self.worker_views is None:
            raise ValueError("Worker replay views must be initialized before partial writes")
        width = self.agents_per_worker
        groups = np.asarray(ids).reshape(-1, width)
        workers = groups[:, 0] // width
        expected = workers[:, None] * width + np.arange(width)
        if (not np.array_equal(groups, expected) or np.unique(workers).size != workers.size
                or np.any((workers < 0) | (workers >= len(self.worker_views)))
                or data.batch_size != torch.Size([len(ids)]) or valid.shape != (len(ids),)):
            raise ValueError("Replay writes require complete unique stable-ID worker groups")
        membership_changed = False
        if metadata is not None and (not isinstance(metadata, dict) or set(metadata) != set(workers)):
            raise ValueError("CPU clock metadata must describe exactly the arriving workers")
        if cpu_events is not None and (not isinstance(cpu_events, tuple) or len(cpu_events) != 2
                or any(not isinstance(v, torch.Tensor) or v.device.type != "cpu"
                       or v.dtype != torch.bool or v.shape != (len(ids),) for v in cpu_events)):
            raise ValueError("CPU events must match the arriving stable-ID rows")
        if len(ids) == 0:
            # Other workers can first return reset observations, with no pending
            # action. This is an empty write, not a replay step or a placeholder.
            return
        for row, worker in enumerate(workers):
            view = self.worker_views[int(worker)]
            region = slice(row * width, (row + 1) * width)
            before = ((view.segments.num_ready, view.segments.expired_segments)
                      if hasattr(self, "segments") else None)
            events = ({} if cpu_events is None or not hasattr(self, "segments") else
                      {"cpu_events": tuple(value[region] for value in cpu_events)})
            if metadata is None:
                view.extend(data[region], valid[region], **events)
            else:
                view.extend(data[region], valid[region], metadata=metadata[int(worker)], **events)
            if before is not None:
                membership_changed |= before != (view.segments.num_ready, view.segments.expired_segments)
        self.ptr = max(view.ptr for view in self.worker_views)
        if hasattr(self, "segments"):
            self.segments.num_ready = sum(view.segments.num_ready for view in self.worker_views)
            self.segments.expired_segments = sum(view.segments.expired_segments for view in self.worker_views)
            if membership_changed:
                self.segments.candidates = None

    def clock_at(self, field, agents, slots):
        storage = getattr(self, field)
        if self.worker_views is None:
            return storage[slots]
        return storage[agents // self.agents_per_worker, slots]

    @torch.no_grad()
    def extend(self, data, valid):
        slot = self.ptr % self.buffer_size
        if self.idm_dx_limit is not None:
            self.idm_dx_limit[:, slot].copy_(data["idm_dx_limit"])
        if self.mobil_boundaries is not None:
            self.mobil_boundaries[:, slot].copy_(data["mobil_boundaries"])
        super().extend(data)
        if self.next_observations is None:
            self.latest_next_observations.copy_(data["next"]["observations"])
            self.latest_slots.fill_(slot)
        self.valid[:, slot] = valid

    def successor_observations(self, agents, slots):
        """Read required successors; compact mode is only for recurrent PER proxy.

        Ordinary/zero-memory successors alias the following raw observation;
        the outstanding worker frontier has not been written there yet.
        Terminal/proxy targets use their current history, never this accessor.
        Final-observation mode retains full successor storage.
        """
        if self.next_observations is not None:
            return self.next_observations[agents, slots]
        return torch.where((slots == self.latest_slots[agents])[..., None],
            self.latest_next_observations[agents],
            self.observations[agents, (slots + 1).remainder(self.buffer_size)])

    @torch.no_grad()
    def sample(self, batch_size, *, return_locations=False):
        if self.worker_views is None:
            indices = torch.randint(
                0, min(self.buffer_size, self.ptr), (self.n_env, batch_size), device=self.device,
            )
        else:
            # Equal native proposals per agent, with each worker's own ring bound.
            # Empty rings contain only invalid rows and contribute no loss.
            indices = torch.cat([torch.randint(
                0, max(1, min(self.buffer_size, view.ptr)), (view.n_env, batch_size), device=self.device)
                for view in self.worker_views])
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
        if self.idm_dx_limit is not None:
            data["idm_dx_limit"] = torch.gather(self.idm_dx_limit, 1, indices).flatten()
        if self.mobil_boundaries is not None:
            agents = torch.arange(self.n_env, device=self.device)[:, None]
            data["mobil_boundaries"] = self.mobil_boundaries[agents, indices].flatten(0, 1)
        self.last_sampled = data.batch_size[0]
        valid = torch.gather(self.valid, 1, indices).reshape(self.n_env * batch_size)
        # No rejection-resampling, priorities, padding loss, or fixed-size refill.
        data = data[valid]
        if return_locations:
            agents = torch.arange(self.n_env, device=self.device)[:, None].expand_as(indices)
            locations = torch.stack((agents.reshape(-1)[valid], indices.reshape(-1)[valid]), dim=1)
            return data, locations
        return data
