"""Fixed PER draw rows; no history packing, unique or dynamic nonzero layouts.

Only ppo_proxy is supported. Context keeps invalid-loss observations and episode
memory, exactly as the collector does. Zero-memory window successors have a
separate one-token chunk; ordinary successors retain their whole prefix.
"""
import torch
import pufferlib
from pufferlib.observation_history import ObservationHistory, HistoryChunk, HistorySequencePlan


def history(observations, layouts, *, initial_indices=None, burn_in_observations=None,
            burn_in_lengths=None):
    count = observations.shape[0]
    restore = None if len(layouts) == 1 else torch.arange(
        sum(x.numel() for x in layouts), device=observations.device)
    if initial_indices is None:
        initial_indices = (None,) * len(layouts)
    plan = HistorySequencePlan(tuple(HistoryChunk(x, None, indices)
                                     for x, indices in zip(layouts, initial_indices)), restore)
    return ObservationHistory(observations, torch.arange(count, device=observations.device), (), plan,
                              burn_in_observations, burn_in_lengths)


@torch.no_grad()
def sample_dense(replay, learning_positions, beta):
    from .prioritized_replay import PrioritizedBatch
    sample = replay.segments.sample(learning_positions, beta, defer_weight_check=True)
    length, device = replay.segments.length, replay.device
    burn_in_observations, burn_in_lengths = replay._burn_in(sample.agents, sample.starts)
    count = sample.segment_ids.numel()
    rows = torch.arange(count, device=device)[:, None]
    times = torch.arange(length, device=device)[None, :].expand(count, -1)
    agents = sample.agents[:, None].expand_as(times)
    slots = (sample.starts[:, None] + times).remainder(replay.buffer_size)
    context = times < sample.lengths[:, None]
    mask = context & replay.valid[agents, slots]
    weights_ok = (torch.isfinite(sample.weights).all() if sample.weights is not None
                  else torch.ones((), dtype=torch.bool, device=device))
    # Retain fail-fast checks and the exact valid-position counter in one sync.
    # This is not the removed history-length/packing synchronization.
    ok_weights, ok_positions, valid_count = torch.stack((
        weights_ok.long(), mask.any(dim=1).all().long(), mask.sum())).cpu().tolist()
    if not ok_weights or not ok_positions:
        raise pufferlib.APIUsageError("Invalid dense PER weights or candidate learning positions")
    flat_agents, flat_slots = agents.flatten(), slots.flatten()
    data = replay._data(flat_agents, flat_slots)
    # Safe finite padded loss inputs; invalid context observations are retained.
    for key, value in data.items(include_nested=True, leaves_only=True):
        valid = mask.flatten().reshape((-1,) + (1,) * (value.ndim - 1))
        data[key] = torch.where(valid, value, torch.zeros_like(value))
    raw = replay.observations[agents, slots]
    raw = torch.where(context[..., None], raw, torch.zeros_like(raw))
    current_layout = torch.arange(learning_positions, device=device).reshape(count, length)
    initial = torch.arange(count, device=device)
    current = history(raw.flatten(0, 1), (current_layout,), initial_indices=(initial,),
                      burn_in_observations=burn_in_observations, burn_in_lengths=burn_in_lengths)
    # The actual successor of each row's last context token can be in the worker
    # frontier rather than the raw ring; never read an unwritten next slot.
    last = (sample.lengths - 1).clamp_min(0)
    tail = replay.successor_observations(sample.agents, slots[rows.flatten(), last])
    extended = torch.cat((raw, torch.zeros_like(raw[:, :1])), dim=1)
    extended[rows.flatten(), sample.lengths] = tail
    base_size = count * (length + 1)
    successor_layout = torch.arange(base_size, device=device).reshape(count, length + 1)
    reset_layout = torch.arange(base_size, base_size + count, device=device)[:, None]
    successor = history(torch.cat((extended.flatten(0, 1), tail)),
                        (successor_layout, reset_layout),
                        initial_indices=(initial, torch.full_like(initial, -1)),
                        burn_in_observations=burn_in_observations, burn_in_lengths=burn_in_lengths)
    done = replay.dones[agents, slots].bool()
    memory_end = replay.clock_at("memory_ends", flat_agents, flat_slots).reshape_as(times)
    reset = memory_end & ~done
    next_indices = rows * (length + 1) + torch.where(done, times, times + 1)
    next_indices = torch.where(reset, base_size + rows, next_indices).flatten()
    identity = torch.arange(learning_positions, device=device)
    weights = None if sample.weights is None else sample.weights[:, None].expand_as(times).flatten()
    replay.last_sampled = learning_positions
    # Dense mode intentionally does not deduplicate. Counters describe work rows.
    replay.last_unique_segments, replay.last_unique_positions = count, learning_positions
    replay.last_valid_draws = valid_count
    replay.last_current_tokens = current.num_nodes
    replay.last_successor_tokens = successor.num_nodes
    replay.last_current_observations = learning_positions
    replay.last_successor_observations = base_size + count
    return PrioritizedBatch(data=data, current_history=current,
        current_indices=identity, successor_history=successor, successor_indices=next_indices,
        sample=sample, position_to_segment=rows.expand_as(times).flatten(),
        position_in_segment=times.flatten(), learning_inverse=identity, unique_positions=identity,
        timeout_bootstrap=replay.timeout_bootstrap, unique_data=data,
        unique_current_indices=identity, unique_successor_indices=next_indices, weights=weights,
        actor_history=None, unique_actor_current_indices=None, unique_actor_successor_indices=None,
        learning_mask=mask.flatten(), valid_count=valid_count, dense_history=True)
