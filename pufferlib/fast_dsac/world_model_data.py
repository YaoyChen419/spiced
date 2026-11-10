"""Uniform model sequences from owned chronological real-transition batches.

Input is [agents,time], with raw observations and the world_model side channel.
No PER draw, TD validity, replay priorities, or native random stream is mutated.
Start locations are returned so the caller can reconstruct native LSTM context;
an isolated sequence is never presented as a zero-memory training example.
"""
import torch


@torch.no_grad()
def sequence_starts(data, horizon, *, split, context_length, require_full=False):
    """Deterministic eligibility, reusable while the chronological data is fixed."""
    wm = data["world_model"]
    device = data.device
    if split not in ("train", "validation"):
        raise ValueError("Select the training or held-out model split")
    position = wm["collection_step"].remainder(context_length)
    time = torch.arange(data.batch_size[1], device=device)[None].expand_as(position)
    connected = torch.zeros_like(wm["valid"])
    connected[:, 1:] = ((wm["agent_id"][:, 1:] == wm["agent_id"][:, :-1])
                         & (wm["collection_step"][:, 1:] == wm["collection_step"][:, :-1] + 1)
                         & (position[:, 1:] == position[:, :-1] + 1))
    broken = (position != 0) & ~connected
    last_break = torch.where(broken, time, -1).cummax(-1).values
    prefix_start = time - position
    context_complete = (prefix_start >= 0) & (last_break < prefix_start)
    held_out = (wm["scene"] * 73856093 + wm["generation"] * 19349663).remainder(5) == 0
    eligible = wm["valid"] & context_complete & (held_out if split == "validation" else ~held_out)
    if require_full:
        ended = wm["terminated"] | wm["truncated"]
        for k in range(1, horizon):
            if k >= data.batch_size[1]:
                return eligible.new_empty((0, 2), dtype=torch.long)
            connected = wm["valid"][:, k:] & ~ended[:, k - 1:-1]
            for name in ("agent_id", "scene", "generation"):
                connected &= wm[name][:, k:] == wm[name][:, :-k]
            connected &= wm["collection_step"][:, k:] == wm["collection_step"][:, :-k] + k
            eligible[:, :-k] &= connected
            eligible[:, -k:] = False
    return eligible.nonzero()


@torch.no_grad()
def sample_sequences(data, batch_size, horizon, *, generator, split, context_length, require_full=False, starts=None):
    if (len(data.batch_size) != 2 or type(batch_size) is not int or batch_size <= 0
            or type(horizon) is not int or horizon <= 0):
        raise ValueError("Expected [agents,time] real data and positive sampling sizes")
    if type(context_length) is not int or context_length <= 0:
        raise ValueError("Reference context length must be positive")
    device = data["observations"].device
    if generator is None or generator.device != device:
        raise ValueError("Model sampling requires its own generator on the data device")
    wm = data["world_model"]
    if starts is None:
        starts = sequence_starts(data, horizon, split=split, context_length=context_length, require_full=require_full)
    if starts.shape[0] == 0:
        return None
    chosen = starts[torch.randint(starts.shape[0], (batch_size,),
                                 device=device, generator=generator)]
    agents, begin = chosen.unbind(-1)
    offset = torch.arange(horizon, device=device)[None]
    times = begin[:, None] + offset
    within = times < data.batch_size[1]
    times = times.clamp_max(data.batch_size[1] - 1)
    rows = data.select("observations", "actions", "world_model")[agents[:, None], times]
    fields = rows["world_model"]
    mask = within & fields["valid"]
    for name in ("agent_id", "scene", "generation"):
        mask &= fields[name] == wm[name][agents, begin, None]
    mask &= fields["collection_step"] == wm["collection_step"][agents, begin, None] + offset
    # Include the ending transition once, but never its post-reset successor.
    ended = fields["terminated"] | fields["truncated"]
    mask[:, 1:] &= ~ended[:, :-1]
    mask = mask.long().cumprod(-1).bool()
    # Sanitize padding before encoders/one-hot/dynamics, not just after losses.
    for key, value in rows.items(include_nested=True, leaves_only=True):
        expanded = mask.reshape(*mask.shape, *((1,) * (value.ndim - 2)))
        rows[key] = torch.where(expanded, value, torch.zeros_like(value))
    return dict(transitions=rows, mask=mask, starts=chosen)
