"""Parameter-free observation history trees for shared-prefix recurrent batches."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class HistoryLevel:
    tokens: torch.Tensor
    parents: torch.Tensor


@dataclass(frozen=True)
class ObservationHistory:
    # Current/target plans share raw observations, never trainable embeddings.
    observations: torch.Tensor
    observation_indices: torch.Tensor
    levels: tuple[HistoryLevel, ...]

    @property
    def num_nodes(self):
        return sum(level.tokens.numel() for level in self.levels)


@torch.no_grad()
def observation_history(observations, paths, query_paths, query_offsets):
    """Prune to requested prefixes, encode unique tokens, and merge equal states.

    paths contains indices into one raw-observation pool; -1 marks absent tails.
    Each (parent state, observation) is evaluated once. Queries may repeat and
    are mapped back to the original loss order without changing multiplicity.
    """
    rows, width = paths.shape
    lengths = torch.zeros(rows, dtype=torch.long, device=paths.device)
    lengths.scatter_reduce_(0, query_paths, query_offsets + 1, reduce="amax", include_self=True)
    positions = torch.arange(width, device=paths.device)[None, :]
    real = positions < lengths[:, None]
    tokens, inverse = torch.unique(paths[real], sorted=True, return_inverse=True)
    if tokens.numel() == 0 or (tokens < 0).any().item():
        raise ValueError("Observation history requires nonempty, complete query prefixes")
    local_paths = torch.full_like(paths, -1)
    local_paths[real] = inverse
    node_ids = torch.full_like(paths, -1)
    previous = torch.full((rows,), -1, dtype=torch.long, device=paths.device)
    levels, count = [], 0
    for depth in range(int(lengths.max().item())):
        active = (lengths > depth).nonzero().flatten()
        keys = torch.stack((previous[active], local_paths[active, depth]), dim=1)
        unique, inverse = torch.unique(keys, dim=0, sorted=True, return_inverse=True)
        levels.append(HistoryLevel(unique[:, 1], unique[:, 0]))
        node_ids[active, depth] = count + inverse
        previous[active] = inverse
        count += unique.shape[0]
    history = ObservationHistory(observations, tokens, tuple(levels))
    return history, node_ids[query_paths, query_offsets]


@torch.no_grad()
def history_view(history, queries):
    """Prune a prebuilt tree to one role; reuse its topology without rebuilding it."""
    offsets = [0]
    for level in history.levels:
        offsets.append(offsets[-1] + level.tokens.numel())
    needed = torch.zeros(offsets[-1], dtype=torch.bool, device=queries.device)
    needed[queries] = True
    for depth in range(len(history.levels) - 1, 0, -1):
        selected = needed[offsets[depth]:offsets[depth + 1]]
        parents = history.levels[depth].parents[selected]
        needed[offsets[depth - 1] + parents] = True
    used_tokens = torch.unique(torch.cat([
        level.tokens[needed[offsets[depth]:offsets[depth + 1]]]
        for depth, level in enumerate(history.levels)]), sorted=True)
    remap = torch.full((offsets[-1],), -1, dtype=torch.long, device=queries.device)
    previous, levels, count = None, [], 0
    for depth, level in enumerate(history.levels):
        selected = needed[offsets[depth]:offsets[depth + 1]].nonzero().flatten()
        if selected.numel() == 0:
            break
        parents = level.parents[selected]
        if previous is not None:
            parents = previous[parents]
        levels.append(HistoryLevel(torch.searchsorted(used_tokens, level.tokens[selected]), parents))
        remap[offsets[depth] + selected] = count + torch.arange(selected.numel(), device=queries.device)
        previous = torch.full_like(level.tokens, -1)
        previous[selected] = torch.arange(selected.numel(), device=queries.device)
        count += selected.numel()
    view = ObservationHistory(history.observations, history.observation_indices[used_tokens], tuple(levels))
    return view, remap[queries]
