"""Parameter-free observation history trees for shared-prefix recurrent batches."""
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import PackedSequence


@dataclass(frozen=True)
class HistoryLevel:
    tokens: torch.Tensor
    parents: torch.Tensor


@dataclass(frozen=True)
class HistoryChunk:
    # Packed data contains encoder-token indices, not learned features.
    packed: PackedSequence
    parents: torch.Tensor | None


@dataclass(frozen=True)
class HistorySequencePlan:
    chunks: tuple[HistoryChunk, ...]
    restore: torch.Tensor


@torch.no_grad()
def history_sequence_plan(levels):
    """Pack maximal nonbranching chains once, outside model/compiled forwards.

    Ordinary BPTT histories use one fused LSTM call. A true history fork ends
    its parent chain; child chains inherit that chain's differentiable final h/c.
    No prefix is replayed and every original history node occurs exactly once.
    """
    device = levels[0].tokens.device
    tokens = torch.cat([level.tokens for level in levels])
    parents, offset, previous = [], 0, 0
    for depth, level in enumerate(levels):
        parents.append(torch.full_like(level.parents, -1) if depth == 0 else level.parents + previous)
        previous, offset = offset, offset + level.tokens.numel()
    # One topology transfer per raw plan, reused by every network that consumes it.
    parent_ids = torch.cat(parents).cpu().tolist()
    children = [0] * len(parent_ids)
    for parent in parent_ids:
        if parent >= 0:
            children[parent] += 1
    owners, chains, chain_parents, ranks = [], [], [], []
    for node, parent in enumerate(parent_ids):
        if parent < 0 or children[parent] != 1:
            owner = len(chains)
            ancestor = -1 if parent < 0 else owners[parent]
            chains.append([])
            chain_parents.append(ancestor)
            ranks.append(0 if ancestor < 0 else ranks[ancestor] + 1)
        else:
            owner = owners[parent]
        owners.append(owner)
        chains[owner].append(node)
    groups = {}
    for chain, rank in enumerate(ranks):
        groups.setdefault(rank, []).append(chain)
    chunks, node_order, completed = [], [], {}
    for rank in sorted(groups):
        ordered = sorted(groups[rank], key=lambda chain: len(chains[chain]), reverse=True)
        lengths = [len(chains[chain]) for chain in ordered]
        sizes = [sum(length > time for length in lengths) for time in range(lengths[0])]
        node_ids = [chains[chain][time] for time, size in enumerate(sizes) for chain in ordered[:size]]
        nodes = torch.tensor(node_ids, dtype=torch.long, device=device)
        initial = (None if rank == 0 else torch.tensor(
            [completed[chain_parents[chain]] for chain in ordered], dtype=torch.long, device=device))
        packed = PackedSequence(tokens[nodes], torch.tensor(sizes, dtype=torch.long, device="cpu"))
        chunks.append(HistoryChunk(packed, initial))
        node_order.append(nodes)
        start = len(completed)
        completed.update((chain, start + row) for row, chain in enumerate(ordered))
    nodes = torch.cat(node_order)
    restore = torch.empty_like(nodes)
    restore[nodes] = torch.arange(nodes.numel(), device=device)
    return HistorySequencePlan(tuple(chunks), restore)


@dataclass(frozen=True)
class ObservationHistory:
    # Current/target plans share raw observations, never trainable embeddings.
    observations: torch.Tensor
    observation_indices: torch.Tensor
    levels: tuple[HistoryLevel, ...]
    sequence_plan: HistorySequencePlan | None = None

    @property
    def num_nodes(self):
        return sum(level.tokens.numel() for level in self.levels)


@torch.no_grad()
def observation_history(observations, paths, query_paths, query_offsets, *, build_sequence_plan=True):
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
    # A topology used only to derive role views need not pack an unused union.
    plan = history_sequence_plan(levels) if build_sequence_plan else None
    history = ObservationHistory(observations, tokens, tuple(levels), plan)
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
    view = ObservationHistory(history.observations, history.observation_indices[used_tokens], tuple(levels),
                              history_sequence_plan(levels))
    return view, remap[queries]
