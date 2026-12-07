"""Parameter-free observation history trees for shared-prefix recurrent batches."""
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence


@dataclass(frozen=True)
class HistoryLevel:
    tokens: torch.Tensor
    parents: torch.Tensor


@dataclass(frozen=True)
class HistoryChunk:
    # Dense/packed inputs contain encoder-token indices, not learned features.
    packed: PackedSequence | torch.Tensor
    parents: torch.Tensor | None
    initial_indices: torch.Tensor | None = None


@dataclass(frozen=True)
class HistorySequencePlan:
    chunks: tuple[HistoryChunk, ...]
    # Direct sequence outputs already have their final query-index order.
    restore: torch.Tensor | None


@torch.no_grad()
def history_sequence_plan(levels, root_initial_indices=None):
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
        initial_indices = None
        if rank == 0 and root_initial_indices is not None:
            initial_indices = torch.tensor(
                [root_initial_indices[chains[chain][0]] for chain in ordered],
                dtype=torch.long, device=device)
        chunks.append(HistoryChunk(packed, initial, initial_indices))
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
    burn_in_observations: torch.Tensor | None = None
    burn_in_lengths: torch.Tensor | None = None
    root_initial_indices: torch.Tensor | None = None

    @property
    def num_nodes(self):
        if not self.levels:
            return sum(chunk.packed.data.numel() if isinstance(chunk.packed, PackedSequence)
                       else chunk.packed.numel() for chunk in self.sequence_plan.chunks)
        return sum(level.tokens.numel() for level in self.levels)


@torch.no_grad()
def segment_histories(observations, paths, path_lengths, current_rows, current_times,
                      successor_rows, successor_times, *, include_actor=True,
                      path_initial_indices=None, burn_in_observations=None,
                      burn_in_lengths=None):
    """Direct sequence layouts for PER segments and zero-state reset roots.

    The caller guarantees each base segment has a distinct root and no internal
    memory reset. Extra paths contain only one reset-root observation. Therefore
    equal first tokens identify equal prefixes; true final-observation forks
    must use observation_history instead. No parent tree is built or transferred.
    """
    device, width = paths.device, paths.shape[1]
    roots, groups = torch.unique(paths[:, 0], sorted=True, return_inverse=True)
    # Reset roots may alias the next sampled segment's zero-state first token.
    # Choose the longest available representative, never a padded reset path.
    available = torch.zeros(roots.numel(), dtype=torch.long, device=device)
    available.scatter_reduce_(0, groups, path_lengths, reduce="amax", include_self=True)
    row_ids = torch.arange(paths.shape[0], device=device)
    representatives = torch.full_like(available, paths.shape[0])
    representatives.scatter_reduce_(0, groups,
        torch.where(path_lengths == available[groups], row_ids, paths.shape[0]),
        reduce="amin", include_self=True)
    root_paths = paths[representatives]
    root_initial_indices = (None if path_initial_indices is None else
                            path_initial_indices[representatives])
    current_groups, successor_groups = groups[current_rows], groups[successor_rows]
    lengths = torch.zeros((roots.numel(), 2), dtype=torch.long, device=device)
    lengths[:, 0].scatter_reduce_(0, current_groups, current_times + 1, reduce="amax", include_self=True)
    lengths[:, 1].scatter_reduce_(0, successor_groups, successor_times + 1, reduce="amax", include_self=True)
    # One compact lengths transfer, as in FastTD3. CPU tensor operations pack
    # whole rows; there is no Python loop over history nodes or time levels.
    lengths_cpu = lengths.cpu()
    positions = torch.arange(root_paths.numel(), device="cpu").reshape_as(root_paths)

    def build(role_lengths):
        active = (role_lengths > 0).nonzero().flatten()
        selected_lengths = role_lengths[active]
        dense = bool((selected_lengths == selected_lengths[0]).all())
        if dense:
            layout = positions[active, :int(selected_lengths[0])].to(device=device)
            node_ids = layout.flatten()
        else:
            layout = pack_padded_sequence(positions[active], selected_lengths,
                                          batch_first=True, enforce_sorted=False).to(device=device)
            node_ids = layout.data
        tokens, inverse = torch.unique(root_paths.flatten()[node_ids], sorted=True, return_inverse=True)
        inputs = inverse.reshape_as(layout) if dense else layout._replace(data=inverse)
        order = torch.arange(node_ids.numel(), device=device)
        initial_indices = None if root_initial_indices is None else root_initial_indices[active]
        plan = HistorySequencePlan((HistoryChunk(inputs, None, initial_indices),), None)
        history = ObservationHistory(observations, tokens, (), plan,
                                     burn_in_observations, burn_in_lengths)
        lookup = torch.full((root_paths.numel(),), -1, dtype=torch.long, device=device)
        lookup[node_ids] = order
        return history, lookup

    current, current_lookup = build(lengths_cpu[:, 0])
    if torch.equal(lengths_cpu[:, 0], lengths_cpu[:, 1]):
        successor, successor_lookup = current, current_lookup
    else:
        successor, successor_lookup = build(lengths_cpu[:, 1])
    current_queries = current_groups * width + current_times
    successor_queries = successor_groups * width + successor_times
    current_indices = current_lookup[current_queries]
    successor_indices = successor_lookup[successor_queries]
    if include_actor:
        union_lengths = lengths_cpu.amax(dim=1)
        if torch.equal(union_lengths, lengths_cpu[:, 1]):
            actor, actor_lookup = successor, successor_lookup
        elif torch.equal(union_lengths, lengths_cpu[:, 0]):
            actor, actor_lookup = current, current_lookup
        else:
            actor, actor_lookup = build(union_lengths)
        actor_current = actor_lookup[current_queries]
        actor_successor = actor_lookup[successor_queries]
    else:
        # prepare_actor uses successor_history only on Critic-only iterations.
        actor, actor_current, actor_successor = successor, None, None
    return current, current_indices, successor, successor_indices, actor, actor_current, actor_successor


@torch.no_grad()
def observation_history(observations, paths, query_paths, query_offsets, *, build_sequence_plan=True,
                        path_initial_indices=None, burn_in_observations=None, burn_in_lengths=None):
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
    root_initial_indices = None
    if path_initial_indices is not None:
        root_paths, root_groups = torch.unique(paths[:, 0], sorted=True, return_inverse=True)
        root_prefixes = torch.full((root_paths.numel(),), -1, dtype=torch.long, device=paths.device)
        root_prefixes.scatter_reduce_(0, root_groups, path_initial_indices, reduce="amax", include_self=True)
        root_tokens = tokens[levels[0].tokens]
        root_initial_indices = root_prefixes[torch.searchsorted(root_paths, root_tokens)]
    plan = history_sequence_plan(levels, root_initial_indices) if build_sequence_plan else None
    history = ObservationHistory(observations, tokens, tuple(levels), plan,
                                 burn_in_observations, burn_in_lengths, root_initial_indices)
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
    root_initial_indices = (None if history.root_initial_indices is None else
                            history.root_initial_indices[needed[:offsets[1]].nonzero().flatten()])
    view = ObservationHistory(history.observations, history.observation_indices[used_tokens], tuple(levels),
                              history_sequence_plan(levels, root_initial_indices),
                              history.burn_in_observations, history.burn_in_lengths,
                              root_initial_indices)
    return view, remap[queries]
