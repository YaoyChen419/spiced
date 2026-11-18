"""Road sampling adapted from PufferDrive 3.0 map_data.h (73ffdcbbe8e0c37).

merge_runs ports merge_strided_observation_segments' stride/heading-break rule.
Ordered arc-length point selection and spatial boundary coverage are project
adaptations for the existing typed layout. MIT notice: idm_relations.py.
"""
import numpy as np

HEADING_THRESHOLD = .2618


def merge_runs(points, valid, stride=10):
    """Yield connected chords; never join across invalid points or feature IDs."""
    delta = np.diff(points[:, :2], axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    headings = np.arctan2(delta[:, 1], delta[:, 0])
    start = None
    for i in range(len(delta)):
        if not (valid[i] and valid[i+1]) or lengths[i] <= 1e-6:
            if start is not None: yield start, i
            start = None
            continue
        if start is None: start = i
        turn = abs(np.arctan2(np.sin(headings[i]-headings[start]), np.cos(headings[i]-headings[start])))
        if i > start and turn > HEADING_THRESHOLD:
            yield start, i
            start = i
        if i-start+1 >= stride:
            yield start, i+1
            start = None
    if start is not None: yield start, len(points)-1


def ordered_lane_indices(local, valid, capacity):
    """Keep original point order/indices, distribute slots over forward arc length."""
    indices = np.flatnonzero(valid)
    if not len(indices): return indices
    nearest = int(indices[np.argmin(np.linalg.norm(local[indices, :2], axis=1))])
    lo = hi = nearest
    while lo > 0 and valid[lo-1]: lo -= 1
    while hi+1 < len(valid) and valid[hi+1]: hi += 1
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(local[:, :2], axis=0), axis=1))]
    lo = max(lo, int(np.searchsorted(arc, arc[nearest]-5.)))
    if hi-lo+1 <= capacity: return np.arange(lo, hi+1)
    if capacity == 1: return np.array([nearest])
    selected = {lo, hi}
    if capacity > 2: selected.add(nearest)
    heads = np.arctan2(np.diff(local[:, 1]), np.diff(local[:, 0]))
    bends = np.abs(np.arctan2(np.sin(np.diff(heads)), np.cos(np.diff(heads))))
    corners = [i for i in range(lo+1, hi) if bends[i-1] > HEADING_THRESHOLD]
    for i in sorted(corners, key=lambda i: (-bends[i-1], i)):
        if len(selected) >= capacity: break
        selected.add(i)
    # Repeatedly bisect the largest uncovered arc interval. No raw-point-density bias.
    while len(selected) < capacity:
        chosen = np.array(sorted(selected))
        candidates = np.arange(lo, hi+1)
        distance = np.min(np.abs(arc[candidates, None]-arc[chosen]), axis=1)
        distance[np.isin(candidates, chosen)] = -1
        selected.add(int(candidates[np.argmax(distance)]))
    return np.array(sorted(selected))


def spatial_boundaries(edges, capacity):
    """Keep nearest of each available type, then maximize spatial separation."""
    if len(edges) <= capacity: return edges
    points = np.array([e[3][:2] for e in edges])
    order = sorted(range(len(edges)), key=lambda i: edges[i][:3])
    selected = []; types = set()
    for i in order:
        kind = edges[i][3][4]
        if kind not in types:
            selected.append(i); types.add(kind)
            if len(selected) == capacity: break
    distance = np.full(len(edges), np.inf)
    for i in selected: distance = np.minimum(distance, np.sum((points-points[i])**2, axis=1))
    while len(selected) < capacity:
        distance[selected] = -1
        i = int(np.argmax(distance))
        selected.append(i)
        distance = np.minimum(distance, np.sum((points-points[i])**2, axis=1))
    return [edges[i] for i in selected]
