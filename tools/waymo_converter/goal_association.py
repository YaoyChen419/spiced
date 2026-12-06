"""Associate a fixed recorded goal with a lane; ambiguous matches remain unknown."""
import math
import numpy as np

MAX_GOAL_HEIGHT_GAP_M = 1.5
MAX_GOAL_HEADING_ERROR_RAD = math.pi / 3
GOAL_LATERAL_MARGIN_M = 0.5
UNKNOWN_HALF_WIDTH_M = 2.0
AMBIGUOUS_SCORE_MARGIN_M = 0.25


def associate_goals(data):
    lanes = [r for r in data['roads'] if r['type'] in (1, 2, 3)]
    rows = []
    for actor in data['agents']:
        valid = np.flatnonzero(actor['cols']['valid'])
        result = dict(agent_index=actor['id'], lane_index=-1, status='unknown', reason='not_vehicle')
        if actor['type'] != 1 or not valid.size:
            rows.append(result)
            continue
        frame = int(valid[-1])
        goal = np.asarray(actor['goal'], dtype=float)
        heading = actor['cols']['h'][frame]
        candidates = []
        for lane in lanes:
            if lane['type'] not in (1, 2):
                continue
            xyz = np.column_stack([lane[k] for k in ('x', 'y', 'z')])
            delta = xyz[1:] - xyz[:-1]
            length_sq = np.sum(delta[:, :2] ** 2, axis=1)
            keep = length_sq > 1e-6
            t = np.clip(np.sum((goal[:2] - xyz[:-1, :2]) * delta[:, :2], axis=1) /
                        np.maximum(length_sq, 1e-6), 0, 1)
            closest = xyz[:-1] + t[:, None] * delta
            distances = np.linalg.norm(closest[:, :2] - goal[:2], axis=1)
            angle = np.abs(np.arctan2(np.sin(np.arctan2(delta[:, 1], delta[:, 0]) - heading),
                                     np.cos(np.arctan2(delta[:, 1], delta[:, 0]) - heading)))
            widths = np.asarray(lane.get('widths', [2 * UNKNOWN_HALF_WIDTH_M] * len(xyz)))
            half_width = 0.5 * ((1-t) * widths[:-1] + t * widths[1:])
            keep &= ((np.abs(closest[:, 2]-goal[2]) <= MAX_GOAL_HEIGHT_GAP_M) &
                     (angle <= MAX_GOAL_HEADING_ERROR_RAD) &
                     (distances <= half_width + GOAL_LATERAL_MARGIN_M))
            if keep.any():
                score = distances + angle
                score[~keep] = np.inf
                j = int(np.argmin(score))
                candidates.append((float(score[j]), lane['id'], float(distances[j]), float(angle[j])))
        candidates.sort()
        if not candidates:
            result['reason'] = 'no_aligned_lane_at_goal'
        elif len(candidates) > 1 and candidates[1][0]-candidates[0][0] <= AMBIGUOUS_SCORE_MARGIN_M:
            result['reason'] = 'ambiguous_lane_at_goal'
        else:
            _, lane, distance, angle = candidates[0]
            result.update(lane_index=lane, status='matched', reason=None,
                          lateral_distance_m=distance, heading_error_rad=angle)
        result['candidate_lane_indices'] = [c[1] for c in candidates]
        rows.append(result)
    return rows
