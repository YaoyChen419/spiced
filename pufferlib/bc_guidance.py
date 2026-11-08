"""RoaD-inspired candidate selection; no expert access is needed at inference.

This module mirrors only DELTA_LOCAL's free-motion update, not collision,
termination, sensing or background traffic. The collector checks real steps.
"""

import numpy as np

ACTION_SCALE = np.array([3.5, 0.1, np.pi / 6], dtype=np.float32)


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def predict_candidates(pose, previous_dx, actions, dt):
    """Return next world poses and executed SI actions, matching drive.h order."""
    actions = np.asarray(actions, dtype=np.float32)
    pose = np.asarray(pose, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 3 or not np.isfinite(actions).all():
        raise ValueError("Expected finite candidate actions [K, 3]")
    if not np.isfinite(pose).all() or not np.isfinite(previous_dx) or not dt > 0:
        raise ValueError("Invalid pose, action history or timestep")
    executed = np.clip(actions, -1, 1) * ACTION_SCALE
    # C: clamp proposed velocity around prev_action_dx / dt, then multiply by dt.
    executed[:, 0] = np.clip(executed[:, 0] / dt,
                             previous_dx / dt - 8.0 * dt,
                             previous_dx / dt + 8.0 * dt) * dt
    limit = np.abs(executed[:, 0]) * np.tan(np.float32(0.7))
    executed[:, 1] = np.clip(executed[:, 1], -limit, limit)
    c, s = np.cos(pose[2]), np.sin(pose[2])
    result = np.empty_like(executed, dtype=np.float64)
    result[:, 0] = pose[0] + c * executed[:, 0] - s * executed[:, 1]
    result[:, 1] = pose[1] + s * executed[:, 0] + c * executed[:, 1]
    result[:, 2] = wrap(pose[2] + executed[:, 2])
    return result, executed


def corner_distance(poses, target, length, width):
    """RMS distance between corresponding vehicle corners, measured in meters."""
    poses = np.atleast_2d(poses)
    corners = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * [length / 2, width / 2]

    def transform(p):
        c, s = np.cos(p[:, 2, None]), np.sin(p[:, 2, None])
        x = p[:, 0, None] + c * corners[:, 0] - s * corners[:, 1]
        y = p[:, 1, None] + s * corners[:, 0] + c * corners[:, 1]
        return np.stack((x, y), axis=-1)

    delta = transform(poses) - transform(np.asarray(target)[None])
    return np.sqrt(np.square(delta).sum(-1).mean(-1))


def select_candidate(pose, previous_dx, candidates, target, dt, length, width):
    poses, executed = predict_candidates(pose, previous_dx, candidates, dt)
    # Store an executable canonical command, rather than an arbitrarily large
    # Gaussian command whose longitudinal component would be clipped by C.
    canonical = executed / ACTION_SCALE
    valid = (np.abs(canonical) <= 1 + 1e-6).all(-1)
    scores = corner_distance(poses, target, length, width)
    scores[~valid] = np.inf
    if not np.isfinite(scores).any():
        raise ValueError("No executable candidate in normalized action bounds")
    index = int(np.argmin(scores))
    return np.clip(canonical[index], -1, 1), index, scores, poses


def executed_from_poses(before, after):
    delta = np.asarray(after[:2]) - before[:2]
    c, s = np.cos(before[2]), np.sin(before[2])
    return np.array([c * delta[0] + s * delta[1],
                     -s * delta[0] + c * delta[1], wrap(after[2] - before[2])])
