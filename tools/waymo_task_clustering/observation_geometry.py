"""CPU geometry primitives for the observation interface. No simulator/trajectory access."""
import numpy as np


def ego_frame(points, position, heading):
    points = np.asarray(points, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] not in (2,3) or position.shape != (points.shape[1],):
        raise ValueError('Expected Nx2/Nx3 positions and matching ego position')
    if not np.isfinite(points).all() or not np.isfinite(position).all() or not np.isfinite(heading):
        raise ValueError('Non-finite geometry')
    local = points-position
    c,s = np.cos(heading),np.sin(heading)
    local[:,:2] = local[:,:2] @ np.array([[c,-s],[s,c]])
    return local.astype(np.float32)


def relative_velocity(velocities, ego_velocity, heading):
    return ego_frame(velocities, ego_velocity, heading)


def relative_heading(headings, ego_heading):
    delta=np.asarray(headings)-ego_heading
    return np.arctan2(np.sin(delta),np.cos(delta)).astype(np.float32)


def preserve_baseline(observation, baseline_row):
    row=np.asarray(baseline_row)
    if row.ndim!=1 or row.size<12 or not np.isfinite(row[:12]).all():
        raise ValueError('Expected current delta_local observation row')
    observation['baseline_ego'][:]=row[:12]
    return observation


def select_visible(points, position, heading, radius, height_tolerance, capacity):
    local=ego_frame(points,position,heading)
    if radius<=0 or height_tolerance<0 or type(capacity) is not int or capacity<=0:
        raise ValueError('Invalid visibility limits')
    distance=np.linalg.norm(local[:,:2],axis=1)
    valid=(distance<=radius)&(np.abs(local[:,2])<=height_tolerance) if local.shape[1]==3 else distance<=radius
    # Stable tie-breaking: original input order, not distance-dependent randomness.
    candidates=np.flatnonzero(valid)
    order=candidates[np.argsort(distance[candidates],kind='stable')]
    return local[order[:capacity]],order[:capacity],dict(available=len(order),kept=min(len(order),capacity),truncated=max(0,len(order)-capacity))
