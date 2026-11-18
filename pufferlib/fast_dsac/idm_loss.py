"""Detached IDM references regularize only the current Gaussian mean.

Return per-learning-position terms; the caller applies the existing replay_mean
with PER weights/masks and independent longitudinal/lateral coefficients.
Scales and tolerances must be explicit, in normalized delta_local action units.
"""
import math
import torch
from torch.nn import functional as F


def validate_error_scales(scales, tolerances):
    for values, positive in ((scales, True), (tolerances, False)):
        if (not isinstance(values, (tuple, list)) or len(values) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v)
                       or (v <= 0 if positive else v < 0) for v in values)):
            raise ValueError("IDM requires three positive scales and three nonnegative tolerances")
    return tuple(float(v) for v in scales), tuple(float(v) for v in tolerances)


def mean_regularization(mean, reference, weights, *, scales, tolerances):
    """SmoothL1(max(abs(mu-ref)-tolerance,0)/scale), beta=1.

    Lateral displacement and heading contribute their mean, so the lateral
    coefficient weights one term, independent of its two-component encoding.
    Zero-weight components are masked BEFORE arithmetic, including NaN padding.
    References and gate weights are constants for differentiation.
    """
    scales, tolerances = validate_error_scales(scales, tolerances)
    if mean.shape != reference.shape or mean.shape[-1] != 3 or weights.shape != mean.shape[:-1] + (2,):
        raise ValueError("IDM mean/reference require [...,3] and weights [...,2]")
    mean = mean.float()
    reference = reference.detach().to(mean)
    weights = weights.detach().to(mean)
    component_weights = torch.stack((weights[..., 0], weights[..., 1], weights[..., 1]), -1)
    active = component_weights > 0
    difference = torch.where(active, mean, 0.) - torch.where(active, reference, 0.)
    error = (difference.abs() - mean.new_tensor(tolerances)).clamp_min(0.) / mean.new_tensor(scales)
    terms = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=1.)
    terms = terms * component_weights
    return terms[..., 0], terms[..., 1:].mean(-1)


def regularization_spec(values=None):
    values = {} if values is None else dict(values)
    allowed = {'lambda_x', 'lambda_y', 'scales', 'tolerances'}
    if set(values) - allowed: raise ValueError('Unknown IDM regularization settings')
    result = dict(lambda_x=0., lambda_y=0., scales=None, tolerances=None)
    result.update(values)
    for key in ('lambda_x', 'lambda_y'):
        v = result[key]
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError('IDM coefficients must be finite and nonnegative')
        result[key] = float(v)
    if result['scales'] is not None or result['tolerances'] is not None:
        scales, tolerances = validate_error_scales(result['scales'], result['tolerances'])
        result.update(scales=list(scales), tolerances=list(tolerances))
    elif result['lambda_x'] or result['lambda_y']:
        raise ValueError('Nonzero IDM coefficients require explicit scales and tolerances')
    return result
