"""Loss functions shared by Gnome and optimizer-comparison baselines."""

import math

import torch


def _validate_relative_l2_smoothing(smoothing):
    if isinstance(smoothing, bool) or not math.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("relative_l2_smoothing must be finite and positive")


def _relative_l2_terms(pred, target, smoothing):
    """Normalized residual, target norm, and smoothed relative residual norm."""
    if pred.shape != target.shape or pred.ndim < 1 or pred.shape[0] == 0:
        raise ValueError("relative_l2 requires matching, nonempty batched prediction and target shapes")
    f, y = pred.reshape(pred.shape[0], -1), target.reshape(target.shape[0], -1)
    a = y.norm(dim=1, keepdim=True)
    if not torch.all(torch.isfinite(a) & (a > 0)):
        raise ValueError("relative_l2 requires finite, nonzero target norms for every sample")
    u = (f - y) / a
    h = (u.square().sum(dim=1, keepdim=True) + smoothing**2).sqrt()
    return u, a, h


def relative_l2_loss(pred, target, smoothing=1e-4, reduction="mean"):
    """Smoothed per-sample relative L2: ``sqrt(e**2 + tau**2) - tau``.

    ``e = ||pred-target|| / ||target||`` flattens all non-batch axes. Smoothing
    is a dimensionless relative-error threshold, independent of optimizer
    damping. Targets with zero or nonfinite norms are rejected. ``reduction``
    is ``'mean'``, ``'sum'``, or ``'none'`` (one value per sample).
    """
    _validate_relative_l2_smoothing(smoothing)
    u, _, h = _relative_l2_terms(pred, target, smoothing)
    # Rationalization avoids subtracting nearly equal numbers near an exact fit.
    values = (u.square().sum(dim=1, keepdim=True) / (h + smoothing)).squeeze(1)
    if reduction == "none":
        return values
    if reduction == "sum":
        return values.sum()
    if reduction == "mean":
        return values.mean()
    raise ValueError("reduction must be 'mean', 'sum', or 'none'")
