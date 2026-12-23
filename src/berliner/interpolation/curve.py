"""Curve resampling helpers used by structure-preserving interpolation."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import numpy.typing as npt

NDArrayFloat = npt.NDArray[np.floating]


def curve_segment_length(
    points: npt.ArrayLike, metric: npt.ArrayLike | None = None
) -> NDArrayFloat:
    """Return per-segment lengths along a polyline."""

    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2:
        raise ValueError("points must have shape (n_point, n_dim)")
    delta = np.diff(pts, axis=0, prepend=pts[[0]])
    if metric is not None:
        delta = delta * np.asarray(metric, dtype=float)
    return np.sqrt(np.sum(delta * delta, axis=1))


def cumulative_curve_length(
    points: npt.ArrayLike, metric: npt.ArrayLike | None = None
) -> NDArrayFloat:
    """Return cumulative arc length along a polyline."""

    return np.cumsum(curve_segment_length(points, metric=metric))


def resample_curve_by_length(
    points: npt.ArrayLike,
    *,
    n_samples: int | None = None,
    samples: npt.ArrayLike | None = None,
    metric: npt.ArrayLike | None = None,
) -> NDArrayFloat:
    """Resample a curve against normalized cumulative arc length."""

    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2:
        raise ValueError("points must have shape (n_point, n_dim)")
    if (n_samples is None) == (samples is None):
        raise ValueError("provide exactly one of n_samples or samples")

    arc = cumulative_curve_length(pts, metric=metric)
    if arc[-1] == 0:
        if n_samples is None:
            query = np.asarray(samples, dtype=float)
        else:
            query = np.linspace(0.0, 1.0, n_samples)
        return np.repeat(pts[[0]], query.size, axis=0)

    t = arc / arc[-1]
    query = (
        np.linspace(0.0, 1.0, n_samples)
        if n_samples is not None
        else np.asarray(samples, dtype=float)
    )
    out = np.empty((query.size, pts.shape[1]), dtype=float)
    for dim in range(pts.shape[1]):
        out[:, dim] = np.interp(query, t, pts[:, dim])
    return out


def blend_curves(
    curves: Sequence[npt.ArrayLike],
    weights: Iterable[float],
    *,
    n_samples: int | None = None,
    metric: npt.ArrayLike | None = None,
) -> NDArrayFloat:
    """Blend multiple curves after resampling them on normalized arc length."""

    curve_arrays = [np.asarray(curve, dtype=float) for curve in curves]
    if not curve_arrays:
        raise ValueError("at least one curve is required")
    ndim = curve_arrays[0].shape[1]
    if any(curve.ndim != 2 or curve.shape[1] != ndim for curve in curve_arrays):
        raise ValueError("all curves must have shape (n_point, n_dim) with common n_dim")

    weight_arr = np.asarray(list(weights), dtype=float)
    if weight_arr.shape != (len(curve_arrays),):
        raise ValueError("weights must match the number of curves")
    if np.sum(weight_arr) == 0:
        raise ValueError("weights must not sum to zero")
    norm_w = weight_arr / np.sum(weight_arr)

    if n_samples is None:
        n_samples = max(curve.shape[0] for curve in curve_arrays)

    resampled = np.stack(
        [
            resample_curve_by_length(curve, n_samples=n_samples, metric=metric)
            for curve in curve_arrays
        ],
        axis=0,
    )
    return np.tensordot(norm_w, resampled, axes=(0, 0))
