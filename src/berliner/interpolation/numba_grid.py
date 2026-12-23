"""Numba 加速的 dense 线性网格插值器。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Sequence

import numpy as np
import numpy.typing as npt
from numba import njit

from ._grid_common import (
    FlattenArrayInitMixin,
    check_bounds,
    check_values_for_nan_policy,
    compute_strides,
    normalize_axes,
    normalize_points,
    normalize_values,
    reshape_output,
    validate_nan_policy,
)

NDArrayFloat = npt.NDArray[np.floating]


@njit(cache=True)
def _evaluate_numba(
    axes,
    values_flat: np.ndarray,
    strides: np.ndarray,
    points: np.ndarray,
    fill_value: float,
) -> np.ndarray:
    n_point = points.shape[0]
    ndim = len(axes)
    value_size = values_flat.shape[1]
    out = np.empty((n_point, value_size), dtype=np.float64)
    lo_buf = np.empty(ndim, dtype=np.int64)
    w_buf = np.empty(ndim, dtype=np.float64)

    for i in range(n_point):
        in_bounds = True
        for d in range(ndim):
            axis = axes[d]
            x = points[i, d]
            if x != x or x < axis[0] or x > axis[-1]:
                in_bounds = False
                break

            lo = np.searchsorted(axis, x, side="right") - 1
            if lo < 0:
                lo = 0
            if lo > axis.size - 2:
                lo = axis.size - 2

            hi = lo + 1
            x0 = axis[lo]
            x1 = axis[hi]
            w = (x - x0) / (x1 - x0)

            if x == axis[-1]:
                lo = axis.size - 2
                w = 1.0

            lo_buf[d] = lo
            w_buf[d] = w

        if not in_bounds:
            for k in range(value_size):
                out[i, k] = fill_value
            continue

        for k in range(value_size):
            out[i, k] = 0.0

        n_corner = 1 << ndim
        for corner in range(n_corner):
            flat_idx = 0
            weight = 1.0
            for d in range(ndim):
                if (corner >> d) & 1:
                    flat_idx += (lo_buf[d] + 1) * strides[d]
                    weight *= w_buf[d]
                else:
                    flat_idx += lo_buf[d] * strides[d]
                    weight *= 1.0 - w_buf[d]
            if weight != 0.0:
                for k in range(value_size):
                    out[i, k] += weight * values_flat[flat_idx, k]

    return out


@njit(cache=True)
def _evaluate_numba_ignore(
    axes,
    values_flat: np.ndarray,
    strides: np.ndarray,
    points: np.ndarray,
    fill_value: float,
) -> np.ndarray:
    n_point = points.shape[0]
    ndim = len(axes)
    value_size = values_flat.shape[1]
    out = np.empty((n_point, value_size), dtype=np.float64)
    lo_buf = np.empty(ndim, dtype=np.int64)
    w_buf = np.empty(ndim, dtype=np.float64)
    acc_buf = np.empty(value_size, dtype=np.float64)
    wsum_buf = np.empty(value_size, dtype=np.float64)

    for i in range(n_point):
        in_bounds = True
        for d in range(ndim):
            axis = axes[d]
            x = points[i, d]
            if x != x or x < axis[0] or x > axis[-1]:
                in_bounds = False
                break

            lo = np.searchsorted(axis, x, side="right") - 1
            if lo < 0:
                lo = 0
            if lo > axis.size - 2:
                lo = axis.size - 2

            hi = lo + 1
            x0 = axis[lo]
            x1 = axis[hi]
            w = (x - x0) / (x1 - x0)

            if x == axis[-1]:
                lo = axis.size - 2
                w = 1.0

            lo_buf[d] = lo
            w_buf[d] = w

        if not in_bounds:
            for k in range(value_size):
                out[i, k] = fill_value
            continue

        for k in range(value_size):
            acc_buf[k] = 0.0
            wsum_buf[k] = 0.0

        n_corner = 1 << ndim
        for corner in range(n_corner):
            flat_idx = 0
            weight = 1.0
            for d in range(ndim):
                if (corner >> d) & 1:
                    flat_idx += (lo_buf[d] + 1) * strides[d]
                    weight *= w_buf[d]
                else:
                    flat_idx += lo_buf[d] * strides[d]
                    weight *= 1.0 - w_buf[d]
            if weight != 0.0:
                for k in range(value_size):
                    val = values_flat[flat_idx, k]
                    if val == val:
                        acc_buf[k] += weight * val
                        wsum_buf[k] += weight

        for k in range(value_size):
            if wsum_buf[k] > 0.0:
                out[i, k] = acc_buf[k] / wsum_buf[k]
            else:
                out[i, k] = fill_value

    return out


@dataclass(frozen=True)
class NumbaRegularGridInterpolator(FlattenArrayInitMixin):
    """Numba 加速的规则网格线性插值器。"""

    axes: tuple[NDArrayFloat, ...]
    values: NDArrayFloat
    values_flat: NDArrayFloat
    strides: npt.NDArray[np.int64]
    bounds_error: bool = False
    fill_value: float = np.nan
    nan_policy: str = "propagate"
    method: ClassVar[str] = "linear"

    def __init__(
        self,
        axes: Sequence[npt.ArrayLike],
        values: npt.ArrayLike,
        *,
        bounds_error: bool = False,
        fill_value: float = np.nan,
        nan_policy: str = "propagate",
    ) -> None:
        norm_axes = normalize_axes(axes)
        array_values = normalize_values(norm_axes, values)
        nan_policy = validate_nan_policy(nan_policy)
        check_values_for_nan_policy(array_values, nan_policy)

        value_shape = array_values.shape[len(norm_axes) :]
        value_size = int(np.prod(value_shape, dtype=np.int64)) if value_shape else 1
        values_flat = np.ascontiguousarray(array_values).reshape(-1, value_size)
        strides = compute_strides(norm_axes)

        object.__setattr__(self, "axes", norm_axes)
        object.__setattr__(self, "values", array_values)
        object.__setattr__(self, "values_flat", values_flat)
        object.__setattr__(self, "strides", strides)
        object.__setattr__(self, "bounds_error", bounds_error)
        object.__setattr__(self, "fill_value", fill_value)
        object.__setattr__(self, "nan_policy", nan_policy)

    @property
    def ndim(self) -> int:
        return len(self.axes)

    @property
    def value_shape(self) -> tuple[int, ...]:
        return self.values.shape[self.ndim :]

    def __call__(self, points: npt.ArrayLike) -> NDArrayFloat:
        points_2d, leading_shape = normalize_points(points, self.ndim)
        check_bounds(points_2d, self.axes, self.bounds_error)

        if self.nan_policy == "ignore":
            out_2d = _evaluate_numba_ignore(
                self.axes,
                self.values_flat,
                self.strides,
                points_2d,
                self.fill_value,
            )
        else:
            out_2d = _evaluate_numba(
                self.axes,
                self.values_flat,
                self.strides,
                points_2d,
                self.fill_value,
            )

        if self.value_shape:
            out = out_2d.reshape((out_2d.shape[0],) + self.value_shape)
        else:
            out = out_2d[:, 0]
        return reshape_output(out, leading_shape, self.value_shape)
