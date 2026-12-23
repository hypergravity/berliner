"""Numba 加速的 float32 线性网格插值器。"""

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
def _evaluate_numba_f32(
    axes,
    values_flat: np.ndarray,
    strides: np.ndarray,
    points: np.ndarray,
    fill_value: np.float32,
) -> np.ndarray:
    n_point = points.shape[0]
    ndim = len(axes)
    value_size = values_flat.shape[1]
    out = np.empty((n_point, value_size), dtype=np.float32)
    lo_buf = np.empty(ndim, dtype=np.int64)
    w_buf = np.empty(ndim, dtype=np.float32)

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

            x0 = axis[lo]
            x1 = axis[lo + 1]
            w = (x - x0) / (x1 - x0)
            if x == axis[-1]:
                lo = axis.size - 2
                w = np.float32(1.0)

            lo_buf[d] = lo
            w_buf[d] = w

        if not in_bounds:
            for k in range(value_size):
                out[i, k] = fill_value
            continue

        for k in range(value_size):
            out[i, k] = np.float32(0.0)

        n_corner = 1 << ndim
        for corner in range(n_corner):
            flat_idx = 0
            weight = np.float32(1.0)
            for d in range(ndim):
                if (corner >> d) & 1:
                    flat_idx += (lo_buf[d] + 1) * strides[d]
                    weight *= w_buf[d]
                else:
                    flat_idx += lo_buf[d] * strides[d]
                    weight *= np.float32(1.0) - w_buf[d]
            if weight != np.float32(0.0):
                for k in range(value_size):
                    out[i, k] += weight * values_flat[flat_idx, k]

    return out


@njit(cache=True)
def _evaluate_numba_f32_ignore(
    axes,
    values_flat: np.ndarray,
    strides: np.ndarray,
    points: np.ndarray,
    fill_value: np.float32,
) -> np.ndarray:
    n_point = points.shape[0]
    ndim = len(axes)
    value_size = values_flat.shape[1]
    out = np.empty((n_point, value_size), dtype=np.float32)
    lo_buf = np.empty(ndim, dtype=np.int64)
    w_buf = np.empty(ndim, dtype=np.float32)
    acc_buf = np.empty(value_size, dtype=np.float32)
    wsum_buf = np.empty(value_size, dtype=np.float32)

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

            x0 = axis[lo]
            x1 = axis[lo + 1]
            w = (x - x0) / (x1 - x0)
            if x == axis[-1]:
                lo = axis.size - 2
                w = np.float32(1.0)

            lo_buf[d] = lo
            w_buf[d] = w

        if not in_bounds:
            for k in range(value_size):
                out[i, k] = fill_value
            continue

        for k in range(value_size):
            acc_buf[k] = np.float32(0.0)
            wsum_buf[k] = np.float32(0.0)

        n_corner = 1 << ndim
        for corner in range(n_corner):
            flat_idx = 0
            weight = np.float32(1.0)
            for d in range(ndim):
                if (corner >> d) & 1:
                    flat_idx += (lo_buf[d] + 1) * strides[d]
                    weight *= w_buf[d]
                else:
                    flat_idx += lo_buf[d] * strides[d]
                    weight *= np.float32(1.0) - w_buf[d]
            if weight != np.float32(0.0):
                for k in range(value_size):
                    val = values_flat[flat_idx, k]
                    if val == val:
                        acc_buf[k] += weight * val
                        wsum_buf[k] += weight

        for k in range(value_size):
            if wsum_buf[k] > np.float32(0.0):
                out[i, k] = acc_buf[k] / wsum_buf[k]
            else:
                out[i, k] = fill_value

    return out


@dataclass(frozen=True)
class NumbaRegularGridInterpolatorFloat32(FlattenArrayInitMixin):
    """float32 存储与计算的 Numba 线性网格插值器。

    该版本把 axes、values、points 和输出都转为 float32，以降低内存占用并
    提升高维 dense grid 的随机访存吞吐。代价是相对 float64 的舍入误差；
    如果对数值精度敏感，请使用 ``NumbaRegularGridInterpolator``。
    """

    axes: tuple[NDArrayFloat, ...]
    values: NDArrayFloat
    values_flat: NDArrayFloat
    strides: npt.NDArray[np.int64]
    bounds_error: bool = False
    fill_value: float = np.nan
    nan_policy: str = "propagate"
    method: ClassVar[str] = "linear"
    precision: ClassVar[str] = "float32"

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
        array_values = normalize_values(norm_axes, values, dtype=np.float32)
        nan_policy = validate_nan_policy(nan_policy)
        check_values_for_nan_policy(array_values, nan_policy)

        value_shape = array_values.shape[len(norm_axes) :]
        value_size = int(np.prod(value_shape, dtype=np.int64)) if value_shape else 1
        values_flat = np.ascontiguousarray(array_values).reshape(-1, value_size)
        strides = compute_strides(norm_axes)
        axes32 = tuple(axis.astype(np.float32) for axis in norm_axes)

        object.__setattr__(self, "axes", axes32)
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
        points_2d, leading_shape = normalize_points(
            points, self.ndim, dtype=np.float32
        )
        check_bounds(points_2d, self.axes, self.bounds_error)
        fill_value_32 = np.float32(self.fill_value)

        if self.nan_policy == "ignore":
            out_2d = _evaluate_numba_f32_ignore(
                self.axes,
                self.values_flat,
                self.strides,
                points_2d,
                fill_value_32,
            )
        else:
            out_2d = _evaluate_numba_f32(
                self.axes,
                self.values_flat,
                self.strides,
                points_2d,
                fill_value_32,
            )

        if self.value_shape:
            out = out_2d.reshape((out_2d.shape[0],) + self.value_shape)
        else:
            out = out_2d[:, 0]
        return reshape_output(out, leading_shape, self.value_shape)
