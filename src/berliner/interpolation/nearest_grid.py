"""Numba 加速的最近邻网格插值器。"""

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
def _evaluate_nearest(
    axes,
    values_flat: np.ndarray,
    strides: np.ndarray,
    points: np.ndarray,
    fill_value: float,
    nan_ignore: bool,
) -> np.ndarray:
    n_point = points.shape[0]
    ndim = len(axes)
    value_size = values_flat.shape[1]
    out = np.empty((n_point, value_size), dtype=np.float64)
    nearest_idx = np.empty(ndim, dtype=np.int64)
    lo_buf = np.empty(ndim, dtype=np.int64)
    t_buf = np.empty(ndim, dtype=np.float64)

    for i in range(n_point):
        in_bounds = True
        for d in range(ndim):
            axis = axes[d]
            n = axis.size
            x = points[i, d]
            if x != x or x < axis[0] or x > axis[-1]:
                in_bounds = False
                break

            if x == axis[-1]:
                lo = n - 2
                t = 1.0
                idx = n - 1
            else:
                lo = np.searchsorted(axis, x, side="right") - 1
                if lo < 0:
                    lo = 0
                if lo > n - 2:
                    lo = n - 2
                x0 = axis[lo]
                x1 = axis[lo + 1]
                t = (x - x0) / (x1 - x0)
                # 与 SciPy 的 nearest 一致：正好在中点时取较小索引。
                if x - x0 <= x1 - x:
                    idx = lo
                else:
                    idx = lo + 1

            lo_buf[d] = lo
            t_buf[d] = t
            nearest_idx[d] = idx

        if not in_bounds:
            for k in range(value_size):
                out[i, k] = fill_value
            continue

        flat_idx = 0
        for d in range(ndim):
            flat_idx += nearest_idx[d] * strides[d]

        need_search = False
        for k in range(value_size):
            val = values_flat[flat_idx, k]
            out[i, k] = val
            if val != val:
                need_search = True

        if not nan_ignore or not need_search:
            continue

        # ignore 策略下，若最近节点在某分量上缺失，则在包含查询点的 cell
        # 内的 2^ndim 个角点中，找该分量上距离最近且有限的节点。
        n_corner = 1 << ndim
        for k in range(value_size):
            if out[i, k] == out[i, k]:
                continue
            best_dist2 = np.inf
            best_val = fill_value
            for corner in range(n_corner):
                tmp = corner
                flat_corner = 0
                dist2 = 0.0
                for d in range(ndim - 1, -1, -1):
                    bit = tmp % 2
                    tmp //= 2
                    flat_corner += (lo_buf[d] + bit) * strides[d]
                    diff = bit - t_buf[d]
                    dist2 += diff * diff
                val = values_flat[flat_corner, k]
                if val == val and dist2 < best_dist2:
                    best_dist2 = dist2
                    best_val = val
            out[i, k] = best_val

    return out


@dataclass(frozen=True)
class NearestGridInterpolator(FlattenArrayInitMixin):
    """规则网格最近邻插值器。"""

    axes: tuple[NDArrayFloat, ...]
    values: NDArrayFloat
    values_flat: NDArrayFloat
    strides: npt.NDArray[np.int64]
    bounds_error: bool = False
    fill_value: float = np.nan
    nan_policy: str = "propagate"
    method: ClassVar[str] = "nearest"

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

        out_2d = _evaluate_nearest(
            self.axes,
            self.values_flat,
            self.strides,
            points_2d,
            self.fill_value,
            self.nan_policy == "ignore",
        )

        if self.value_shape:
            out = out_2d.reshape((out_2d.shape[0],) + self.value_shape)
        else:
            out = out_2d[:, 0]
        return reshape_output(out, leading_shape, self.value_shape)
