"""基于 rectified index-space 的 cubic B-spline 网格插值器。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Sequence

import numpy as np
import numpy.typing as npt
from scipy.ndimage import map_coordinates, spline_filter

from ._grid_common import (
    FlattenArrayInitMixin,
    check_bounds,
    check_values_for_nan_policy,
    normalize_axes,
    normalize_points,
    normalize_values,
    reshape_output,
    validate_nan_policy,
)

NDArrayFloat = npt.NDArray[np.floating]


@dataclass(frozen=True)
class CubicSplineGridInterpolator(FlattenArrayInitMixin):
    """在分数 index 坐标上执行 cubic B-spline 插值。

    该实现对应 ``scipy.ndimage.map_coordinates(order=3)`` 的快路径：构造时
    预先计算 spline coefficients，查询时只做 index 坐标映射与查表。注意它
    与 SciPy ``RegularGridInterpolator(method='cubic')`` 在非均匀物理轴上的
    定义不完全相同：这里是 index-space spline，而不是物理坐标下的全局
    tensor-product spline。

    缺失值方面，全局 spline 的系数会受 NaN 影响，无法像局部线性/PCHIP 那样
    在查询点局部忽略缺失值；因此 ``nan_policy='ignore'`` 会直接拒绝含 NaN
    的输入。需要缺失值容错时请使用 ``PchipGridInterpolator`` 或
    ``CubicHermiteGridInterpolator``。
    """

    axes: tuple[NDArrayFloat, ...]
    values: NDArrayFloat
    coeffs: NDArrayFloat
    bounds_error: bool = False
    fill_value: float = np.nan
    nan_policy: str = "propagate"
    prefilter: bool = True
    mode: str = "mirror"
    method: ClassVar[str] = "cubic"

    def __init__(
        self,
        axes: Sequence[npt.ArrayLike],
        values: npt.ArrayLike,
        *,
        bounds_error: bool = False,
        fill_value: float = np.nan,
        nan_policy: str = "propagate",
        prefilter: bool = True,
        mode: str = "mirror",
    ) -> None:
        norm_axes = normalize_axes(axes)
        array_values = normalize_values(norm_axes, values)
        nan_policy = validate_nan_policy(nan_policy)
        check_values_for_nan_policy(array_values, nan_policy)
        if nan_policy == "ignore" and np.isnan(array_values).any():
            raise ValueError(
                "CubicSplineGridInterpolator cannot locally ignore NaN grid "
                "values; fill missing values first or use PchipGridInterpolator/"
                "CubicHermiteGridInterpolator"
            )

        ndim = len(norm_axes)
        value_shape = array_values.shape[ndim:]
        if prefilter:
            if value_shape:
                coeffs = np.empty_like(array_values, dtype=float)
                for idx in np.ndindex(value_shape):
                    spatial = (slice(None),) * ndim + idx
                    coeffs[spatial] = spline_filter(
                        array_values[spatial], order=3, mode=mode
                    )
            else:
                coeffs = np.asarray(
                    spline_filter(array_values, order=3, mode=mode), dtype=float
                )
        else:
            coeffs = array_values

        object.__setattr__(self, "axes", norm_axes)
        object.__setattr__(self, "values", array_values)
        object.__setattr__(self, "coeffs", coeffs)
        object.__setattr__(self, "bounds_error", bounds_error)
        object.__setattr__(self, "fill_value", fill_value)
        object.__setattr__(self, "nan_policy", nan_policy)
        object.__setattr__(self, "prefilter", prefilter)
        object.__setattr__(self, "mode", mode)

    @property
    def ndim(self) -> int:
        return len(self.axes)

    @property
    def value_shape(self) -> tuple[int, ...]:
        return self.values.shape[self.ndim :]

    def __call__(self, points: npt.ArrayLike) -> NDArrayFloat:
        points_2d, leading_shape = normalize_points(points, self.ndim)
        check_bounds(points_2d, self.axes, self.bounds_error)

        in_bounds = self._in_bounds(points_2d)
        out_2d = np.full(
            (points_2d.shape[0],) + self.value_shape, self.fill_value, dtype=float
        )
        if np.any(in_bounds):
            active = np.flatnonzero(in_bounds)
            coords = self._points_to_fractional_indices(points_2d[active]).T
            if not self.value_shape:
                out_2d[active] = map_coordinates(
                    self.coeffs,
                    coords,
                    order=3,
                    mode=self.mode,
                    prefilter=False,
                )
            else:
                active_out = np.empty((active.size,) + self.value_shape, dtype=float)
                for idx in np.ndindex(self.value_shape):
                    spatial = (slice(None),) * self.ndim + idx
                    active_out[(slice(None),) + idx] = map_coordinates(
                        self.coeffs[spatial],
                        coords,
                        order=3,
                        mode=self.mode,
                        prefilter=False,
                    )
                out_2d[active] = active_out

        return reshape_output(out_2d, leading_shape, self.value_shape)

    def _in_bounds(self, points: NDArrayFloat) -> npt.NDArray[np.bool_]:
        in_bounds = np.ones(points.shape[0], dtype=bool)
        for dim, axis in enumerate(self.axes):
            x = points[:, dim]
            in_bounds &= (x >= axis[0]) & (x <= axis[-1])
        return in_bounds

    def _points_to_fractional_indices(self, points: NDArrayFloat) -> NDArrayFloat:
        coords = np.empty_like(points, dtype=float)
        for dim, axis in enumerate(self.axes):
            x = points[:, dim]
            lo = np.searchsorted(axis, x, side="right") - 1
            hi = lo + 1
            lo = np.clip(lo, 0, axis.size - 2)
            hi = np.clip(hi, 1, axis.size - 1)
            x0 = axis[lo]
            x1 = axis[hi]
            w = (x - x0) / (x1 - x0)
            right_edge = x == axis[-1]
            lo[right_edge] = axis.size - 2
            w[right_edge] = 1.0
            coords[:, dim] = lo + w
        return coords
