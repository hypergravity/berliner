"""Hermite 类网格插值器的共享基类。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Sequence

import numpy as np
import numpy.typing as npt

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
from ._hermite_kernel import _evaluate_hermite

NDArrayFloat = npt.NDArray[np.floating]


@dataclass(frozen=True)
class _HermiteGridInterpolatorBase(FlattenArrayInitMixin):
    """基于局部 4 点 stencil 的 tensor-product Hermite 插值器基类。"""

    axes: tuple[NDArrayFloat, ...]
    values: NDArrayFloat
    values_flat: NDArrayFloat
    strides: npt.NDArray[np.int64]
    bounds_error: bool = False
    fill_value: float = np.nan
    nan_policy: str = "propagate"
    _slope_mode: ClassVar[int] = 0
    method: ClassVar[str] = "hermite"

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

        out_2d = _evaluate_hermite(
            self.axes,
            self.values_flat,
            self.strides,
            points_2d,
            self.fill_value,
            self.nan_policy == "ignore",
            self._slope_mode,
        )

        if self.value_shape:
            out = out_2d.reshape((out_2d.shape[0],) + self.value_shape)
        else:
            out = out_2d[:, 0]
        return reshape_output(out, leading_shape, self.value_shape)
