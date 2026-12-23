"""Rectified-grid interpolation backend.

This backend keeps the public API in physical coordinates on possibly
nonuniform axes, but executes the interpolation in fractional index space.
That gives us a fast path based on ``scipy.ndimage.map_coordinates`` while
remaining compatible with real stellar-model grids whose axes are not evenly
spaced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import numpy.typing as npt
from scipy.ndimage import map_coordinates

from ._grid_common import (
    FlattenArrayInitMixin,
    check_bounds,
    normalize_axes,
    normalize_points,
    normalize_values,
    reshape_output,
)

NDArrayFloat = npt.NDArray[np.floating]


@dataclass(frozen=True)
class RectifiedGridInterpolator(FlattenArrayInitMixin):
    """Linear interpolator on monotonic but not necessarily uniform axes."""

    axes: tuple[NDArrayFloat, ...]
    values: NDArrayFloat
    bounds_error: bool = False
    fill_value: float = np.nan

    def __init__(
        self,
        axes: Sequence[npt.ArrayLike],
        values: npt.ArrayLike,
        *,
        bounds_error: bool = False,
        fill_value: float = np.nan,
    ) -> None:
        norm_axes = normalize_axes(axes)
        array_values = normalize_values(norm_axes, values)

        object.__setattr__(self, "axes", norm_axes)
        object.__setattr__(self, "values", array_values)
        object.__setattr__(self, "bounds_error", bounds_error)
        object.__setattr__(self, "fill_value", fill_value)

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

        out = np.full((points_2d.shape[0],) + self.value_shape, self.fill_value, dtype=float)
        if np.any(in_bounds):
            active = np.flatnonzero(in_bounds)
            coords = self._points_to_fractional_indices(points_2d[active]).T

            if not self.value_shape:
                out[active] = map_coordinates(
                    self.values,
                    coords,
                    order=1,
                    mode="nearest",
                    prefilter=False,
                )
            else:
                active_out = np.empty((active.size,) + self.value_shape, dtype=float)
                for idx in np.ndindex(self.value_shape):
                    active_out[(slice(None),) + idx] = map_coordinates(
                        self.values[(slice(None),) * self.ndim + idx],
                        coords,
                        order=1,
                        mode="nearest",
                        prefilter=False,
                    )
                out[active] = active_out

        return reshape_output(out, leading_shape, self.value_shape)

    def _in_bounds(self, points: NDArrayFloat) -> npt.NDArray[np.bool_]:
        lo = np.array([axis[0] for axis in self.axes], dtype=float)
        hi = np.array([axis[-1] for axis in self.axes], dtype=float)
        return np.all((points >= lo) & (points <= hi), axis=1)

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
