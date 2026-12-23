"""Uniform-grid interpolation backend.

This backend targets the common case where every axis is evenly spaced.
It uses ``scipy.ndimage.map_coordinates`` under the hood, which can be much
faster than ``scipy.interpolate.RegularGridInterpolator`` for order-1 queries
on dense arrays.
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
    normalize_points,
    normalize_values,
    reshape_output,
)

NDArrayFloat = npt.NDArray[np.floating]


@dataclass(frozen=True)
class UniformGridInterpolator(FlattenArrayInitMixin):
    """Linear interpolator on evenly spaced axes."""

    axes: tuple[NDArrayFloat, ...]
    values: NDArrayFloat
    starts: NDArrayFloat
    steps: NDArrayFloat
    bounds_error: bool = False
    fill_value: float = np.nan

    def __init__(
        self,
        axes: Sequence[npt.ArrayLike],
        values: npt.ArrayLike,
        *,
        bounds_error: bool = False,
        fill_value: float = np.nan,
        rtol: float = 1.0e-10,
        atol: float = 1.0e-12,
    ) -> None:
        if isinstance(axes, np.ndarray) and axes.ndim > 1:
            raise ValueError(
                "axes must be a sequence of 1D arrays; pass a tuple of 1D arrays "
                "instead of a multi-dimensional ndarray"
            )
        norm_axes = tuple(self._normalize_axis(axis, rtol=rtol, atol=atol) for axis in axes)
        array_values = normalize_values(norm_axes, values)

        starts = np.array([axis[0] for axis in norm_axes], dtype=float)
        steps = np.array([axis[1] - axis[0] for axis in norm_axes], dtype=float)

        object.__setattr__(self, "axes", norm_axes)
        object.__setattr__(self, "values", array_values)
        object.__setattr__(self, "starts", starts)
        object.__setattr__(self, "steps", steps)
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
            coords = ((points_2d[active] - self.starts) / self.steps).T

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

    @staticmethod
    def _normalize_axis(
        axis: npt.ArrayLike, *, rtol: float, atol: float
    ) -> NDArrayFloat:
        arr = np.asarray(axis, dtype=float)
        if arr.ndim != 1:
            raise ValueError("each axis must be one-dimensional")
        if arr.size < 2:
            raise ValueError("each axis must contain at least two grid points")
        delta = np.diff(arr)
        if not np.all(delta > 0):
            raise ValueError("axes must be strictly increasing")
        if not np.allclose(delta, delta[0], rtol=rtol, atol=atol):
            raise ValueError("UniformGridInterpolator requires evenly spaced axes")
        return arr

    def _in_bounds(self, points: NDArrayFloat) -> npt.NDArray[np.bool_]:
        lo = self.starts
        hi = np.array([axis[-1] for axis in self.axes], dtype=float)
        return np.all((points >= lo) & (points <= hi), axis=1)
