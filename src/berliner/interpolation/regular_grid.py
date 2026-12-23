"""Dense regular-grid interpolation utilities.

This module provides a small, dependency-light multilinear interpolator.
The design is intentionally batch-first:

- the input query array is ``(..., n_dim)``
- the output preserves any trailing value dimensions
- the implementation stores no pandas metadata or scipy objects

That gives us a simple kernel we can evolve later into numba/jax/gpu backends
without changing the public API.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence

import numpy as np
import numpy.typing as npt

from ._grid_common import (
    FlattenArrayInitMixin,
    check_bounds,
    normalize_axes,
    normalize_points,
    normalize_values,
    reshape_output,
)

ArrayLike1D = npt.ArrayLike
NDArrayFloat = npt.NDArray[np.floating]


@dataclass(frozen=True)
class RegularGridInterpolator(FlattenArrayInitMixin):
    """Multilinear interpolator on a dense regular grid.

    Parameters
    ----------
    axes
        Monotonic one-dimensional axis arrays, one per interpolation dimension.
    values
        Grid values with shape ``(len(axis0), len(axis1), ..., *value_shape)``.
    bounds_error
        If ``True``, querying outside the grid raises ``ValueError``.
        Otherwise out-of-bounds rows are filled with ``fill_value``.
    fill_value
        Value used for out-of-bounds rows when ``bounds_error`` is ``False``.
    """

    axes: tuple[NDArrayFloat, ...]
    values: NDArrayFloat
    bounds_error: bool = False
    fill_value: float = np.nan

    def __init__(
        self,
        axes: Sequence[ArrayLike1D],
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
        return self.evaluate(points)

    def evaluate(self, points: npt.ArrayLike) -> NDArrayFloat:
        """Interpolate values at query points.

        Parameters
        ----------
        points
            Array with shape ``(..., n_dim)``.
        """

        points_2d, leading_shape = normalize_points(points, self.ndim)
        check_bounds(points_2d, self.axes, self.bounds_error)
        n_point = points_2d.shape[0]

        lower_indices = np.empty((n_point, self.ndim), dtype=np.int64)
        weights = np.empty((n_point, self.ndim), dtype=float)
        in_bounds = np.ones(n_point, dtype=bool)

        for dim, axis in enumerate(self.axes):
            x = points_2d[:, dim]
            lo, w, ok = self._axis_lookup(axis, x)
            lower_indices[:, dim] = lo
            weights[:, dim] = w
            in_bounds &= ok

        out = np.full((n_point,) + self.value_shape, self.fill_value, dtype=float)
        if not np.any(in_bounds):
            return reshape_output(out, leading_shape, self.value_shape)

        active = np.flatnonzero(in_bounds)
        active_idx = lower_indices[active]
        active_w = weights[active]
        active_out = np.zeros((active.size,) + self.value_shape, dtype=float)

        for corner in product((0, 1), repeat=self.ndim):
            corner_arr = np.asarray(corner, dtype=np.int64)
            corner_weight = np.prod(
                np.where(corner_arr[None, :] == 1, active_w, 1.0 - active_w),
                axis=1,
            )
            gather_idx = tuple((active_idx[:, dim] + corner_arr[dim]) for dim in range(self.ndim))
            corner_values = self.values[gather_idx]
            active_out += corner_weight.reshape((-1,) + (1,) * len(self.value_shape)) * corner_values

        out[active] = active_out
        return reshape_output(out, leading_shape, self.value_shape)

    @staticmethod
    def _axis_lookup(
        axis: NDArrayFloat, x: NDArrayFloat
    ) -> tuple[npt.NDArray[np.int64], NDArrayFloat, npt.NDArray[np.bool_]]:
        lo = np.searchsorted(axis, x, side="right") - 1
        hi = lo + 1

        in_bounds = (x >= axis[0]) & (x <= axis[-1])

        lo = np.clip(lo, 0, axis.size - 2)
        hi = np.clip(hi, 1, axis.size - 1)

        x0 = axis[lo]
        x1 = axis[hi]
        w = (x - x0) / (x1 - x0)

        # Exact right-edge hits should land on the last cell with unit weight.
        right_edge = x == axis[-1]
        lo[right_edge] = axis.size - 2
        w[right_edge] = 1.0

        return lo, w, in_bounds
