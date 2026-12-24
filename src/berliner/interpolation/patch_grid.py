"""Multi-patch (mosaic) interpolation over locally regular sub-grids.

This module provides :class:`PatchGridInterpolator`, which stitches a set of
locally regular rectilinear grids into one global interpolator.  Each
:class:`Patch` stores its own axes, values, coordinate mapping and optional
clamping rule; a :class:`WeightPolicy` decides which patch(es) a query point
should use, and with which weights.

The design separates two concerns:

- :class:`Patch` and :class:`PatchGridInterpolator` only deal with geometry:
  local multilinear interpolation and weighted accumulation.
- :class:`WeightPolicy` encodes domain selection rules (for example the YBC
  library blending rules) and returns ``(patch_ids, weights)`` per query.

Unlike :class:`~berliner.interpolation.regular_grid.RegularGridInterpolator`,
the global domain does not need to be a complete rectilinear tensor product:
patches may be non-overlapping, partially overlapping, or have different
local axes and coordinate columns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from ._grid_common import normalize_points, reshape_output
from .regular_grid import RegularGridInterpolator

NDArrayFloat = npt.NDArray[np.floating]
NDArrayInt = npt.NDArray[np.int64]


@runtime_checkable
class WeightPolicy(Protocol):
    """Protocol for patch selection and blending policies.

    A policy receives a 2-D array of query points with shape ``(n_points,
    input_ndim)`` and returns two 2-D arrays of shape ``(n_points, k)``:
    ``patch_ids`` (integers, ``-1`` for unused terms) and ``weights``
    (non-negative floats).  Weights need not sum to one on input; they are
    normalized per query row by :class:`PatchGridInterpolator`.
    """

    def select(self, points: NDArrayFloat) -> tuple[NDArrayInt, NDArrayFloat]:
        """Return ``(patch_ids, weights)`` for the requested points."""


@dataclass(frozen=True)
class Patch:
    """A local rectilinear sub-grid.

    Parameters
    ----------
    axes : Sequence[npt.ArrayLike]
        Monotonic 1-D axes of the local grid.
    values : npt.ArrayLike
        Grid values with shape
        ``tuple(len(axis) for axis in axes) + value_shape``.
    patch_id : int, optional
        Non-negative integer identifier used by policies and
        :meth:`PatchGridInterpolator.evaluate_weighted`.  IDs must be unique
        within a :class:`PatchGridInterpolator`.
    coord_indices : tuple[int, ...] | None, optional
        Column indices mapping local axes to columns of the global query
        points.  Defaults to ``tuple(range(len(axes)))``.
    clamp : bool, optional
        If ``True``, local query coordinates are clamped to the local axes
        bounds before interpolation.  If ``False`` (default), out-of-bounds
        queries yield the local interpolator fill value (``NaN``).
    """

    axes: tuple[NDArrayFloat, ...]
    values: NDArrayFloat
    patch_id: int = 0
    coord_indices: tuple[int, ...] | None = None
    clamp: bool = False
    _interpolator: RegularGridInterpolator = field(
        init=False, repr=False, compare=False
    )
    _lower: NDArrayFloat = field(init=False, repr=False, compare=False)
    _upper: NDArrayFloat = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        interp = RegularGridInterpolator(
            self.axes,
            self.values,
            bounds_error=False,
            fill_value=np.nan,
        )
        if not isinstance(self.patch_id, (int, np.integer)) or self.patch_id < 0:
            raise ValueError("patch_id must be a non-negative integer")

        coord_indices = (
            tuple(range(len(interp.axes)))
            if self.coord_indices is None
            else tuple(int(i) for i in self.coord_indices)
        )
        if len(coord_indices) != len(interp.axes):
            raise ValueError("coord_indices must have one entry per local axis")
        if len(set(coord_indices)) != len(coord_indices):
            raise ValueError("coord_indices must be unique")
        if any(i < 0 for i in coord_indices):
            raise ValueError("coord_indices must be non-negative")

        lower = np.array([axis[0] for axis in interp.axes], dtype=float)
        upper = np.array([axis[-1] for axis in interp.axes], dtype=float)

        object.__setattr__(self, "axes", interp.axes)
        object.__setattr__(self, "values", interp.values)
        object.__setattr__(self, "patch_id", int(self.patch_id))
        object.__setattr__(self, "coord_indices", coord_indices)
        object.__setattr__(self, "_interpolator", interp)
        object.__setattr__(self, "_lower", lower)
        object.__setattr__(self, "_upper", upper)

    @property
    def ndim(self) -> int:
        """Number of local grid dimensions."""
        return len(self.axes)

    @property
    def value_shape(self) -> tuple[int, ...]:
        """Trailing shape of the patch values."""
        return self._interpolator.value_shape

    @property
    def max_coord_index(self) -> int:
        """Largest global coordinate column needed by this patch."""
        return max(self.coord_indices)

    @property
    def bounds(self) -> tuple[tuple[float, float], ...]:
        """Local axis bounds as ``((low_0, high_0), ...)``."""
        return tuple((float(lo), float(hi)) for lo, hi in zip(self._lower, self._upper))

    def interpolate(self, points: npt.ArrayLike) -> NDArrayFloat:
        """Interpolate the patch at global-coordinate points.

        Parameters
        ----------
        points : npt.ArrayLike
            Array with shape ``(n_points, n_global_dims)`` in global
            coordinates.  Only the columns listed in ``coord_indices`` are
            used.

        Returns
        -------
        npt.NDArray[np.floating]
            Interpolated values with shape ``(n_points,) + value_shape``.
        """
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2:
            raise ValueError("points must be a 2-D array")
        local = pts[:, self.coord_indices]
        if self.clamp:
            local = np.clip(local, self._lower, self._upper)
        return self._interpolator(local)

    def contains(self, points: npt.ArrayLike) -> npt.NDArray[np.bool_]:
        """Return a boolean mask of points inside the local axes bounds."""
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2:
            raise ValueError("points must be a 2-D array")
        local = pts[:, self.coord_indices]
        inside = np.ones(local.shape[0], dtype=bool)
        for dim, axis in enumerate(self.axes):
            x = local[:, dim]
            inside &= np.isfinite(x) & (x >= axis[0]) & (x <= axis[-1])
        return inside


@dataclass(frozen=True)
class PatchGridInterpolator:
    """Interpolator over a collection of local rectilinear sub-grids.

    Parameters
    ----------
    patches : Sequence[Patch]
        Patches composing the interpolator.  Their ``value_shape`` must
        match, and their ``patch_id`` values must be unique.
    policy : WeightPolicy | None, optional
        Policy deciding patch membership and weights.  If omitted, the first
        patch (in sequence order) whose local bounds contain a query point is
        used; points outside all patches receive ``fill_value``.
    input_ndim : int | None, optional
        Number of columns in global query points.  Defaults to the largest
        needed column index across all patches (plus one).  Specify this
        explicitly when a policy consumes extra columns not used by any
        patch.
    bounds_error : bool, optional
        If ``True``, raise ``ValueError`` when any query point has no patch
        with positive total weight.
    fill_value : float, optional
        Output value for query points with no contributing patch.

    Notes
    -----
    ``patches`` values live only in the individual local grids; no dense
    global grid or ``NaN`` padding is allocated.
    """

    patches: tuple[Patch, ...]
    policy: WeightPolicy | None = None
    input_ndim: int | None = None
    bounds_error: bool = False
    fill_value: float = np.nan
    _ndim: int = field(init=False, repr=False, compare=False)
    _value_shape: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _sorted_ids: NDArrayInt = field(init=False, repr=False, compare=False)
    _sorted_pos: NDArrayInt = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        patches = tuple(self.patches)
        if not patches:
            raise ValueError("at least one patch is required")

        ids = np.array([p.patch_id for p in patches], dtype=np.int64)
        if np.unique(ids).size != ids.size:
            raise ValueError("patch_id values must be unique")
        order = np.argsort(ids)
        sorted_ids = ids[order]
        sorted_pos = order.astype(np.int64)

        value_shape = patches[0].value_shape
        if any(p.value_shape != value_shape for p in patches[1:]):
            raise ValueError("all patches must share the same value_shape")

        required_ndim = max(p.max_coord_index for p in patches) + 1
        ndim = required_ndim if self.input_ndim is None else int(self.input_ndim)
        if ndim < required_ndim:
            raise ValueError(
                f"input_ndim={ndim} is too small; patches need at least "
                f"{required_ndim} coordinate columns"
            )

        object.__setattr__(self, "patches", patches)
        object.__setattr__(self, "_ndim", ndim)
        object.__setattr__(self, "_value_shape", value_shape)
        object.__setattr__(self, "_sorted_ids", sorted_ids)
        object.__setattr__(self, "_sorted_pos", sorted_pos)

    @property
    def ndim(self) -> int:
        """Number of global query point dimensions."""
        return self._ndim

    @property
    def value_shape(self) -> tuple[int, ...]:
        """Trailing shape of the interpolated values."""
        return self._value_shape

    def __call__(self, points: npt.ArrayLike) -> NDArrayFloat:
        return self.evaluate(points)

    def evaluate(self, points: npt.ArrayLike) -> NDArrayFloat:
        """Evaluate the mosaic interpolator.

        Parameters
        ----------
        points : npt.ArrayLike
            Query points with shape ``(..., ndim)``.

        Returns
        -------
        npt.NDArray[np.floating]
            Interpolated values with shape
            ``points.shape[:-1] + value_shape``.
        """
        points_2d, leading_shape = normalize_points(points, self._ndim)
        if self.policy is None:
            patch_ids, weights = self._select_by_bounds(points_2d)
        else:
            patch_ids, weights = self.policy.select(points_2d)
        out = self._apply_weights(points_2d, patch_ids, weights)
        return reshape_output(out, leading_shape, self._value_shape)

    def evaluate_weighted(
        self,
        points: npt.ArrayLike,
        patch_ids: npt.ArrayLike,
        weights: npt.ArrayLike,
    ) -> NDArrayFloat:
        """Evaluate with explicit patch IDs and weights.

        Parameters
        ----------
        points : npt.ArrayLike
            Query points with shape ``(..., ndim)``.
        patch_ids : npt.ArrayLike
            Patch IDs with shape ``(n_points, k)`` or ``(n_points,)``.
        weights : npt.ArrayLike
            Non-negative weights with the same shape as ``patch_ids``.

        Returns
        -------
        npt.NDArray[np.floating]
            Interpolated values with shape
            ``points.shape[:-1] + value_shape``.
        """
        points_2d, leading_shape = normalize_points(points, self._ndim)
        out_2d = self._apply_weights(points_2d, patch_ids, weights)
        return reshape_output(out_2d, leading_shape, self._value_shape)

    def _select_by_bounds(
        self, points_2d: NDArrayFloat
    ) -> tuple[NDArrayInt, NDArrayFloat]:
        """Select the first patch containing each point (no policy)."""
        n_points = points_2d.shape[0]
        patch_ids = np.full((n_points, 1), -1, dtype=np.int64)
        weights = np.zeros((n_points, 1), dtype=float)
        unassigned = np.ones(n_points, dtype=bool)
        for patch in self.patches:
            if not np.any(unassigned):
                break
            inside = unassigned & patch.contains(points_2d)
            if np.any(inside):
                patch_ids[inside, 0] = patch.patch_id
                weights[inside, 0] = 1.0
                unassigned &= ~inside
        return patch_ids, weights

    def _validate_weights(
        self,
        patch_ids: npt.ArrayLike,
        weights: npt.ArrayLike,
        n_points: int,
    ) -> tuple[NDArrayInt, NDArrayFloat]:
        """Validate/normalize policy output and map IDs to positions."""
        ids = np.asarray(patch_ids, dtype=np.int64)
        w = np.asarray(weights, dtype=float)
        if ids.ndim == 1:
            ids = ids[:, None]
        if w.ndim == 1:
            w = w[:, None]
        if ids.ndim != 2 or w.ndim != 2:
            raise ValueError("patch_ids and weights must be 1-D or 2-D")
        if ids.shape[0] != n_points or w.shape != ids.shape:
            raise ValueError("patch_ids and weights must have shape (n_points, k)")
        if not np.all(np.isfinite(w)):
            raise ValueError("weights must be finite")
        if np.any(w < 0.0):
            raise ValueError("weights must be non-negative")

        nonzero = w > 0.0
        if np.any(nonzero & (ids < 0)):
            raise ValueError("non-negative patch_id required for positive weight")

        positions = np.full(ids.shape, -1, dtype=np.int64)
        flat_ids = ids[nonzero]
        if flat_ids.size:
            order = np.searchsorted(self._sorted_ids, flat_ids)
            if np.any(order >= self._sorted_ids.size) or np.any(
                self._sorted_ids[order] != flat_ids
            ):
                raise ValueError("unknown patch_id returned by policy")
            positions[nonzero] = self._sorted_pos[order]

        row_sum = w.sum(axis=1)
        positive = row_sum > 0.0
        if self.bounds_error and not np.all(positive):
            bad = np.flatnonzero(~positive)[:5]
            raise ValueError(
                f"query points have no contributing patch at rows {bad.tolist()}"
            )
        if np.any(positive):
            w = np.where(
                positive[:, None],
                w / np.where(positive, row_sum, 1.0)[:, None],
                0.0,
            )
        return positions, w

    def _apply_weights(
        self,
        points_2d: NDArrayFloat,
        patch_ids: npt.ArrayLike,
        weights: npt.ArrayLike,
    ) -> NDArrayFloat:
        """Interpolate selected patches and accumulate weighted results."""
        n_points = points_2d.shape[0]
        positions, w = self._validate_weights(patch_ids, weights, n_points)

        out = np.zeros((n_points,) + self._value_shape, dtype=float)
        weight_sum = np.zeros(n_points, dtype=float)

        flat_pos = positions.ravel()
        flat_w = w.ravel()
        if flat_pos.size:
            rows = np.repeat(np.arange(n_points, dtype=np.int64), positions.shape[1])
            active = flat_pos >= 0
            active_pos = flat_pos[active]
            active_w = flat_w[active]
            active_rows = rows[active]
            for pos in np.unique(active_pos):
                mask = active_pos == pos
                rows_p = active_rows[mask]
                w_p = active_w[mask]
                vals = self.patches[int(pos)].interpolate(points_2d[rows_p])
                contrib = vals
                if self._value_shape:
                    contrib = vals * w_p.reshape(
                        (w_p.size,) + (1,) * len(self._value_shape)
                    )
                else:
                    contrib = vals * w_p
                np.add.at(out, rows_p, contrib)
                np.add.at(weight_sum, rows_p, w_p)

        valid = weight_sum > 0.0
        if np.any(valid):
            if self._value_shape:
                scale = (1.0 / np.where(valid, weight_sum, 1.0)).reshape(
                    (n_points,) + (1,) * len(self._value_shape)
                )
                out *= scale
            else:
                out *= 1.0 / np.where(valid, weight_sum, 1.0)
        if not np.all(valid):
            out[~valid] = self.fill_value
        return out
