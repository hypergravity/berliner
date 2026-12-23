"""Small grid-index helpers used by the archived v1 code.

The original v1 modules imported these from the external ``regli`` package.
Only the two tiny pieces needed by the legacy track/isochrone grids live here
now; interpolation itself is delegated to ``berliner.interpolation``.
"""

from __future__ import annotations

import numpy as np


def bisect_interval(edges, x):
    """Return the enclosing interval ``(lo, hi)`` for ``x``."""
    edges = np.asarray(edges)
    if edges.size < 2:
        return -9, -9
    if edges[0] == x:
        return 0, 1
    if edges[0] < x <= edges[-1]:
        hi = int(np.searchsorted(edges, x, side="left"))
        return hi - 1, hi
    return -9, -9


def grid_index_2d(grid_x, grid_y):
    """Return flattened grid points and their index-tuple lookup map."""
    grid_x = np.asarray(grid_x)
    grid_y = np.asarray(grid_y)
    ix, iy = np.meshgrid(
        np.arange(grid_x.size), np.arange(grid_y.size), indexing="ij"
    )
    flat_indices = np.column_stack([ix.ravel(), iy.ravel()])
    flats = np.column_stack([grid_x[flat_indices[:, 0]], grid_y[flat_indices[:, 1]]])
    ind_dict = {tuple(row): i for i, row in enumerate(flat_indices)}
    return flats, ind_dict
