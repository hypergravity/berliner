"""Compatibility wrapper around :mod:`berliner.interpolation`.

The archived v1 code used a thin wrapper around
``scipy.interpolate.RegularGridInterpolator``.  Keep the small RGI API while
delegating all interpolation to the current ``berliner.interpolation``
implementations.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from berliner.interpolation import (
    AkimaGridInterpolator,
    CubicHermiteGridInterpolator,
    CubicSplineGridInterpolator,
    NearestGridInterpolator,
    PchipGridInterpolator,
    RegularGridInterpolator,
)

__all__ = ["RGI"]


def flat_to_mesh(x_flat: npt.NDArray) -> list[npt.NDArray]:
    # determine ndim
    ndim = x_flat.shape[1]
    # determine grid for each dimension
    grid = [np.unique(x_flat[:, idim]) for idim in range(ndim)]
    # construct mesh (a list of cubes)
    mesh = np.meshgrid(*grid, indexing="ij")
    return mesh


def mesh_to_flat(*xmi: npt.NDArray) -> npt.NDArray:
    # get shape
    shape = xmi[0].shape
    # determine nelement and ndim
    nelement = np.prod(shape)
    ndim = len(xmi)  # ==len(shape)
    # construct flat
    flat = np.zeros((nelement, ndim), dtype=float)
    # fill each dim
    for idim in range(ndim):
        flat[:, idim] = xmi[idim].flatten()
    return flat


def test_mesh_to_flat_to_mesh():
    x = np.linspace(0, 1, 3)
    y = np.linspace(0, 1, 4)
    z = np.linspace(0, 1, 5)
    xmi = np.meshgrid(x, y, z, indexing="ij")

    xmi_rec = flat_to_mesh(mesh_to_flat(*xmi))
    for i in range(3):
        assert np.all(xmi_rec[i] == xmi[i])
        print("Equal: ===\n", xmi_rec[i], xmi[i])


_METHODS = {
    "linear": RegularGridInterpolator,
    "nearest": NearestGridInterpolator,
    "cubic": CubicSplineGridInterpolator,
    "pchip": PchipGridInterpolator,
    "cubic_hermite": CubicHermiteGridInterpolator,
    "hermite": CubicHermiteGridInterpolator,
    "akima": AkimaGridInterpolator,
}


class RGI:
    def __init__(
        self,
        xmi,
        values,
        method="cubic",
        bounds_error=False,
        fill_value=np.nan,
    ):
        try:
            interpolator_cls = _METHODS[method]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported interpolation method {method!r}; "
                f"choose one of {sorted(_METHODS)}"
            ) from exc
        self.method = method
        self.rgi = interpolator_cls(
            xmi,
            values,
            bounds_error=bounds_error,
            fill_value=fill_value,
        )

    def __call__(self, *args, **kwargs):
        if kwargs:
            # Accept the legacy ``method`` keyword only when it matches the
            # constructed interpolator; otherwise fail loudly.
            method = kwargs.pop("method", None)
            if method is not None and method != self.method:
                raise ValueError(
                    "Changing interpolation method on call is not supported by "
                    "the berliner compatibility RGI"
                )
            if kwargs:
                raise TypeError(f"Unexpected keyword arguments: {sorted(kwargs)}")

        if len(args) == 1:
            points = args[0]
            if isinstance(points, tuple):
                points = np.stack(np.broadcast_arrays(*points), axis=-1)
        else:
            points = np.stack(np.broadcast_arrays(*args), axis=-1)
        return self.rgi(points)

    def interp_mesh(self, *xmi):
        return self.rgi(mesh_to_flat(*xmi)).reshape(xmi[0].shape)

    def interp_flat(self, flat):
        return self.rgi(flat)

    @staticmethod
    def flat_to_mesh(x_flat: npt.NDArray) -> list[npt.NDArray]:
        return flat_to_mesh(x_flat)

    @staticmethod
    def mesh_to_flat(*xmi: npt.NDArray) -> npt.NDArray:
        return mesh_to_flat(*xmi)
