import numpy as np
from astropy.table import Table

from berliner.interpolation import RegularGridInterpolator
from berliner.legacy.grid._track_set import TrackSet
from berliner.legacy.interpolate.rgi import RGI


def test_legacy_rgi_uses_berliner_interpolator():
    x = np.linspace(0.0, 1.0, 5)
    y = np.linspace(0.0, 1.0, 6)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = xx**2 + yy

    interp = RGI((x, y), values, method="linear")
    assert isinstance(interp.rgi, RegularGridInterpolator)

    points = np.array([[0.25, 0.4], [0.5, 0.5], [1.0, 1.0]])
    result = interp(points)
    np.testing.assert_allclose(result, [0.25**2 + 0.4, 0.75, 2.0])

    np.testing.assert_allclose(interp(0.25, 0.4), 0.25**2 + 0.4)
    np.testing.assert_allclose(interp.interp_mesh(xx, yy), values, atol=1e-12)


def test_legacy_track_set_bilinear_interpolation():
    tracks = []
    track_logm = []
    track_feh = []
    for logm in (0.0, 0.3):
        for feh in (-0.5, 0.0):
            eep = np.arange(1.0, 6.0)
            table = Table()
            table["_eep"] = eep
            table["log_Teff"] = 3.5 + 0.1 * logm + 0.02 * feh + 0.01 * eep
            table["log_g"] = 4.0 + 0.1 * logm + 0.02 * feh - 0.01 * eep
            tracks.append(table)
            track_logm.append(logm)
            track_feh.append(feh)

    track_set = TrackSet(
        np.asarray(track_logm), np.asarray(track_feh), tracks
    )
    result = track_set.interp(
        (10**0.15, -0.25, 2.5), interp_colnames=["log_Teff", "log_g"]
    )

    np.testing.assert_allclose(result, [3.535, 3.985], atol=1e-12)
