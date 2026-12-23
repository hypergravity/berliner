import numpy as np
import pytest
from scipy.ndimage import map_coordinates, spline_filter

from berliner.interpolation import CubicSplineGridInterpolator


def test_cubic_spline_matches_prefiltered_map_coordinates():
    x = np.linspace(0.0, 2.0, 7)
    y = np.linspace(-1.0, 1.0, 5)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.sin(xx) + yy**2
    rng = np.random.default_rng(0)
    points = rng.uniform([x[0], y[0]], [x[-1], y[-1]], size=(10, 2))

    coords = np.vstack(
        ((points[:, 0] - x[0]) / (x[1] - x[0]), (points[:, 1] - y[0]) / (y[1] - y[0]))
    )
    coeffs = spline_filter(values, order=3, mode="mirror")
    ref = map_coordinates(coeffs, coords, order=3, mode="mirror", prefilter=False)
    got = CubicSplineGridInterpolator((x, y), values)(points)
    assert np.allclose(got, ref, atol=1e-13, rtol=1e-13)


def test_cubic_spline_exact_at_nonuniform_grid_nodes():
    x = np.array([0.0, 0.5, 2.0, 3.5])
    y = np.array([-1.0, 0.0, 2.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = xx**2 + yy
    points = np.array([[0.5, 0.0], [2.0, 2.0], [0.0, -1.0], [3.5, 0.0]])
    expected = np.array([0.25, 6.0, -1.0, 12.25])
    got = CubicSplineGridInterpolator((x, y), values)(points)
    assert np.allclose(got, expected, atol=1e-12, rtol=1e-12)


def test_cubic_spline_vector_output():
    x = np.linspace(0.0, 1.0, 5)
    y = np.linspace(0.0, 1.0, 4)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.stack((xx + yy, xx - yy), axis=-1)
    point = np.array([0.3, 0.6])

    got = CubicSplineGridInterpolator((x, y), values)(point)
    expected = np.array(
        [
            CubicSplineGridInterpolator((x, y), values[..., 0])(point),
            CubicSplineGridInterpolator((x, y), values[..., 1])(point),
        ]
    )
    assert np.allclose(got, expected, atol=1e-13, rtol=1e-13)


def test_cubic_spline_nan_policy():
    x = np.array([0.0, 1.0, 2.0])
    values = np.array([1.0, np.nan, 3.0])
    with pytest.raises(ValueError, match="NaN"):
        CubicSplineGridInterpolator((x,), values, nan_policy="raise")
    with pytest.raises(ValueError, match="cannot locally ignore"):
        CubicSplineGridInterpolator((x,), values, nan_policy="ignore")


def test_cubic_spline_fill_value():
    x = np.array([0.0, 1.0, 2.0])
    values = np.array([1.0, 2.0, 3.0])
    coeffs = spline_filter(values, order=3, mode="mirror")
    expected_interior = map_coordinates(
        coeffs, np.array([[0.5]]), order=3, mode="mirror", prefilter=False
    )[0]
    interp = CubicSplineGridInterpolator((x,), values, fill_value=-99.0)
    got = interp(np.array([[0.5], [5.0]]))
    assert np.allclose(got, [expected_interior, -99.0])
