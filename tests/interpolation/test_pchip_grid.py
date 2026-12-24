import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator
from scipy.interpolate import RegularGridInterpolator as SciPyRGI

from berliner.interpolation import (
    NumbaRegularGridInterpolator,
    PchipGridInterpolator,
)


def test_pchip_matches_scipy_2d():
    x = np.array([0.0, 0.7, 2.0, 3.1, 5.0])
    y = np.array([-1.0, 0.2, 1.3, 2.5])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.sin(xx) + 0.5 * yy**2 + 0.3 * xx * yy
    rng = np.random.default_rng(7)
    points = rng.uniform([x[0], y[0]], [x[-1], y[-1]], size=(30, 2))

    ref = SciPyRGI((x, y), values, method="pchip")(points)
    got = PchipGridInterpolator((x, y), values)(points)
    assert np.allclose(got, ref, atol=1e-12, rtol=1e-12)


def test_pchip_matches_scipy_1d():
    x = np.array([0.0, 0.7, 2.0, 3.1, 5.0])
    y = np.sin(x)
    points = np.array([0.1, 0.7, 1.3, 2.8, 4.9])
    ref = PchipInterpolator(x, y)(points)
    got = PchipGridInterpolator((x,), y)(points.reshape(-1, 1))
    assert np.allclose(got, ref, atol=1e-13, rtol=1e-13)


def test_pchip_vector_output():
    x = np.array([0.0, 1.0, 2.5, 4.0])
    y = np.array([-1.0, 0.0, 1.0, 2.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.stack((xx + yy, xx - 2.0 * yy), axis=-1)
    points = np.array([[0.4, -0.3], [2.0, 1.1]])

    ref = SciPyRGI((x, y), values, method="pchip")(points)
    got = PchipGridInterpolator((x, y), values)(points)
    assert np.allclose(got, ref, atol=1e-12, rtol=1e-12)


def test_pchip_nan_policy_ignore_falls_back_to_linear_ignore():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.array([[1.0, 2.0], [3.0, np.nan]])
    point = np.array([0.5, 0.5])

    got = PchipGridInterpolator((x, y), values, nan_policy="ignore")(point)
    ref = NumbaRegularGridInterpolator((x, y), values, nan_policy="ignore")(point)
    assert np.allclose(got, ref)


def test_pchip_nan_policy_propagate_and_raise():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.array([[1.0, 2.0], [3.0, np.nan]])
    point = np.array([0.5, 0.5])

    assert np.isnan(
        PchipGridInterpolator((x, y), values, nan_policy="propagate")(point)
    )
    with pytest.raises(ValueError, match="NaN"):
        PchipGridInterpolator((x, y), values, nan_policy="raise")


def test_pchip_out_of_bounds_fill():
    x = np.array([0.0, 1.0])
    values = np.array([0.0, 1.0])
    interp = PchipGridInterpolator((x,), values, fill_value=-99.0)
    got = interp(np.array([[0.5], [2.0]]))
    assert np.allclose(got, [0.5, -99.0])
