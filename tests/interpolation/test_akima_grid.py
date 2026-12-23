import numpy as np
import pytest
from scipy.interpolate import Akima1DInterpolator

from berliner.interpolation import (
    AkimaGridInterpolator,
    NumbaRegularGridInterpolator,
)


def test_akima_matches_scipy_1d():
    x = np.array([0.0, 0.7, 2.0, 3.1, 5.0])
    y = np.sin(x)
    points = np.array([0.1, 0.7, 1.3, 2.8, 4.9])
    ref = Akima1DInterpolator(x, y)(points)
    got = AkimaGridInterpolator((x,), y)(points.reshape(-1, 1))
    assert np.allclose(got, ref, atol=1e-12, rtol=1e-12)


def test_akima_matches_sequential_scipy_2d():
    x = np.array([0.0, 0.7, 2.0, 3.1, 5.0])
    y = np.array([-1.0, 0.2, 1.3, 2.5, 4.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.sin(xx) + 0.5 * yy**2 + 0.3 * xx * yy
    points = np.array([[0.4, -0.3], [1.5, 0.9], [3.8, 2.2]])

    expected = []
    for p in points:
        line = Akima1DInterpolator(y, values, axis=1)(p[1])
        expected.append(Akima1DInterpolator(x, line)(p[0]))

    got = AkimaGridInterpolator((x, y), values)(points)
    assert np.allclose(got, np.asarray(expected), atol=1e-11, rtol=1e-11)


def test_akima_vector_output_1d():
    x = np.array([0.0, 0.7, 2.0, 3.1, 5.0])
    values = np.stack((np.sin(x), np.cos(x)), axis=-1)
    points = np.array([[0.2], [1.4], [4.2]])
    ref = Akima1DInterpolator(x, values, axis=0)(points[:, 0])
    got = AkimaGridInterpolator((x,), values)(points)
    assert np.allclose(got, ref, atol=1e-12, rtol=1e-12)


def test_akima_short_axis_falls_back_to_linear():
    x = np.array([0.0, 1.0])
    values = np.array([1.0, 3.0])
    points = np.array([[0.25], [0.75]])
    got = AkimaGridInterpolator((x,), values)(points)
    assert np.allclose(got, [1.5, 2.5])


def test_akima_nan_policy_ignore_matches_linear_ignore():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.array([[1.0, 2.0], [3.0, np.nan]])
    point = np.array([0.5, 0.5])

    got = AkimaGridInterpolator((x, y), values, nan_policy="ignore")(point)
    ref = NumbaRegularGridInterpolator((x, y), values, nan_policy="ignore")(point)
    assert np.allclose(got, ref)


def test_akima_nan_policy_propagate_and_raise():
    x = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    values = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    point = np.array([0.75])

    assert np.isnan(
        AkimaGridInterpolator((x,), values, nan_policy="propagate")(point)
    )
    with pytest.raises(ValueError, match="NaN"):
        AkimaGridInterpolator((x,), values, nan_policy="raise")
