import numpy as np
import pytest

from berliner.interpolation import (
    CubicHermiteGridInterpolator,
    NumbaRegularGridInterpolator,
)


def test_cubic_hermite_exact_for_quadratic_in_interior():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([0.0, 1.0, 2.0, 3.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = xx**2 + 2.0 * yy**2
    points = np.array([[1.5, 1.5], [2.5, 1.5]])

    expected = points[:, 0] ** 2 + 2.0 * points[:, 1] ** 2
    got = CubicHermiteGridInterpolator((x, y), values)(points)
    assert np.allclose(got, expected, atol=1e-13, rtol=1e-13)


def test_cubic_hermite_linear_vector_field_exact():
    x = np.array([0.0, 1.0, 2.5, 4.0])
    y = np.array([-1.0, 0.0, 2.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.stack((2.0 * xx - yy, xx + 3.0 * yy), axis=-1)
    points = np.array([[0.4, -0.3], [2.0, 1.1], [4.0, 2.0]])

    expected = np.stack(
        (2.0 * points[:, 0] - points[:, 1], points[:, 0] + 3.0 * points[:, 1]),
        axis=-1,
    )
    got = CubicHermiteGridInterpolator((x, y), values)(points)
    assert np.allclose(got, expected, atol=1e-12, rtol=1e-12)


def test_cubic_hermite_nan_policy_ignore_matches_linear_ignore():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.array([[1.0, 2.0], [3.0, np.nan]])
    point = np.array([0.5, 0.5])

    got = CubicHermiteGridInterpolator((x, y), values, nan_policy="ignore")(point)
    ref = NumbaRegularGridInterpolator((x, y), values, nan_policy="ignore")(point)
    assert np.allclose(got, ref)


def test_cubic_hermite_nan_policy_propagate_and_raise():
    x = np.array([0.0, 1.0])
    values = np.array([1.0, np.nan])
    point = np.array([0.5])

    assert np.isnan(
        CubicHermiteGridInterpolator((x,), values, nan_policy="propagate")(point)
    )
    with pytest.raises(ValueError, match="NaN"):
        CubicHermiteGridInterpolator((x,), values, nan_policy="raise")
