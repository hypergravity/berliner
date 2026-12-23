import numpy as np
import pytest

from berliner.interpolation import (
    NumbaRegularGridInterpolator,
    NumbaRegularGridInterpolatorFloat32,
)


def test_float32_matches_float64_within_tolerance():
    x = np.array([0.0, 0.7, 2.0, 3.1])
    y = np.array([-1.0, 0.2, 1.3, 2.5])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.sin(xx) + 0.5 * yy**2
    points = np.array([[0.3, -0.5], [1.7, 0.8], [2.8, 2.1]])

    ref = NumbaRegularGridInterpolator((x, y), values)(points)
    got = NumbaRegularGridInterpolatorFloat32((x, y), values)(points)

    assert got.dtype == np.float32
    assert np.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_float32_leading_shape_and_vector_output():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 2.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.stack((xx + yy, xx - yy), axis=-1)
    points = np.array([[[0.2, 0.5], [1.5, 1.0]], [[1.8, 1.5], [0.7, 0.2]]])

    interp = NumbaRegularGridInterpolatorFloat32((x, y), values)
    got = interp(points)
    assert got.shape == (2, 2, 2)
    assert got.dtype == np.float32

    ref = NumbaRegularGridInterpolator((x, y), values)(points)
    assert np.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_float32_nan_policy():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.array([[1.0, 2.0], [3.0, np.nan]])
    point = np.array([0.5, 0.5])

    assert np.isnan(
        NumbaRegularGridInterpolatorFloat32(
            (x, y), values, nan_policy="propagate"
        )(point)
    )
    assert np.allclose(
        NumbaRegularGridInterpolatorFloat32(
            (x, y), values, nan_policy="ignore"
        )(point),
        2.0,
    )
    with pytest.raises(ValueError, match="NaN"):
        NumbaRegularGridInterpolatorFloat32((x, y), values, nan_policy="raise")


def test_float32_init_from_flatten_array():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([-1.0, 0.5])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = xx + 2.0 * yy
    flat_points = np.column_stack((xx.ravel(), yy.ravel()))
    flat_values = values.ravel()

    interp = NumbaRegularGridInterpolatorFloat32.init_from_flatten_array(
        flat_points, flat_values
    )
    got = interp(np.array([[0.5, 0.0], [1.5, -0.25]]))
    assert got.dtype == np.float32
    assert np.allclose(got, [0.5, 1.0], atol=1e-5, rtol=1e-5)
