import numpy as np
import pytest

from berliner.interpolation import (
    AkimaGridInterpolator,
    CubicHermiteGridInterpolator,
    CubicSplineGridInterpolator,
    NearestGridInterpolator,
    NumbaRegularGridInterpolator,
    NumbaRegularGridInterpolatorFloat32,
    PchipGridInterpolator,
    RegularGridInterpolator,
)


def test_leading_query_dimensions_scalar_and_vector():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 2.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values_scalar = xx + yy
    values_vector = np.stack((xx + yy, xx - yy), axis=-1)

    points = np.array(
        [
            [[0.2, 0.5], [1.5, 1.0]],
            [[1.8, 1.5], [0.7, 0.2]],
        ]
    )

    for cls in (
        RegularGridInterpolator,
        NumbaRegularGridInterpolator,
        PchipGridInterpolator,
        CubicSplineGridInterpolator,
    ):
        scalar_interp = cls((x, y), values_scalar)
        got = scalar_interp(points)
        flat = scalar_interp(points.reshape(-1, 2)).reshape(2, 2)
        assert got.shape == (2, 2)
        assert np.allclose(got, flat)

        vector_interp = cls((x, y), values_vector)
        got_vec = vector_interp(points)
        flat_vec = vector_interp(points.reshape(-1, 2)).reshape(2, 2, 2)
        assert got_vec.shape == (2, 2, 2)
        assert np.allclose(got_vec, flat_vec)


def test_one_dimensional_query_shape_is_explicit():
    x = np.array([0.0, 1.0, 2.0])
    values = np.array([0.0, 1.0, 2.0])
    interp = NumbaRegularGridInterpolator((x,), values)

    assert np.allclose(interp(np.array([0.5])), 0.5)
    assert np.allclose(interp(np.array([[0.5], [1.5]])), [0.5, 1.5])
    with pytest.raises(ValueError, match=r"shape \(\.\.\., 1\)"):
        interp(np.array([0.5, 1.5]))


def test_reject_two_dimensional_axes_ndarray():
    axes = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    values = np.zeros((3, 3))
    with pytest.raises(ValueError, match="sequence of 1D arrays"):
        RegularGridInterpolator(axes, values)


def test_init_from_flatten_array_scalar():
    x = np.array([0.0, 0.7, 2.0])
    y = np.array([-1.0, 0.2, 1.3, 2.5])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.sin(xx) + 0.5 * yy

    flat_points = np.column_stack((xx.ravel(), yy.ravel()))
    flat_values = values.ravel()
    rng = np.random.default_rng(0)
    perm = rng.permutation(flat_points.shape[0])

    direct = PchipGridInterpolator((x, y), values)
    rebuilt = PchipGridInterpolator.init_from_flatten_array(
        flat_points[perm], flat_values[perm]
    )

    query = np.array([[0.3, 0.1], [1.4, 1.2], [1.9, -0.4]])
    assert np.allclose(rebuilt(query), direct(query), atol=1e-12, rtol=1e-12)


def test_init_from_flatten_array_combined_with_vector_values():
    x = np.array([0.0, 0.7, 2.0])
    y = np.array([-1.0, 0.2, 1.3, 2.5])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.stack((xx + yy, xx - 2.0 * yy), axis=-1)

    flat_points = np.column_stack((xx.ravel(), yy.ravel()))
    flat_values = values.reshape(-1, 2)
    combined = np.column_stack((flat_points, flat_values))

    direct = NumbaRegularGridInterpolator((x, y), values)
    rebuilt = NumbaRegularGridInterpolator.init_from_flatten_array(
        combined, n_dim=2
    )

    query = np.array([[0.3, 0.1], [1.4, 1.2], [1.9, -0.4]])
    assert np.allclose(rebuilt(query), direct(query), atol=1e-12, rtol=1e-12)


def test_init_from_flatten_array_rejects_incomplete_grid():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    flat_points = np.column_stack((xx.ravel(), yy.ravel()))
    flat_values = (xx + yy).ravel()

    with pytest.raises(ValueError, match="complete rectilinear grid"):
        PchipGridInterpolator.init_from_flatten_array(
            flat_points[:-1], flat_values[:-1]
        )


def test_init_from_flatten_array_requires_values_or_n_dim():
    flat = np.array([[0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="values must be provided"):
        NumbaRegularGridInterpolator.init_from_flatten_array(flat)


def test_ten_observable_channels_all_interpolated():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([-1.0, -0.5, 0.0, 0.7, 1.5])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.stack(
        [np.sin((k + 1) * 0.3 * xx) + (0.1 * k) * yy for k in range(10)],
        axis=-1,
    )
    points = np.array([[0.4, -0.2], [1.7, 0.3], [3.2, 1.1]])

    for cls in (
        RegularGridInterpolator,
        NumbaRegularGridInterpolator,
        NumbaRegularGridInterpolatorFloat32,
        NearestGridInterpolator,
        PchipGridInterpolator,
        CubicHermiteGridInterpolator,
        CubicSplineGridInterpolator,
        AkimaGridInterpolator,
    ):
        interp = cls((x, y), values)
        got = interp(points)
        assert got.shape == (points.shape[0], 10)
        for k in range(10):
            scalar = cls((x, y), values[..., k])(points)
            assert np.allclose(got[:, k], scalar, atol=1e-5, rtol=1e-5)
