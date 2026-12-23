import numpy as np

from berliner.interpolation import NumbaRegularGridInterpolator, RegularGridInterpolator


def test_numba_grid_matches_dense_scalar_batch():
    x = np.array([0.0, 0.5, 2.0])
    y = np.array([-1.0, 0.0, 3.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = 2.0 * xx - yy
    points = np.array([[0.25, -0.5], [1.25, 1.5]])

    ref = RegularGridInterpolator((x, y), values)(points)
    got = NumbaRegularGridInterpolator((x, y), values)(points)

    assert np.allclose(got, ref)


def test_numba_grid_matches_dense_vector_output():
    x = np.array([0.0, 1.0, 3.0])
    y = np.array([0.0, 2.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.stack((xx + yy, xx - yy, 2.0 * xx + 0.5 * yy), axis=-1)
    point = np.array([2.0, 0.5])

    ref = RegularGridInterpolator((x, y), values)(point)
    got = NumbaRegularGridInterpolator((x, y), values)(point)

    assert np.allclose(got, ref)


def test_numba_grid_fill_value_for_out_of_bounds():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.array([[0.0, 1.0], [1.0, 2.0]])
    interp = NumbaRegularGridInterpolator((x, y), values, fill_value=-99.0)

    got = interp(np.array([[0.5, 0.5], [2.0, 0.5]]))

    assert np.allclose(got[0], 1.0)
    assert np.allclose(got[1], -99.0)
