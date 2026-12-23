import numpy as np

from berliner.interpolation import RegularGridInterpolator


def test_regular_grid_scalar_batch():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 10.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = xx + 2.0 * yy

    interp = RegularGridInterpolator((x, y), values)
    points = np.array([[0.5, 5.0], [1.5, 2.5]])
    got = interp(points)

    expected = np.array([10.5, 6.5])
    assert np.allclose(got, expected)


def test_regular_grid_vector_valued_output():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 2.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.stack((xx + yy, xx - yy), axis=-1)

    interp = RegularGridInterpolator((x, y), values)
    got = interp(np.array([0.5, 1.0]))

    expected = np.array([1.5, -0.5])
    assert np.allclose(got, expected)


def test_regular_grid_fill_value_for_out_of_bounds():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.array([[0.0, 1.0], [1.0, 2.0]])

    interp = RegularGridInterpolator((x, y), values, fill_value=-99.0)
    got = interp(np.array([[0.5, 0.5], [2.0, 0.5]]))

    assert np.allclose(got[0], 1.0)
    assert np.allclose(got[1], -99.0)
