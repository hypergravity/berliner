import numpy as np

from berliner.interpolation import RectifiedGridInterpolator


def test_rectified_grid_scalar_batch_matches_plane():
    x = np.array([0.0, 0.5, 2.0, 5.0])
    y = np.array([-3.0, -1.0, 4.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = 2.0 * xx - 0.5 * yy

    interp = RectifiedGridInterpolator((x, y), values)
    got = interp(np.array([[0.25, 0.0], [3.5, 1.5]]))

    expected = np.array([0.5, 6.25])
    assert np.allclose(got, expected)


def test_rectified_grid_vector_output():
    x = np.array([0.0, 1.0, 3.0])
    y = np.array([0.0, 2.0, 3.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.stack((xx + yy, xx - yy), axis=-1)

    interp = RectifiedGridInterpolator((x, y), values)
    got = interp(np.array([2.0, 1.0]))

    expected = np.array([3.0, 1.0])
    assert np.allclose(got, expected)


def test_rectified_grid_fill_value_for_out_of_bounds():
    x = np.array([0.0, 0.5, 2.0])
    y = np.array([0.0, 1.0])
    values = np.array([[0.0, 1.0], [0.5, 1.5], [2.0, 3.0]])

    interp = RectifiedGridInterpolator((x, y), values, fill_value=-99.0)
    got = interp(np.array([[0.25, 0.25], [3.0, 0.5]]))

    assert np.allclose(got[0], 0.5)
    assert np.allclose(got[1], -99.0)
