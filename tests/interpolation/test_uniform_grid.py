import numpy as np

from berliner.interpolation import UniformGridInterpolator


def test_uniform_grid_scalar_matches_known_plane():
    x = np.linspace(0.0, 2.0, 3)
    y = np.linspace(-1.0, 1.0, 5)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = 3.0 * xx - 2.0 * yy

    interp = UniformGridInterpolator((x, y), values)
    got = interp(np.array([[0.5, 0.25], [1.5, -0.5]]))

    expected = np.array([1.0, 5.5])
    assert np.allclose(got, expected)


def test_uniform_grid_vector_output():
    x = np.linspace(0.0, 1.0, 2)
    y = np.linspace(0.0, 2.0, 3)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.stack((xx + yy, xx - yy), axis=-1)

    interp = UniformGridInterpolator((x, y), values)
    got = interp(np.array([0.5, 1.0]))

    expected = np.array([1.5, -0.5])
    assert np.allclose(got, expected)


def test_uniform_grid_rejects_nonuniform_axes():
    x = np.array([0.0, 0.5, 2.0])
    y = np.array([0.0, 1.0])
    values = np.zeros((3, 2))

    try:
        UniformGridInterpolator((x, y), values)
    except ValueError as exc:
        assert "evenly spaced axes" in str(exc)
    else:
        raise AssertionError("nonuniform axes should raise ValueError")
