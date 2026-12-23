import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator as SciPyRegularGridInterpolator

from berliner.interpolation import NearestGridInterpolator


def test_nearest_matches_scipy():
    x = np.array([0.0, 0.7, 2.0, 3.1])
    y = np.array([-1.0, 0.2, 1.3, 2.5])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.sin(xx) + 0.5 * yy
    points = np.array(
        [
            [0.1, -0.8],
            [0.9, 0.5],
            [1.7, 1.7],
            [2.8, -0.1],
        ]
    )

    ref = SciPyRegularGridInterpolator((x, y), values, method="nearest")(points)
    got = NearestGridInterpolator((x, y), values)(points)
    assert np.allclose(got, ref)


def test_nearest_vector_output_and_fill_value():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 2.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = np.stack((xx + yy, xx - yy), axis=-1)
    interp = NearestGridInterpolator((x, y), values, fill_value=-99.0)

    got = interp(np.array([[0.2, 0.4], [5.0, 0.5]]))
    assert np.allclose(got[0], [0.0, 0.0])
    assert np.allclose(got[1], [-99.0, -99.0])


def test_nearest_bounds_error():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.zeros((2, 2))
    interp = NearestGridInterpolator((x, y), values, bounds_error=True)
    with pytest.raises(ValueError, match="out of bounds"):
        interp(np.array([2.0, 0.5]))


def test_nearest_nan_policies():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.array([[1.0, np.nan], [3.0, 4.0]])
    # 靠近 (0, 1) 的 NaN 节点，但不明显靠近其他节点
    point = np.array([0.1, 0.9])

    propagate = NearestGridInterpolator((x, y), values, nan_policy="propagate")
    assert np.isnan(propagate(point))

    ignore = NearestGridInterpolator((x, y), values, nan_policy="ignore")
    assert np.allclose(ignore(point), 1.0)

    with pytest.raises(ValueError, match="NaN"):
        NearestGridInterpolator((x, y), values, nan_policy="raise")
