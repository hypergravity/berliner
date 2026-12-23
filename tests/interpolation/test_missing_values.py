import numpy as np
import pytest

from berliner.interpolation import NumbaRegularGridInterpolator


def test_linear_propagate_and_ignore_scalar():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.array([[1.0, 2.0], [3.0, np.nan]])
    point = np.array([0.5, 0.5])

    propagate = NumbaRegularGridInterpolator((x, y), values, nan_policy="propagate")
    assert np.isnan(propagate(point))

    ignore = NumbaRegularGridInterpolator((x, y), values, nan_policy="ignore")
    # 三个有限角点等权： (1 + 2 + 3) / 3 = 2
    assert np.allclose(ignore(point), 2.0)


def test_linear_ignore_per_component():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.array(
        [
            [[1.0, 10.0], [2.0, 20.0]],
            [[3.0, 30.0], [np.nan, 40.0]],
        ]
    )
    point = np.array([0.5, 0.5])

    propagate = NumbaRegularGridInterpolator((x, y), values, nan_policy="propagate")
    propagated = propagate(point)
    assert np.isnan(propagated[0])
    assert np.allclose(propagated[1], 25.0)

    ignore = NumbaRegularGridInterpolator((x, y), values, nan_policy="ignore")
    assert np.allclose(ignore(point), [2.0, 25.0])


def test_linear_propagate_skips_zero_weight_nan_corner():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.array([[1.0, np.nan], [3.0, 4.0]])
    # 查询点正好落在 (0, 0) 节点上，其他角点权重为 0
    point = np.array([0.0, 0.0])

    propagate = NumbaRegularGridInterpolator((x, y), values, nan_policy="propagate")
    assert np.allclose(propagate(point), 1.0)


def test_linear_nan_policy_raise():
    x = np.array([0.0, 1.0])
    values = np.array([1.0, np.nan])
    with pytest.raises(ValueError, match="NaN"):
        NumbaRegularGridInterpolator((x,), values, nan_policy="raise")


def test_linear_all_missing_returns_fill_value():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    values = np.full((2, 2), np.nan)
    interp = NumbaRegularGridInterpolator(
        (x, y), values, nan_policy="ignore", fill_value=-99.0
    )
    got = interp(np.array([0.5, 0.5]))
    assert np.allclose(got, -99.0)
