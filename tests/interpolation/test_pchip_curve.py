"""Tests for one-dimensional PCHIP curves."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from berliner.interpolation import PchipCurve


def test_pchip_curve_matches_scipy_values_and_derivatives() -> None:
    x = np.array([0.0, 0.4, 1.1, 1.9, 3.0])
    y = np.array([0.0, 1.2, 0.9, 2.4, 3.0])
    query = np.array([0.1, 0.4, 0.7, 1.5, 2.9])

    curve = PchipCurve(x, y)
    reference = PchipInterpolator(x, y)

    np.testing.assert_allclose(curve(query), reference(query), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        curve.derivative(query),
        reference.derivative()(query),
        rtol=1e-12,
        atol=1e-12,
    )


def test_pchip_curve_supports_vector_values() -> None:
    x = np.linspace(0.0, 2.0, 5)
    y = np.stack([x**2, 3.0 * x + 1.0], axis=1)
    curve = PchipCurve(x, y)
    value = curve(0.75)
    assert value.shape == (2,)
    np.testing.assert_allclose(
        value[0], PchipInterpolator(x, y[:, 0])(0.75), rtol=1e-12
    )
    np.testing.assert_allclose(
        value[1], PchipInterpolator(x, y[:, 1])(0.75), rtol=1e-12
    )


def test_pchip_curve_invert_monotone() -> None:
    x = np.array([1.0, 2.0, 4.0, 8.0])
    y = np.log10(x)
    curve = PchipCurve(x, y)
    target = np.array([0.2, 0.5, 0.8])
    recovered = curve.invert(target)
    np.testing.assert_allclose(curve(recovered), target, rtol=1e-10, atol=1e-10)


def test_pchip_curve_invert_decreasing_with_plateau() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([3.0, 2.0, 2.0, 1.0])
    curve = PchipCurve(x, y)
    assert curve.invert(2.0) == 2.0
    recovered = curve.invert(np.array([2.5, 1.5]))
    np.testing.assert_allclose(curve(recovered), [2.5, 1.5], rtol=1e-10, atol=1e-10)


def test_pchip_curve_invert_roots_handles_non_monotone() -> None:
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([0.0, 2.0, 1.0])
    curve = PchipCurve(x, y)
    roots = curve.invert_roots(1.5)
    assert roots.size == 2
    np.testing.assert_allclose(curve(roots), 1.5, rtol=1e-10, atol=1e-10)
    assert np.all(np.diff(roots) > 0.0)
    assert curve.invert_roots(5.0).size == 0


def test_pchip_curve_bounds_and_validation() -> None:
    curve = PchipCurve([0.0, 1.0, 2.0], [0.0, 2.0, 3.0], fill_value=-1.0)
    assert curve(-0.5) == -1.0
    assert curve(2.5) == -1.0
    with pytest.raises(ValueError, match="strictly increasing"):
        PchipCurve([0.0, 1.0, 1.0], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="monotone"):
        PchipCurve([0.0, 1.0, 2.0], [0.0, 2.0, 1.0]).invert(1.0)
    strict = PchipCurve([0.0, 1.0], [0.0, 1.0], bounds_error=True)
    with pytest.raises(ValueError, match="outside curve range"):
        strict(2.0)
    with pytest.raises(ValueError, match="outside curve range"):
        strict.invert(2.0)
