import numpy as np

from berliner.interpolation import (
    blend_curves,
    cumulative_curve_length,
    curve_segment_length,
    resample_curve_by_length,
)


def test_curve_length_of_straight_line():
    points = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
    seg = curve_segment_length(points)
    cum = cumulative_curve_length(points)

    assert np.allclose(seg, [0.0, 5.0, 5.0])
    assert np.allclose(cum, [0.0, 5.0, 10.0])


def test_resample_curve_by_length_on_line():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    got = resample_curve_by_length(points, n_samples=5)

    expected = np.array(
        [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, 0.0]]
    )
    assert np.allclose(got, expected)


def test_blend_curves_midpoint():
    curve_a = np.array([[0.0, 0.0], [1.0, 0.0]])
    curve_b = np.array([[0.0, 2.0], [1.0, 2.0]])
    got = blend_curves((curve_a, curve_b), weights=(1.0, 1.0), n_samples=3)

    expected = np.array([[0.0, 1.0], [0.5, 1.0], [1.0, 1.0]])
    assert np.allclose(got, expected)
