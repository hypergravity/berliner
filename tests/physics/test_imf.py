import numpy as np
import pytest

from berliner.physics.imf import (
    available_imfs,
    imf,
    imf_cdf,
    imf_pdf,
    integrate_imf,
    sample_imf,
)


def test_available_imfs():
    names = available_imfs()
    assert "salpeter1955" in names
    assert "kroupa2001" in names
    assert "chabrier2003" in names
    assert "broken_power_law" in names
    assert "lognormal" in names


def test_salpeter_slope_and_normalization():
    masses = np.array([1.0, 2.0, 10.0])
    values = imf(masses, "salpeter55", normalize=False)
    assert np.allclose(values, masses ** (-2.35))
    assert np.isclose(imf(1.0, "salpeter"), 1.0)
    assert np.isclose(imf(2.0, "salpeter") / imf(1.0, "salpeter"), 2.0 ** (-2.35))


def test_kroupa_is_continuous_at_breaks():
    for kind in ("kroupa", "kroupa2001"):
        eps = 1.0e-9
        for break_mass in (0.08, 0.5):
            left = imf(break_mass * (1.0 - eps), kind, normalize=False)
            right = imf(break_mass * (1.0 + eps), kind, normalize=False)
            assert np.isclose(left, right, rtol=1e-5)
        # high-mass slope should approach Kroupa -2.3
        high = imf(np.array([5.0, 10.0]), kind, normalize=False)
        assert np.isclose(high[1] / high[0], 2.0 ** (-2.3), rtol=1e-4)
        # low-mass slope should approach -1.3 between 0.08 and 0.5
        mid = imf(np.array([0.1, 0.4]), kind, normalize=False)
        assert np.isclose(mid[1] / mid[0], 4.0 ** (-1.3), rtol=1e-4)


def test_chabrier_and_lognormal_positive():
    masses = np.geomspace(0.01, 100.0, 200)
    for kind in ("chabrier", "chabrier2003", "lognormal"):
        values = imf(masses, kind)
        assert np.all(np.isfinite(values))
        assert np.all(values > 0.0)
        assert np.isclose(imf(1.0, kind), 1.0)


def test_generic_broken_power_law():
    values = imf(
        np.array([0.1, 1.0, 10.0]),
        "broken_power_law",
        breaks=(0.5, 2.0),
        alphas=(1.0, 2.0, 3.0),
        normalize=False,
    )
    expected = np.array([0.1 ** -1.0, 0.5 * 1.0 ** -2.0, 1.0 * 10.0 ** -3.0])
    assert np.allclose(values, expected)


def test_integrate_and_pdf():
    numeric = integrate_imf(1.0, 10.0, "salpeter1955", n_grid=32768)
    analytic = (1.0 - 10.0 ** (-1.35)) / 1.35
    assert np.isclose(numeric, analytic, rtol=2e-3)
    assert np.isclose(imf_pdf(1.0, 1.0, 10.0, "salpeter1955"), 1.0 / analytic)
    assert np.isclose(imf_cdf(10.0, 1.0, 10.0, "salpeter1955"), 1.0)
    assert imf_cdf(1.0, 1.0, 10.0, "salpeter1955") == 0.0


def test_sample_imf_range_and_reproducibility():
    masses = sample_imf(20000, 0.1, 5.0, "salpeter", seed=42)
    assert masses.shape == (20000,)
    assert masses.min() >= 0.1
    assert masses.max() <= 5.0
    masses_again = sample_imf(20000, 0.1, 5.0, "salpeter", seed=42)
    assert np.allclose(masses, masses_again)
    # empirical median should match the analytic Salpeter median
    median = np.median(masses)
    alpha = 2.35
    mmin, mmax = 0.1, 5.0
    # CDF(m) = (mmin^(1-alpha) - m^(1-alpha)) / (mmin^(1-alpha) - mmax^(1-alpha))
    m_med = (
        0.5 * (mmin ** (1.0 - alpha) + mmax ** (1.0 - alpha))
    ) ** (1.0 / (1.0 - alpha))
    assert np.isclose(median, m_med, rtol=0.05)


def test_unknown_imf_raises():
    with pytest.raises(ValueError):
        imf(1.0, "not_an_imf")
    with pytest.raises(ValueError):
        sample_imf(10, 0.0, 1.0, "salpeter")
