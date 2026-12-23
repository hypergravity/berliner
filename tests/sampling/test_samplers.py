import numpy as np
import pytest

from berliner.sampling import (
    DynestySampler,
    EmceeSampler,
    GaussianProposal,
    ImportanceSampler,
    InverseCDFSampler,
    MetropolisHastingsSampler,
    RejectionSampler,
    SampleResult,
    UniformProposal,
    systematic_resample,
)


def test_sample_result_weights_and_resample():
    samples = np.array([[0.0], [1.0], [2.0]])
    result = SampleResult(samples=samples, weights=np.array([1.0, 1.0, 2.0]))
    assert np.isclose(result.weights.sum(), 1.0)
    assert np.isclose(result.mean()[0], 1.25)
    assert result.ess() == pytest.approx(1.0 / np.sum(result.weights**2))
    resampled = result.resample(100, rng=1)
    assert resampled.samples.shape == (100, 1)
    assert resampled.weights is None
    indices = systematic_resample(result.weights, 10, rng=1)
    assert indices.shape == (10,)
    assert np.all((indices >= 0) & (indices < 3))


def test_proposals():
    g = GaussianProposal([0.0, 0.0], np.eye(2))
    x = g.sample(10, rng=1)
    assert x.shape == (10, 2)
    assert np.allclose(g.logpdf(np.zeros(2)), -np.log(2.0 * np.pi))
    u = UniformProposal([0.0, 0.0], [1.0, 1.0])
    assert np.isclose(u.logpdf([0.5, 0.5]), 0.0)
    assert u.logpdf([1.5, 0.5]) == -np.inf


def test_inverse_cdf_gaussian_and_imf():
    sampler = InverseCDFSampler.from_pdf(
        lambda x: np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi),
        -8.0,
        8.0,
        n_grid=8193,
    )
    result = sampler.sample(20000, rng=1)
    assert result.samples.shape == (20000, 1)
    assert abs(result.mean()[0]) < 0.03
    assert abs(result.samples[:, 0].std() - 1.0) < 0.03
    imf_sampler = InverseCDFSampler.from_imf("kroupa2001", 0.1, 100.0)
    masses = imf_sampler.sample(1000, rng=1).samples[:, 0]
    assert masses.min() >= 0.1
    assert masses.max() <= 100.0


def test_rejection_sampler_gaussian():
    def log_prob(x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        return -np.log(2.0 * np.pi) - 0.5 * np.sum(x**2, axis=1)

    proposal = GaussianProposal(np.zeros(2), np.eye(2) * 1.2)
    sampler = RejectionSampler(
        log_prob,
        proposal,
        log_envelope=0.5 * 2 * np.log(1.2),
    )
    result = sampler.sample(2000, rng=1)
    assert result.samples.shape == (2000, 2)
    assert result.diagnostics["acceptance_rate"] > 0.5
    assert np.allclose(result.mean(), 0.0, atol=0.1)
    assert np.allclose(result.covariance(), np.eye(2), atol=0.15)


def test_importance_sampler_gaussian():
    def log_prob(x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        return -np.log(2.0 * np.pi) - 0.5 * np.sum(x**2, axis=1)

    proposal = GaussianProposal(np.zeros(2), np.eye(2) * 1.2)
    result = ImportanceSampler(log_prob, proposal).sample(4000, rng=1)
    assert result.weights is not None
    assert result.ess() > 0.7 * 4000
    assert np.allclose(result.mean(), 0.0, atol=0.1)
    assert np.allclose(result.covariance(), np.eye(2), atol=0.15)


def test_metropolis_hastings_sampler_gaussian():
    def log_prob(x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        return -np.log(2.0 * np.pi) - 0.5 * np.sum(x**2, axis=1)

    sampler = MetropolisHastingsSampler(
        log_prob, x0=np.array([0.5, -0.3]), burn_in=500
    )
    result = sampler.sample(1000, rng=2)
    assert result.samples.shape == (1000, 2)
    assert 0.05 < result.diagnostics["acceptance_rate"] < 0.8
    assert np.allclose(result.mean(), 0.0, atol=0.25)
    assert np.allclose(result.covariance(), np.eye(2), atol=0.35)


def test_emcee_sampler_gaussian():
    pytest.importorskip("emcee")

    def log_prob(x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        return -np.log(2.0 * np.pi) - 0.5 * np.sum(x**2, axis=1)

    x0 = np.random.default_rng(5).normal(size=(8, 2))
    sampler = EmceeSampler(log_prob, x0=x0, burn_in=200)
    result = sampler.sample(500, rng=2)
    assert result.samples.shape == (500, 2)
    assert result.weights is None
    assert np.allclose(result.mean(), 0.0, atol=0.35)


def test_dynesty_sampler_gaussian():
    pytest.importorskip("dynesty")

    def log_prob(x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        return -np.log(2.0 * np.pi) - 0.5 * np.sum(x**2, axis=1)

    sampler = DynestySampler(
        log_prob,
        bounds=np.array([[-6.0, 6.0], [-6.0, 6.0]]),
        nlive=50,
        dlogz=2.0,
        sample_method="rwalk",
    )
    result = sampler.sample(200, rng=2)
    assert result.samples.shape == (200, 2)
    assert np.allclose(result.mean(), 0.0, atol=0.25)
    assert np.isfinite(result.diagnostics["logz"])
    assert np.isclose(
        result.diagnostics["logz"] - np.log(1.0 / 144.0),
        0.0,
        atol=0.7,
    )
