"""Core types and utilities for the sampling module."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping

import numpy as np


def as_rng(rng: np.random.Generator | int | None = None) -> np.random.Generator:
    """Convert common RNG specifications into ``np.random.Generator``."""
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    if rng is None:
        return np.random.default_rng()
    raise TypeError(f"unsupported rng specification: {type(rng)!r}")


def systematic_resample(
    weights: np.ndarray,
    n_samples: int,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Draw ``n_samples`` indices by systematic resampling."""
    generator = as_rng(rng)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size == 0:
        raise ValueError("empty weights")
    if np.any(w < 0.0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and non-negative")
    total = w.sum()
    if total <= 0.0:
        raise ValueError("weights must have positive sum")
    w = w / total
    positions = (generator.random() + np.arange(int(n_samples))) / int(n_samples)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    return np.clip(np.searchsorted(cdf, positions, side="right"), 0, w.size - 1)


def eval_log_prob(log_prob, points) -> np.ndarray:
    """Evaluate a log-probability callable on a ``(n, d)`` point array."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1:
        pts = pts[None, :]
    try:
        values = log_prob(pts)
        values = np.asarray(values, dtype=float)
        if values.shape == (pts.shape[0],):
            return values
        if values.ndim == 0 and pts.shape[0] == 1:
            return values.reshape(1)
    except Exception:
        pass
    values = np.array([float(log_prob(point)) for point in pts], dtype=float)
    if values.shape != (pts.shape[0],):
        raise ValueError("log_prob returned an unexpected shape")
    return values


@dataclass
class SampleResult:
    """Standard container returned by all samplers.

    Fields:

    - ``samples``: posterior samples with shape ``(n_samples, n_dim)``.
    - ``log_prob``: optional target log density evaluated at each sample.
    - ``weights``: optional normalised importance weights with shape
      ``(n_samples,)``; ``None`` means all samples carry equal weight.
    - ``diagnostics``: sampler-specific scalar/diagnostic information.
    - ``meta``: additional metadata (sampler name, configuration, ...).
    """

    samples: np.ndarray
    log_prob: np.ndarray | None = None
    weights: np.ndarray | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        samples = np.asarray(self.samples, dtype=float)
        if samples.ndim == 1:
            samples = samples[:, None]
        if samples.ndim != 2:
            raise ValueError("samples must be a 2D array (n_samples, n_dim)")
        object.__setattr__(self, "samples", samples)
        n = samples.shape[0]
        if self.log_prob is not None:
            log_prob = np.asarray(self.log_prob, dtype=float).reshape(-1)
            if log_prob.size != n:
                raise ValueError("log_prob length does not match samples")
            object.__setattr__(self, "log_prob", log_prob)
        if self.weights is not None:
            weights = np.asarray(self.weights, dtype=float).reshape(-1)
            if weights.size != n:
                raise ValueError("weights length does not match samples")
            if np.any(weights < 0.0) or not np.all(np.isfinite(weights)):
                raise ValueError("weights must be finite and non-negative")
            total = float(weights.sum())
            if total <= 0.0:
                raise ValueError("weights must have positive sum")
            object.__setattr__(self, "weights", weights / total)

    def __len__(self) -> int:
        return self.samples.shape[0]

    @property
    def n_samples(self) -> int:
        return self.samples.shape[0]

    @property
    def n_dim(self) -> int:
        return self.samples.shape[1]

    @property
    def has_weights(self) -> bool:
        return self.weights is not None

    def ess(self) -> float:
        """Kish effective sample size (equal-weight samples return n_samples)."""
        if self.weights is None:
            return float(self.n_samples)
        return float(1.0 / np.sum(self.weights**2))

    def mean(self) -> np.ndarray:
        if self.weights is None:
            return self.samples.mean(axis=0)
        return np.average(self.samples, axis=0, weights=self.weights)

    def covariance(self) -> np.ndarray:
        if self.weights is None:
            centered = self.samples - self.samples.mean(axis=0)
            return centered.T @ centered / max(self.n_samples - 1, 1)
        mean = self.mean()
        centered = self.samples - mean
        return (centered * self.weights[:, None]).T @ centered

    def resample(
        self,
        n_samples: int | None = None,
        *,
        rng: np.random.Generator | int | None = None,
    ) -> "SampleResult":
        """Return equal-weight samples (with replacement if weighted)."""
        n = self.n_samples if n_samples is None else int(n_samples)
        if n < 0:
            raise ValueError("n_samples must be non-negative")
        generator = as_rng(rng)
        if self.weights is None:
            indices = generator.integers(0, self.n_samples, size=n)
        else:
            indices = systematic_resample(self.weights, n, generator)
        log_prob = (
            None if self.log_prob is None else self.log_prob[indices]
        )
        return SampleResult(
            samples=self.samples[indices],
            log_prob=log_prob,
            weights=None,
            diagnostics=dict(self.diagnostics),
            meta=dict(self.meta),
        )


class Sampler(ABC):
    """Abstract base class for all berliner samplers."""

    name: ClassVar[str] = "sampler"

    @abstractmethod
    def sample(
        self,
        n_samples: int,
        *,
        rng: np.random.Generator | int | None = None,
    ) -> SampleResult:
        """Draw ``n_samples`` samples and return a :class:`SampleResult`."""
        raise NotImplementedError
