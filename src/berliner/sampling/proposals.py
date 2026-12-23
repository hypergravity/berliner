"""Simple proposal distributions used by rejection and importance samplers."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .core import as_rng


class Proposal(Protocol):
    def sample(self, n: int, rng: np.random.Generator | int | None = None) -> np.ndarray:
        ...

    def logpdf(self, points) -> np.ndarray:
        ...


class GaussianProposal:
    """Multivariate Gaussian proposal."""

    def __init__(self, mean, cov=None) -> None:
        self.mean = np.asarray(mean, dtype=float).reshape(-1)
        ndim = self.mean.size
        if cov is None:
            cov = np.eye(ndim)
        self.cov = np.asarray(cov, dtype=float)
        if self.cov.shape != (ndim, ndim):
            raise ValueError("covariance shape does not match mean dimension")
        self._chol = np.linalg.cholesky(self.cov)
        self._inv_cov = np.linalg.inv(self.cov)
        sign, logdet = np.linalg.slogdet(self.cov)
        if sign <= 0:
            raise ValueError("covariance must be positive definite")
        self._logdet = float(logdet)
        self.ndim = ndim

    def sample(self, n: int, rng: np.random.Generator | int | None = None) -> np.ndarray:
        generator = as_rng(rng)
        z = generator.standard_normal((int(n), self.ndim))
        return z @ self._chol.T + self.mean

    def logpdf(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        scalar = pts.ndim == 1
        pts2 = np.atleast_2d(pts)
        delta = pts2 - self.mean
        quad = np.einsum("ij,jk,ik->i", delta, self._inv_cov, delta)
        values = -0.5 * (self.ndim * np.log(2.0 * np.pi) + self._logdet + quad)
        return values[0] if scalar else values


class UniformProposal:
    """Uniform proposal on an axis-aligned box."""

    def __init__(self, low, high) -> None:
        self.low = np.asarray(low, dtype=float).reshape(-1)
        self.high = np.asarray(high, dtype=float).reshape(-1)
        if self.low.shape != self.high.shape:
            raise ValueError("low and high must have the same shape")
        if np.any(self.high <= self.low):
            raise ValueError("high must be greater than low")
        self.ndim = self.low.size
        self.volume = float(np.prod(self.high - self.low))
        self._logpdf = -np.log(self.volume)

    def sample(self, n: int, rng: np.random.Generator | int | None = None) -> np.ndarray:
        generator = as_rng(rng)
        return self.low + generator.random((int(n), self.ndim)) * (
            self.high - self.low
        )

    def logpdf(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        scalar = pts.ndim == 1
        pts2 = np.atleast_2d(pts)
        inside = np.all(
            (pts2 >= self.low) & (pts2 <= self.high), axis=1
        )
        values = np.where(inside, self._logpdf, -np.inf)
        return values[0] if scalar else values
