"""One-dimensional inverse-CDF sampler."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .core import Sampler, SampleResult, as_rng


class InverseCDFSampler(Sampler):
    """Sample a 1D distribution using a tabulated inverse CDF.

    Suitable for IMF, age, metallicity, extinction and other univariate
    generative priors.  For a multivariate target use one of the posterior
    samplers instead.
    """

    name = "inverse_cdf"

    def __init__(
        self,
        cdf_grid: np.ndarray,
        x_grid: np.ndarray,
        *,
        stratified: bool = False,
    ) -> None:
        cdf = np.asarray(cdf_grid, dtype=float).reshape(-1)
        grid = np.asarray(x_grid, dtype=float).reshape(-1)
        if cdf.size != grid.size:
            raise ValueError("cdf_grid and x_grid must have the same length")
        if cdf.size < 2 or np.any(np.diff(cdf) <= 0.0):
            raise ValueError("cdf_grid must be strictly increasing")
        if np.any(np.diff(grid) <= 0.0):
            raise ValueError("x_grid must be strictly increasing")
        if cdf[0] != 0.0 or not np.isclose(cdf[-1], 1.0):
            raise ValueError("cdf_grid must run from 0 to 1")
        self.cdf_grid = cdf
        self.x_grid = grid
        self.stratified = bool(stratified)

    @classmethod
    def from_pdf(
        cls,
        pdf: Callable[[np.ndarray], np.ndarray],
        xmin: float,
        xmax: float,
        *,
        n_grid: int = 8192,
        log_grid: bool = False,
        stratified: bool = False,
    ) -> "InverseCDFSampler":
        if xmax <= xmin:
            raise ValueError("xmax must be greater than xmin")
        if n_grid < 8:
            raise ValueError("n_grid must be at least 8")
        if log_grid:
            if xmin <= 0.0:
                raise ValueError("log_grid requires xmin > 0")
            grid = np.geomspace(float(xmin), float(xmax), int(n_grid))
        else:
            grid = np.linspace(float(xmin), float(xmax), int(n_grid))
        values = np.asarray(pdf(grid), dtype=float)
        if values.shape != grid.shape:
            values = np.broadcast_to(values, grid.shape).astype(float)
        if np.any(values < 0.0) or not np.all(np.isfinite(values)):
            raise ValueError("pdf must be finite and non-negative")
        seg = 0.5 * (values[:-1] + values[1:]) * np.diff(grid)
        cdf = np.concatenate(([0.0], np.cumsum(seg)))
        if cdf[-1] <= 0.0 or not np.isfinite(cdf[-1]):
            raise ValueError("pdf integral is not positive")
        cdf = cdf / cdf[-1]
        cdf[0] = 0.0
        cdf[-1] = 1.0
        keep = np.concatenate(([True], np.diff(cdf) > 0.0))
        grid = grid[keep]
        cdf = cdf[keep]
        if cdf.size < 2:
            raise ValueError("tabulated CDF has too few points")
        cdf[0] = 0.0
        cdf[-1] = 1.0
        return cls(cdf, grid, stratified=stratified)

    @classmethod
    def from_imf(
        cls,
        kind: str = "kroupa2001",
        mmin: float = 0.1,
        mmax: float = 100.0,
        *,
        n_grid: int = 8192,
        stratified: bool = False,
        **params,
    ) -> "InverseCDFSampler":
        from berliner.physics.imf import imf

        def _pdf(mass):
            return imf(mass, kind, normalize=False, **params)

        return cls.from_pdf(
            _pdf,
            mmin,
            mmax,
            n_grid=n_grid,
            log_grid=True,
            stratified=stratified,
        )

    def sample(
        self,
        n_samples: int,
        *,
        rng: np.random.Generator | int | None = None,
    ) -> SampleResult:
        n = int(n_samples)
        if n < 0:
            raise ValueError("n_samples must be non-negative")
        generator = as_rng(rng)
        if self.stratified:
            u = (np.arange(n) + generator.random(n)) / max(n, 1)
            generator.shuffle(u)
        else:
            u = generator.random(n)
        values = np.interp(u, self.cdf_grid, self.x_grid)
        return SampleResult(
            samples=values[:, None],
            meta={"sampler": self.name, "stratified": self.stratified},
        )
