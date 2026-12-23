"""Importance sampling and weighted-resampling utilities."""

from __future__ import annotations

import numpy as np

from .core import SampleResult, Sampler, as_rng, eval_log_prob, systematic_resample


class ImportanceSampler(Sampler):
    """Simple importance sampler with a fixed proposal distribution."""

    name = "importance"

    def __init__(self, log_prob, proposal) -> None:
        self.log_prob = log_prob
        self.proposal = proposal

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
        if n == 0:
            return SampleResult(
                samples=np.empty((0, 1)),
                weights=np.empty(0),
                meta={"sampler": self.name},
            )
        samples = self.proposal.sample(n, generator)
        logp = eval_log_prob(self.log_prob, samples)
        logq = np.asarray(self.proposal.logpdf(samples), dtype=float).reshape(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            logw = logp - logq
        finite = np.isfinite(logw)
        if not np.any(finite):
            raise RuntimeError("importance sampler produced no finite weights")
        max_logw = float(np.max(logw[finite]))
        weights = np.zeros(n, dtype=float)
        weights[finite] = np.exp(logw[finite] - max_logw)
        total = float(weights.sum())
        if total <= 0.0 or not np.isfinite(total):
            raise RuntimeError("importance sampler weights sum to zero")
        weights = weights / total
        ess = float(1.0 / np.sum(weights**2))
        return SampleResult(
            samples=samples,
            log_prob=logp,
            weights=weights,
            diagnostics={
                "ess": ess,
                "effective_sample_size": ess,
                "max_weight": float(weights.max()),
                "n_eval": n,
            },
            meta={"sampler": self.name},
        )
