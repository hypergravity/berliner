"""Generic rejection sampler."""

from __future__ import annotations

import numpy as np

from .core import SampleResult, Sampler, as_rng, eval_log_prob


class RejectionSampler(Sampler):
    """Accept-reject sampler using an explicit proposal and log-envelope.

    The envelope must satisfy ``log_prob(x) - log_q(x) <= log_envelope`` for
    all ``x`` in the support of the proposal.
    """

    name = "rejection"

    def __init__(
        self,
        log_prob,
        proposal,
        *,
        log_envelope: float = 0.0,
        batch_size: int = 4096,
        max_attempts: int | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.log_prob = log_prob
        self.proposal = proposal
        self.log_envelope = float(log_envelope)
        self.batch_size = int(batch_size)
        self.max_attempts = max_attempts

    def sample(
        self,
        n_samples: int,
        *,
        rng: np.random.Generator | int | None = None,
    ) -> SampleResult:
        n = int(n_samples)
        if n < 0:
            raise ValueError("n_samples must be non-negative")
        if n == 0:
            return SampleResult(samples=np.empty((0, 1)), meta={"sampler": self.name})
        generator = as_rng(rng)
        max_attempts = (
            int(self.max_attempts)
            if self.max_attempts is not None
            else max(100000, 1000 * n)
        )
        accepted_samples = []
        accepted_logp = []
        accepted_total = 0
        proposed = 0
        while accepted_total < n and proposed < max_attempts:
            batch = min(self.batch_size, max_attempts - proposed)
            if batch <= 0:
                break
            points = self.proposal.sample(batch, generator)
            logp = eval_log_prob(self.log_prob, points)
            logq = np.asarray(self.proposal.logpdf(points), dtype=float).reshape(-1)
            log_ratio = logp - logq - self.log_envelope
            accept = np.log(generator.random(batch)) < log_ratio
            accept &= np.isfinite(logp)
            proposed += batch
            if np.any(accept):
                accepted_samples.append(points[accept])
                accepted_logp.append(logp[accept])
                accepted_total += int(np.sum(accept))
        if accepted_total < n:
            raise RuntimeError(
                f"rejection sampler accepted {accepted_total}/{n} samples "
                f"after {proposed} proposals; check the envelope or raise max_attempts"
            )
        samples = np.concatenate(accepted_samples, axis=0)[:n]
        log_prob = np.concatenate(accepted_logp, axis=0)[:n]
        acceptance_rate = accepted_total / proposed if proposed else 0.0
        return SampleResult(
            samples=samples,
            log_prob=log_prob,
            diagnostics={
                "proposed": proposed,
                "accepted": accepted_total,
                "acceptance_rate": acceptance_rate,
                "n_eval": proposed,
            },
            meta={"sampler": self.name, "log_envelope": self.log_envelope},
        )
