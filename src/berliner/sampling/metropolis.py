"""Random-walk Metropolis-Hastings sampler."""

from __future__ import annotations

import numpy as np

from .core import Sampler, SampleResult, as_rng, eval_log_prob


class MetropolisHastingsSampler(Sampler):
    """Metropolis-Hastings sampler with random-walk Gaussian proposals."""

    name = "metropolis_hastings"

    def __init__(
        self,
        log_prob,
        *,
        x0,
        proposal_cov=None,
        proposal_scale: float | None = None,
        burn_in: int = 1000,
        thin: int = 1,
        adapt_scale: bool = True,
        target_acceptance: float = 0.234,
    ) -> None:
        self.log_prob = log_prob
        self.x0 = np.asarray(x0, dtype=float).reshape(-1)
        if self.x0.size == 0:
            raise ValueError("x0 must have at least one dimension")
        ndim = self.x0.size
        if proposal_cov is None:
            proposal_cov = np.eye(ndim)
        self.proposal_cov = np.asarray(proposal_cov, dtype=float)
        if self.proposal_cov.shape != (ndim, ndim):
            raise ValueError("proposal_cov shape does not match x0")
        self.proposal_scale = (
            float(proposal_scale)
            if proposal_scale is not None
            else float(2.38 / np.sqrt(ndim))
        )
        if self.proposal_scale <= 0.0:
            raise ValueError("proposal_scale must be positive")
        if burn_in < 0 or thin < 1:
            raise ValueError("burn_in must be >= 0 and thin >= 1")
        self.burn_in = int(burn_in)
        self.thin = int(thin)
        self.adapt_scale = bool(adapt_scale)
        self.target_acceptance = float(target_acceptance)
        self._chol = np.linalg.cholesky(self.proposal_cov)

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
        ndim = self.x0.size
        if n == 0:
            return SampleResult(
                samples=np.empty((0, ndim)),
                log_prob=np.empty(0),
                meta={"sampler": self.name},
            )
        current = self.x0.copy()
        current_logp = float(
            eval_log_prob(self.log_prob, current[None, :])[0]
        )
        log_scale = float(np.log(self.proposal_scale))
        total_steps = self.burn_in + n * self.thin
        samples = np.empty((n, ndim), dtype=float)
        log_probs = np.empty(n, dtype=float)
        stored = 0
        accepted_total = 0
        accepted_burn = 0
        window_accepts = 0
        window_steps = 0
        accept_interval = max(20, self.burn_in // 10) if self.burn_in else 1
        for step in range(total_steps):
            proposal = current + np.exp(log_scale) * (
                self._chol @ generator.standard_normal(ndim)
            )
            proposal_logp = float(
                eval_log_prob(self.log_prob, proposal[None, :])[0]
            )
            u = generator.random()
            accept = False
            if np.isfinite(proposal_logp):
                if not np.isfinite(current_logp):
                    accept = True
                else:
                    accept = np.log(u) < (proposal_logp - current_logp)
            if accept:
                current = proposal
                current_logp = proposal_logp
                accepted_total += 1
                window_accepts += 1
                if step < self.burn_in:
                    accepted_burn += 1
            window_steps += 1
            if step >= self.burn_in:
                offset = step - self.burn_in + 1
                if offset % self.thin == 0:
                    samples[stored] = current
                    log_probs[stored] = current_logp
                    stored += 1
            if (
                self.adapt_scale
                and self.burn_in > 0
                and step < self.burn_in
                and window_steps >= accept_interval
            ):
                rate = window_accepts / window_steps
                log_scale += 0.5 * (rate - self.target_acceptance)
                log_scale = float(np.clip(log_scale, -6.0, 6.0))
                window_accepts = 0
                window_steps = 0
            if stored >= n:
                break
        acceptance_rate = (
            accepted_total / total_steps if total_steps else 0.0
        )
        return SampleResult(
            samples=samples,
            log_prob=log_probs,
            diagnostics={
                "acceptance_rate": acceptance_rate,
                "burn_acceptance_rate": (
                    accepted_burn / self.burn_in if self.burn_in else 0.0
                ),
                "n_eval": total_steps + 1,
                "final_scale": float(np.exp(log_scale)),
                "burn_in": self.burn_in,
                "thin": self.thin,
            },
            meta={"sampler": self.name},
        )
