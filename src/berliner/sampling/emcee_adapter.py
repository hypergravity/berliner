"""Optional emcee sampler adapter."""

from __future__ import annotations

import math

import numpy as np

from .core import Sampler, SampleResult, as_rng, eval_log_prob


class EmceeSampler(Sampler):
    """Affine-invariant ensemble sampler backed by ``emcee``."""

    name = "emcee"

    def __init__(
        self,
        log_prob,
        *,
        x0,
        n_walkers: int | None = None,
        burn_in: int = 500,
        thin: int = 1,
        moves=None,
        init_scale: float = 0.1,
    ) -> None:
        self.log_prob = log_prob
        x0 = np.asarray(x0, dtype=float)
        if x0.ndim not in (1, 2):
            raise ValueError("x0 must be 1D (base point) or 2D (walkers, ndim)")
        self.x0 = x0
        self.n_walkers = None if n_walkers is None else int(n_walkers)
        self.burn_in = int(burn_in)
        self.thin = int(thin)
        self.moves = moves
        self.init_scale = float(init_scale)
        if self.burn_in < 0 or self.thin < 1:
            raise ValueError("burn_in must be >= 0 and thin >= 1")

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
        try:
            import emcee
        except ImportError as exc:
            raise ImportError(
                "EmceeSampler requires the optional dependency 'emcee'"
            ) from exc
        generator = as_rng(rng)
        if self.x0.ndim == 1:
            ndim = self.x0.size
            n_walkers = self.n_walkers or max(32, 2 * ndim + 2)
            initial_state = self.x0[None, :] + self.init_scale * (
                generator.standard_normal((n_walkers, ndim))
            )
        else:
            initial_state = self.x0.copy()
            n_walkers, ndim = initial_state.shape
            if self.n_walkers is not None and self.n_walkers != n_walkers:
                raise ValueError("n_walkers does not match x0 shape")
        if n_walkers < 2 * ndim:
            raise ValueError("emcee requires at least 2 * ndim walkers")

        def _log_prob(points):
            return eval_log_prob(self.log_prob, points)

        sampler = emcee.EnsembleSampler(
            n_walkers,
            ndim,
            _log_prob,
            vectorize=True,
            moves=self.moves,
        )
        seed = int(generator.integers(0, 2**32 - 1))
        sampler._random = np.random.RandomState(seed)
        n_steps = max(1, int(math.ceil(n / n_walkers)))
        total_steps = self.burn_in + n_steps * self.thin
        sampler.run_mcmc(initial_state, total_steps, progress=False)
        chain = sampler.get_chain(discard=self.burn_in, thin=self.thin, flat=True)
        log_prob = sampler.get_log_prob(
            discard=self.burn_in, thin=self.thin, flat=True
        )
        if chain.shape[0] < n:
            raise RuntimeError("emcee produced fewer samples than requested")
        chain = chain[-n:]
        log_prob = log_prob[-n:]
        return SampleResult(
            samples=chain,
            log_prob=log_prob,
            diagnostics={
                "acceptance_rate": float(np.mean(sampler.acceptance_fraction)),
                "acceptance_fraction": sampler.acceptance_fraction.copy(),
                "n_walkers": n_walkers,
                "n_steps_after_burn": n_steps,
                "burn_in": self.burn_in,
                "thin": self.thin,
                "n_eval": int(total_steps * n_walkers),
            },
            meta={"sampler": self.name},
        )
