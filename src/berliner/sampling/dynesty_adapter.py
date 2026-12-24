"""Optional dynesty nested-sampling adapter."""

from __future__ import annotations

import numpy as np

from .core import (
    Sampler,
    SampleResult,
    as_rng,
    eval_log_prob,
    systematic_resample,
)


class DynestySampler(Sampler):
    """Nested sampler backed by ``dynesty`` (static nested sampling)."""

    name = "dynesty"

    def __init__(
        self,
        log_prob,
        *,
        bounds=None,
        prior_transform=None,
        ndim: int | None = None,
        nlive: int = 250,
        dlogz: float = 0.5,
        bound: str = "multi",
        sample_method: str = "auto",
        maxcall: int | None = None,
        run_kwargs: dict | None = None,
    ) -> None:
        self.log_prob = log_prob
        if bounds is not None:
            bounds_arr = np.asarray(bounds, dtype=float)
            if bounds_arr.ndim != 2 or bounds_arr.shape[1] != 2:
                raise ValueError("bounds must have shape (ndim, 2)")
            if np.any(bounds_arr[:, 1] <= bounds_arr[:, 0]):
                raise ValueError("each upper bound must exceed its lower bound")
            self.bounds = bounds_arr
            self.prior_transform = None
            self.ndim = int(bounds_arr.shape[0])
        else:
            if prior_transform is None or ndim is None:
                raise ValueError(
                    "provide either bounds or both prior_transform and ndim"
                )
            self.bounds = None
            self.prior_transform = prior_transform
            self.ndim = int(ndim)
        self.nlive = int(nlive)
        self.dlogz = float(dlogz)
        self.bound = bound
        self.sample_method = sample_method
        self.maxcall = None if maxcall is None else int(maxcall)
        self.run_kwargs = {} if run_kwargs is None else dict(run_kwargs)

    def _prior_transform(self, u):
        u_arr = np.asarray(u, dtype=float)
        if self.bounds is None:
            return np.asarray(self.prior_transform(u_arr), dtype=float)
        return self.bounds[:, 0] + u_arr * (
            self.bounds[:, 1] - self.bounds[:, 0]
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
        if n == 0:
            return SampleResult(samples=np.empty((0, self.ndim)), meta={"sampler": self.name})
        try:
            import dynesty
        except ImportError as exc:
            raise ImportError(
                "DynestySampler requires the optional dependency 'dynesty'"
            ) from exc
        generator = as_rng(rng)
        seed = int(generator.integers(0, 2**32 - 1))
        rstate = np.random.default_rng(seed)

        def _log_likelihood(x):
            return float(eval_log_prob(self.log_prob, np.asarray(x)[None, :])[0])

        sampler = dynesty.NestedSampler(
            _log_likelihood,
            self._prior_transform,
            self.ndim,
            nlive=self.nlive,
            bound=self.bound,
            sample=self.sample_method,
            rstate=rstate,
        )
        run_kwargs = {
            "dlogz": self.dlogz,
            "print_progress": False,
        }
        if self.maxcall is not None:
            run_kwargs["maxcall"] = self.maxcall
        run_kwargs.update(self.run_kwargs)
        sampler.run_nested(**run_kwargs)
        results = sampler.results
        raws = np.asarray(results.samples, dtype=float)
        rawl = np.asarray(results.logl, dtype=float)
        weights = np.asarray(results.importance_weights(), dtype=float)
        raw_ess = float(1.0 / np.sum(weights**2))
        indices = systematic_resample(weights, n, generator)
        logz = float(results.logz[-1])
        logzerr = (
            float(results.logzerr[-1])
            if getattr(results, "logzerr", None) is not None
            and len(results.logzerr)
            else float("nan")
        )
        return SampleResult(
            samples=raws[indices],
            log_prob=rawl[indices],
            diagnostics={
                "logz": logz,
                "logzerr": logzerr,
                "raw_n_samples": int(raws.shape[0]),
                "raw_ess": raw_ess,
                "ncall": int(sampler.ncall),
                "n_eval": int(sampler.ncall),
                "nlive": self.nlive,
            },
            meta={"sampler": self.name},
        )
