# Sampler benchmark

## Targets

1. **4D standard Gaussian** — unimodal with known mean and covariance.
2. **Multinest eggbox** — 13 equal-height modes on a bounded domain.

Each sampler is scored on accuracy of the posterior moments, effective sample
size / acceptance, runtime, and robustness. The report contains the full
scoring table with star ratings.

## Summary

The details are in `benchmark/results/sampler_latest.md`.

- On the Gaussian, exact and importance-based samplers are fastest; MCMC
  samplers are accurate but pay autocorrelation cost.
- On eggbox, `DynestySampler` is the most reliable general choice.
- `EmceeSampler` also performs well on eggbox because walkers are initialized
  uniformly and the modes are symmetric and equal height. Treat this as a
  property of the benchmark geometry, not a general multimodal guarantee; for
  unequal or isolated modes prefer nested sampling or a mixture model.

Posterior figures:

- `benchmark/results/sampler_gaussian_posterior.png`
- `benchmark/results/sampler_eggbox_posterior.png`

## Reproduce

```bash
python benchmark/benchmark_samplers.py
```

Requires the optional sampling dependencies:

```bash
pip install -e ".[sampling,plot]"
```
