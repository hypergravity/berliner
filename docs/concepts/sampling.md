# Sampling

## Standardized sampler interface

Every sampler in `berliner.sampling` implements:

```python
result = sampler.sample(n_samples, rng=...)
```

and returns a `SampleResult`:

| Field | Meaning |
| --- | --- |
| `samples` | array of shape `(n_samples, n_dim)` |
| `log_prob` | log density (when available) |
| `weights` | importance / posterior weights (optional) |
| `diagnostics` | acceptance rate, ESS, autocorrelation, ... |
| `meta` | sampler-specific metadata |

`SampleResult` also provides `ess()`, `mean()`, `covariance()`, and
`resample()`.

## Available samplers

| Sampler | Type | Best for |
| --- | --- | --- |
| `InverseCDFSampler` | direct | 1D or factorized distributions with a cheap CDF |
| `RejectionSampler` | exact | bounded-support densities with a tight envelope |
| `ImportanceSampler` | weighted | moderate dimension, good proposal |
| `MetropolisHastingsSampler` | MCMC | general unimodal posteriors |
| `EmceeSampler` | ensemble MCMC | unimodal, correlated posteriors; good with many walkers |
| `DynestySampler` | nested | evidence and multimodal posteriors |

Proposals: `GaussianProposal`, `UniformProposal`.

## Benchmark findings

Two benchmarks are included in `benchmark/results/sampler_latest.md`:

1. a 4D standard Gaussian (unimodal, known moments);
2. the Multinest `eggbox` function (13 equal-height modes).

Summary of the ranking (see the report for the full table):

- Exact / quasi-exact samplers are fast and accurate on the Gaussian.
- `DynestySampler` is the most reliable general choice for multimodal
  posteriors such as eggbox.
- `EmceeSampler` performs well on eggbox in the benchmark because walkers are
  initialized uniformly across the domain and the modes are symmetric and
  equal weight. Stretch moves can cross between modes, but this is a property
  of the initialization and geometry, not a general guarantee for multimodal
  inference. For strongly separated or unequal modes, use a nested sampler or
  a mixture-model parameterization.

## Relationship to the rest of berliner

The sampling layer is used in two places:

- drawing from physical distributions (IMF, population parameters);
- posterior inference over stellar or population parameters, where the
  forward model is `(age, mass, metallicity) -> observation` or an isochrone
  fit. Because `SampleResult` is uniform across samplers, a fitting pipeline
  can swap `emcee` and `dynesty` without rewriting downstream code.

A worked MCMC example with a corner plot and input-error comparison is in
{doc}`../tutorials/stellar-inference`.
