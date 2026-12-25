# Population simulation

## The scenario

Given an IMF, population parameters, and a number of stars, simulate a stellar
population:

```text
IMF + (age, metallicity, [alpha/Fe], ...) + N_stars -> population
```

The population can be returned as a resolved star catalog, and summarized as
a colour-magnitude diagram, luminosity function, or integrated spectrum.

## Two equivalent routes

berliner supports two ways to build a population, and they share the same
underlying EEP and track machinery.

### Route A: star-by-star sampling

1. Draw `N_stars` initial masses from an IMF (`berliner.physics.imf`).
2. For each star, evaluate the single-star forward model at
   `(age, mass, metallicity, ...)`.
3. Return a catalog of observables.

This route naturally supports discrete populations, small N, arbitrary prior
distributions, and selection effects. It depends on the single-star forward
model ({doc}`single-star-forward`) and on efficient batch interpolation.

### Route B: isochrone integration

1. Synthesize an isochrone at the target age and metallicity
   ({doc}`../concepts/isochrones`).
2. Attach IMF weights along the isochrone.
3. Integrate or sample along the contour.

This route is the standard choice for large N and for comparing with classical
simple stellar population synthesis. `eep_contour` synthesis resolves rapid
phases, so IMF weighting along the contour remains well behaved.

## What is implemented today

| Component | Module | Status |
| --- | --- | --- |
| IMF evaluation, integration, CDF, sampling | `berliner.physics` | implemented |
| Track loading (MIST and PARSEC EEP FITS) | `berliner.isochrones.loaders` | implemented |
| Isochrone synthesis | `berliner.isochrones.synthesis` | implemented |
| Bolometric corrections and photometry | `berliner.observables` | implemented for YBC and MIST BC |
| Single-star forward model | `berliner.observables.forward` | `forward_star` implemented |
| Population generator facade | future module | planned |
| Selection / completeness / extinction layers | future module | planned |

The IMF layer is sufficient to draw initial masses, and `forward_star` maps
each `(age, mass, metallicity)` draw to EEP, surface properties and synthetic
magnitudes. The missing pieces for resolved populations are the batch
population-generator facade and selection/completeness layers.

## Sketch of the intended API

```python
from berliner.physics import sample_imf
from berliner.observables import simulate_population

masses = sample_imf(
    n=10_000,
    kind="kroupa2001",
    mmin=0.1,
    mmax=100.0,
    seed=42,
)

population = simulate_population(
    masses=masses,
    age=1e9,
    metallicity=0.014,
    bands=("G", "BP", "RP"),
)
```

For an IMF-weighted isochrone, the intended flow is:

```python
iso = synthesize_isochrone(tracks, log_age=9.0)
weights = ...  # IMF weight per isochrone point
```

## Sampling and inference

The sampling layer ({doc}`../concepts/sampling`) is relevant to population
work in two ways:

- drawing masses or other parameters from arbitrary distributions;
- fitting population parameters (age, metallicity, IMF slope, ...) to
  observed photometry, where degeneracies and multiple modes are common.
  `SampleResult` standardizes the output of `emcee`, `dynesty`, and the
  built-in samplers so downstream code can treat them uniformly.

## Related pages

- {doc}`../tutorials/population-simulation`: step-by-step tutorial
- {doc}`single-star-forward`: single-star forward model used by Route A
- {doc}`../concepts/isochrones`: isochrone construction used by Route B
- {doc}`../concepts/physics-imf`: IMF definitions and sampling
- {doc}`../concepts/sampling`: standardized samplers
