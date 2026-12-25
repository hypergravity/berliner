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

## Current status

The IMF layer, track loading, isochrone synthesis, BC grids, photometry and
`forward_star` are implemented; the tutorial builds the ingredients of both
routes step by step ({doc}`../tutorials/population-simulation`). The batch
population-generator facade and selection/completeness layers are planned.
The intended call, given `masses` drawn from an IMF, is:

```python
from berliner.observables import simulate_population

population = simulate_population(
    masses=masses,
    age=1e9,
    metallicity=0.014,
    bands=("G", "BP", "RP"),
)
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
- {doc}`../tutorials/stellar-inference`: MCMC inference for single-star parameters
- {doc}`single-star-forward`: single-star forward model used by Route A
- {doc}`../concepts/isochrones`: isochrone construction used by Route B
- {doc}`../concepts/physics-imf`: IMF definitions and sampling
- {doc}`../concepts/sampling`: standardized samplers
