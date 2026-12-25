# Single-star forward modeling

## The scenario

Given a star's parameters

```text
age, initial_mass, metallicity ([Fe/H] or Z), [alpha/Fe], ...
```

predict its observable state:

```text
EEP, Teff, log g, log L, surface abundances, absolute magnitudes, colours
```

This is the inverse of fitting stellar parameters from observations, and it is
the building block of population synthesis: once a single star can be mapped
from parameters to observations, a population is a draw of many such stars.

## Why this is a separate scenario

A common shortcut is to interpolate a pre-computed isochrone table at a fixed
age and metallicity. That is convenient for CMD fitting, but it is not a
general single-star map:

1. It only works at isochrone grid ages and metallicities.
2. It loses the track-level EEP coordinate, which is the natural continuous
   variable for rapid evolution phases.
3. It cannot represent a star whose parameters come from a prior or a
   posterior sample outside the tabulated grid.

berliner instead treats the track grid as the primary object:

```text
parameters
  -> locate the enclosing tracks (mass, metallicity, ...)
  -> find the EEP (or continuous position along the track) matching the age
  -> interpolate stellar properties and magnitudes
```

The same EEP machinery is shared with isochrone synthesis, so a single-star
prediction and a synthesized isochrone are consistent by construction.

## What is implemented

The full chain is implemented: `load_mist_tracks` and `load_parsec_tracks`
return canonical `Track` sequences, `age_to_eep` maps age to the EEP
coordinate, and `forward_star` combines track interpolation with a
`PhotometricSystem` built from YBC or MIST BC jam data. The result and domain
contracts (broadcasting, bounds behavior, extinction semantics) are documented
in {doc}`../concepts/observables`; see {doc}`../tutorials/single-star-forward`
for an executable walkthrough.

The implementation:

- interpolates the enclosing tracks in `log10(initial_mass)` at fixed EEP
  with shape-preserving PCHIP (`interpolation="pchip"`, default) and keeps
  `interpolation="linear"` as the piecewise-linear fallback;
- inverts the resulting `age(eep)` relation with `age_to_eep`, using the same
  `interpolation` and `age_coordinate` (`"log_age"` default or `"age"`);
- validates the requested metallicity and `alpha_feh` against `Track.meta`
  when composition metadata is present, and uses the native track composition
  for the BC grid;
- defaults to the shared pre-TPAGB range `eep_range=(1, 808)` and follows the
  track coverage for shorter tracks;
- broadcasts scalar and array inputs, returning NaN (with a warning) for
  masses or ages outside the track domain unless `bounds_error=True`.

Because PCHIP is differentiable, the same forward map can be wrapped in
`PchipGridInterpolator` for MCMC inference; the executable example is
{doc}`../tutorials/stellar-inference`.

## Real-data example

On the MIST v2.5 `[Fe/H]=0`, `[alpha/Fe]=0` track archive and MIST BC v2.5
`LSST`, `forward_star(age=4.57e9, initial_mass=1.0, metallicity=0.0, ...)`
gives `EEP ≈ 354`, `Teff ≈ 5834 K`, `log g ≈ 4.43`, `M_g ≈ 4.97`, and
`M_r ≈ 4.55`. On the PARSEC v2.0 `Z=0.014`, `ROT=0.00` track FITS and YBC
`CSST` jam release `20211014`, the same star gives `EEP ≈ 352`,
`Teff ≈ 5910 K`, `log g ≈ 4.42`, `M_g ≈ 4.92`, and `M_r ≈ 4.52`.

`forward_star` currently requires a track sequence for one composition and
`metallicity_kind="z"` when total `Z` is passed instead of `[Fe/H]`.
Cross-metallicity interpolation will come with the `ModelGrid` described in
{doc}`../development/native-dimensions`.

## Related pages

- {doc}`../tutorials/single-star-forward`: executable walkthrough
- {doc}`../tutorials/stellar-inference`: MCMC inference from synthetic photometry
- {doc}`../concepts/observables`: photometry and forward-model contract
- {doc}`../concepts/eep-coordinates`
- {doc}`../concepts/interpolation`
- {doc}`population-simulation`
