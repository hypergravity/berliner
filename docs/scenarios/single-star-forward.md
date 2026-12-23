# Single-star forward modeling

## The scenario

Given a star's parameters

```text
age, initial_mass, metallicity ([Fe/H] or Z), [alpha/Fe], rotation, ...
```

predict its observable state:

```text
Teff, log g, log L, surface abundances, absolute magnitudes, colours, spectra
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

## Planned pipeline

```text
(age, mass, metallicity, ...)
    -> age_to_eep / locate_eep
    -> interpolate track properties at (mass, metallicity, eep)
    -> bolometric correction / bolometric magnitude
    -> band magnitudes and colours
    -> observation
```

Each stage maps to a module:

| Stage | Module | Status |
| --- | --- | --- |
| Track reading and canonicalization | `berliner.adapters` | implemented for MIST and PARSEC |
| EEP definitions and resampling | `berliner.coordinates` | implemented, versioned |
| Grid interpolation | `berliner.interpolation` | implemented, benchmarked |
| Age to EEP mapping | `berliner.coordinates` | track-level interpolation implemented inside isochrone synthesis; public single-star helper planned |
| Bolometric corrections and photometry | `berliner.observables` | planned |
| Forward-model facade | `berliner.observables` / future module | planned |

```{note}
`berliner.observables` currently contains only an empty package placeholder.
The documentation reserves the contract `(age, mass, metallicity) -> observation`
so that later photometric layers plug into a stable interface rather than
changing the shape of the package.
```

## Interface sketch

The intended public contract, subject to refinement when the photometric layer
is implemented:

```python
from berliner.observables import forward_star

obs = forward_star(
    age=1e9,             # yr
    initial_mass=1.0,    # Msun
    metallicity=0.014,   # or feh=0.0
    bands=("G", "BP", "RP"),
)
```

The function should:

- accept scalar or array-like parameters and broadcast them;
- support MIST and PARSEC track grids through the same adapter interface;
- work in `eep` space internally so that age interpolation is monotonic and
  auditable;
- return a structured result containing the EEP coordinate, surface
  properties, and magnitudes.

Until that layer exists, the same computation can be assembled manually from
the existing modules: load tracks, interpolate properties over
`(log_mass, metallicity, eep)`, and solve for the EEP matching a target age.

## Related pages

- {doc}`../tutorials/single-star-forward`: step-by-step tutorial
- {doc}`../concepts/eep-coordinates`
- {doc}`../concepts/interpolation`
- {doc}`../concepts/observables`
- {doc}`population-simulation`
