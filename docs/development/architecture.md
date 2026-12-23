# Architecture

## Package layout

```text
src/berliner/
  interpolation/   multi-dimensional grid interpolators and curve utilities
  coordinates/     versioned EEP definitions, event detection, resampling
  adapters/        model-specific readers (MIST, PARSEC) and track stitching
  isochrones/      canonical Track/TrackSet, loaders, isochrone synthesis
  physics/         IMF and other astrophysical ingredients
  sampling/        standardized samplers, proposals, SampleResult
  observables/     photometric layer (planned)
  diagnostics/     analysis helpers (planned)
  legacy/          archived v1 code, isolated from the new API
```

The source uses the `src` layout so that the installed package is always
tested, never the repository directory by accident, and so that packaging does
not pick up data or scratch files from the project root.

## Layering rules

1. `coordinates` and `interpolation` do not import model adapters. They define
   the math and the coordinate conventions.
2. `adapters` translate each model's native file format into canonical track
   arrays and apply the appropriate EEP spec.
3. `isochrones`, `physics`, `observables`, and `sampling` build on those
   lower layers. They never parse native model files directly.
4. `legacy` is self-contained and imports only `berliner.interpolation` as a
   compatibility dependency. Importing `berliner` does not import `legacy`.

## Why versioned EEP specs

MIST and PARSEC differ in both anchor locations and in which columns are
available for measuring evolutionary distance. A single hard-coded EEP
definition would either reject valid data or silently produce wrong spacing.
`EEPSpec` makes the model and version explicit, and lets a degraded metric be
requested rather than inferred.

## Data flow

```text
native files
   |  adapters
   v
canonical tracks (mass, eep, age, log_Teff, log_g, ...)
   |  isochrones / observables
   v
isochrones, single-star forward models, populations
```

## Testing

Tests are organized by module under `tests/`:

```text
tests/
  interpolation/
  coordinates/
  adapters/
  isochrones/
  physics/
  sampling/
  legacy/
```

`pytest` is configured with `testpaths = ["tests"]` so archived `_test.py`
files under `src/berliner/legacy/` are not collected.
