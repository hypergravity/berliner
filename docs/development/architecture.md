# Architecture

## Package layout

```text
src/berliner/
  interpolation/   multi-dimensional grid interpolators and curve utilities
  coordinates/     versioned EEP definitions, event detection, resampling
  adapters/        model-specific readers (MIST, PARSEC) and track stitching
  repair/          PARSEC track repair, repair reports and provenance
  isochrones/      canonical Track (astropy Table subclass), loaders, isochrone synthesis
  physics/         IMF and other astrophysical ingredients
  sampling/        standardized samplers, proposals, SampleResult
  download/        independent online PARSEC and MIST downloaders
  observables/     BC grids (YBC, MIST BC), photometry and forward_star
  diagnostics/     read-only analysis helpers (planned)
  legacy/          archived v1 code, isolated from the new API
```

The source uses the `src` layout so that the installed package is always
tested, never the repository directory by accident, and so that packaging does
not pick up data or scratch files from the project root.

Public signatures follow the canonical parameter names documented in
{doc}`naming`; short aliases are rejected rather than translated.

## Layering rules

1. `coordinates` and `interpolation` do not import model adapters. They define
   the math and the coordinate conventions.
2. `adapters` translate each model's native file format into canonical track
   arrays and apply the appropriate EEP spec.
3. `isochrones`, `physics`, `observables`, and `sampling` build on those
   lower layers. They never parse native model files directly.
4. `repair` holds corrective track and isochrone operations with structured
   reports and provenance. Adapters parse native files, `coordinates` computes
   EEP geometry, and `diagnostics` performs read-only audits.
5. `download` is an independent online path: it returns Astropy tables and is
   not coupled to the offline adapter or isochrone stages.
6. `legacy` is self-contained and imports only `berliner.interpolation` as a
   compatibility dependency. Importing `berliner` does not import `legacy`.

## Why versioned EEP specs

MIST and PARSEC differ in both anchor locations and in which columns are
available for measuring evolutionary distance. A single hard-coded EEP
definition would either reject valid data or silently produce wrong spacing.
`EEPSpec` makes the model and version explicit, and lets a degraded metric be
requested rather than inferred.

## How the pieces connect

```text
online model services
    -> download        -> Astropy tables (independent path)

tracks (MIST / PARSEC)
    -> adapters        -> canonical tracks with EEP
    -> repair          -> auditable corrections and repair reports
    -> coordinates     -> EEP definitions, metric, resampling
    -> interpolation   -> fast multi-dimensional grid evaluation
    -> isochrones      -> isochrone synthesis
    -> physics         -> IMF and population ingredients
    -> observables     -> BC grids, photometry and forward_star (implemented); spectra (planned)
    -> sampling        -> posterior sampling and population draws
```

Single-star forward modeling and population simulation are the two top-level
consumers of this stack. Both are designed to work from canonical tracks and
EEP coordinates first, so they do not depend on pre-tabulated isochrones.

## Testing

Tests are organized by module under `tests/`:

```text
tests/
  interpolation/
  coordinates/
  adapters/
  isochrones/
  repair/
  physics/
  sampling/
  download/
  observables/
  legacy/
```

`pytest` is configured with `testpaths = ["tests"]` so archived `_test.py`
files under `src/berliner/legacy/` are not collected.
