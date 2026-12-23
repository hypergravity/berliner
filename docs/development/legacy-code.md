# Legacy code and migration

## Location

The v1 runtime code lives in `src/berliner/legacy/`. It was copied without
data files, PDFs, and caches. Absolute imports were rewritten to
`berliner.legacy.*`, and `legacy/__init__.py` intentionally does not import
the submodules.

## Removing the `regli` dependency

The v1 code depended on an external `regli` package for grid interpolation
and indexing. That functionality overlaps with `berliner.interpolation`, so
the dependency was removed:

- `legacy/interpolate/_grid.py` provides local `bisect_interval` and
  `grid_index_2d` helpers.
- `legacy/interpolate/rgi.py` is now a compatibility wrapper over
  `berliner.interpolation` classes (`RegularGridInterpolator`,
  `PchipGridInterpolator`, `CubicHermiteGridInterpolator`, ...).
- `legacy/grid/_track_set.py` uses `RegularGridInterpolator` for cross-track
  interpolation.
- `legacy/deprecated/_isochrone_set.py` uses `grid_index_2d`.
- `legacy/mist/bc/_bc.py` uses `RegularGridInterpolator`.

`regli` features that are not used by legacy code were not migrated.

`joblib` remains a regular dependency because legacy code imports it.

## Legacy test coverage

`tests/legacy/test_legacy_interpolation.py` checks:

- the `RGI` wrapper reproduces expected values on a regular grid;
- `TrackSet` interpolation works through the new interpolator.

## Practical notes

- Importing `berliner` never imports `berliner.legacy`.
- Legacy code is reference material; new features belong in the top-level
  packages.
- The archived files are not guaranteed to match the new API and are not
  covered by the main test suite beyond the compatibility tests above.
