# Legacy code

## What is in `berliner.legacy`

`berliner.legacy` archives the v1 runtime code. It is kept for reference and
compatibility, not as the primary API.

- It is never imported automatically when `import berliner` runs.
- Its absolute imports are rewritten to `berliner.legacy.*`.
- It no longer depends on the external `regli` package; interpolation goes
  through `berliner.interpolation` (`RGI`, `TrackSet` cross-track
  interpolation, bolometric correction grids).
- `joblib` remains a runtime dependency because the legacy code uses it.

## Compatibility layer

| Legacy piece | Current replacement |
| --- | --- |
| `legacy.interpolate.rgi.RGI` | thin wrapper over `berliner.interpolation` grid classes |
| `legacy.interpolate._grid` | `bisect_interval`, `grid_index_2d` local helpers |
| `legacy.grid._track_set.TrackSet` | cross-track bilinear interpolation already uses `RegularGridInterpolator` |
| `legacy.mist.bc` | BC grid interpolation through `RegularGridInterpolator` |

## When to use it

Use `berliner.legacy` only to reproduce old results or to consult v1
algorithms. New work should use `berliner.coordinates`, `berliner.adapters`,
`berliner.isochrones`, and `berliner.physics`.

See {doc}`../development/legacy-code` for the migration details.
