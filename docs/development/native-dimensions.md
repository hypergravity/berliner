# Design: native-dimension model grids

## Motivation

Stellar model grids are not interchangeable as a single
`([Fe/H], log age, EEP)` cube. Each model has its own native parameter axes:

- MIST v2.5: `[Fe/H]` x `[alpha/Fe]` x `v/vcrit`
- PARSEC v2.0: `Z` x rotation
- future models: helium, alpha, or rotation axes

Flattening these axes loses physical dimensions. LACHESIS, for example, ships
its MIST cube as `mist_v2.5_vvcrit0.4.h5` with array axes
`(n_feh, n_age, n_eep, n_cols)`: `afe` and `vvcrit` are header attributes, not
interpolation axes. PARSEC is v1.25 without v2.0 rotation, Geneva is
non-rotating, and STAREVOL is the only grid with a rotation axis, which is
excluded from Bayesian model averaging. LACHESIS is also a single-star
inference tool (including two-component binary flux combination); it does not
provide population synthesis, star-formation histories, or simple stellar
population spectra.

berliner therefore keeps native axes as first-class objects across adapters,
the grid container, isochrone synthesis, forward modeling, and population
simulation. This page is the design proposal; it describes the API and rules
before any implementation.

## Scope and non-goals

In scope:

- a model-agnostic `ModelGrid` container with named axes and lazy cells;
- native-axis metadata parsing for MIST and PARSEC adapters;
- explicit selection and interpolation semantics along each axis;
- validation against official isochrones and against LACHESIS where a common
  slice exists.

Non-goals:

- single-star fitting, priors, or Bayesian model averaging;
- eager loading of all tracks or all grid cells;
- silent interpolation across discrete or physically non-linear axes;
- changing `berliner.legacy` or the existing `TrackSet` contract.

## Native axes inventory

| Model | Version | Native axes | Values | Data location |
| --- | --- | --- | --- | --- |
| MIST | v2.5 | `feh`, `afe`, `vvcrit` | 17 `[Fe/H]`, 5 `[alpha/Fe]` (-0.2 to +0.6), 2 `v/vcrit` (0.0, 0.4); 168 archives (2 `afe=+0.6` cells absent) | `raw/mist/v2.5/tracks/` |
| MIST | v1.2 | `feh`, `vvcrit` | 15 `[Fe/H]`, 2 `v/vcrit`; `[alpha/Fe]` fixed at 0 | `raw/mist/v1.2/tracks/` |
| PARSEC | v2.0 | `Z`, `rotation` | 13 `Z`; 7 rotations at solar `Z` (0.0, 0.3, 0.6, 0.8, 0.9, 0.95, 0.99) | `raw/parsec/v2.0/tracks/`, FITS under `docker/parsec_eep_v2.0/` |
| PARSEC | v1.2s | `Z` | 15 `Z` | `raw/parsec/v1.2s/tracks/` |
| Dartmouth | TBD | `feh`, `afe` (TBD) | not downloaded | planned |
| BaSTI | v2 | `feh`, `afe` (TBD) | not downloaded | planned |
| YaPSI | 2017 | `feh`, helium `Y` | 19 `[Fe/H]`, `Y=0.28` bundle | planned; source URL unavailable on 2026-12-24 |
| Geneva/SYCLIST | TBD | `Z`, rotation | rotation grid | planned |
| STAREVOL | TBD | `feh`, `Vini` | rotation axis | planned |

The missing MIST v2.5 cells are structural, not numerical: the grid must expose
a validity mask instead of filling them silently.

## Data model

### `GridAxis`

A named axis with values, units, and an interpolation policy:

```python
@dataclass(frozen=True)
class GridAxis:
    name: str                      # "feh", "afe", "vvcrit", "rotation", "helium"
    values: npt.NDArray[np.float64]
    unit: str = "dex"
    policy: str = "discrete"       # "discrete" or "continuous"
    provenance: str = ""
```

Policies:

| Axis | Default policy | Rationale |
| --- | --- | --- |
| `feh` | continuous | standard metallicity interpolation |
| `afe` | continuous, opt-in | alpha enhancement varies smoothly, but validate before enabling by default |
| `vvcrit` | discrete | 0.0 and 0.4 are distinct physical regimes |
| `rotation` | discrete | rotation is non-linear and PARSEC shares one non-rotating HB grid |
| `helium` | discrete, opt-in | sparse helium grids in current models |

### `GridCell`

One cell stores:

- the exact axis key, derived from native metadata and validated against the
  filename;
- a lazy loader (archive member or FITS path) returning a `TrackSet` or an
  isochrone grid;
- provenance: source manifest entry, archive SHA-256, repair report identifier
  if the cell was repaired;
- optional cached object, populated only on demand.

### `ModelGrid`

```python
grid = load_mist_grid(version="2.5", root="berliner-data/raw/mist/v2.5/tracks")
grid.axes["afe"].values       # array([-0.2, 0.0, 0.2, 0.4, 0.6])
grid.has(afe=0.4, vvcrit=0.0, feh=-1.0)

tracks = grid.select(afe=0.4, vvcrit=0.0, feh=-1.0)      # exact cell
iso = grid.synthesize(log_age=9.0, afe=0.0, vvcrit=0.4, feh=0.0)
```

Semantics:

- `select(**axes)` requires every axis named in the lookup, uses exact key
  matching with a small numeric tolerance, and raises `ValueError` for missing
  cells or unknown axes.
- `synthesize(log_age, **axes)` selects a cell and delegates to the existing
  `eep_contour` isochrone synthesis; the returned metadata records the native
  axis tuple and cell provenance.
- `interp(**targets)` interpolates only along axes whose policy is
  `continuous`; a request on a `discrete` axis raises unless the caller passes
  an explicit override. No extrapolation: out-of-range requests raise
  `ValueError`.
- No operation silently drops an axis. A request that omits an axis with more
  than one native value raises `ValueError` listing the available values.

## Cell interpolation

Exact-cell selection is the first milestone. Interpolation along continuous
axes is a separate, validated step:

1. interpolate within a `TrackSet` (existing track-level operations);
2. interpolate between adjacent cells at fixed EEP, using the same EEP
   coordinate for both cells;
3. validate against held-out native cells before enabling by default.

The new `isochrones` layer does not yet interpolate tracks across metallicity
or alpha. This must be implemented and validated before `interp` is used in
production.

## Module integration

- `src/berliner/isochrones/grid.py`: `GridAxis`, `GridCell`, `ModelGrid`, and
  lazy loaders.
- `src/berliner/adapters/mist.py`: parse `Yinit`, `Zinit`, `[Fe/H]`, `[a/Fe]`,
  and `v/vcrit` from the track header; validate against filename tags; expose
  them as cell metadata.
- `src/berliner/adapters/parsec.py`: expose `Z` and rotation axes; keep the
  shared non-rotating HB grid and VLMS separation explicit.
- `src/berliner/isochrones/synthesis.py`: `ModelGrid.synthesize` selects a cell
  and delegates to `synthesize_isochrone`; no duplicate synthesis logic.
- `src/berliner/observables`: the forward API accepts native axes, e.g.
  `(age, mass, metallicity, afe=..., vvcrit=..., rotation=...)`;
  `forward_star` currently takes one `TrackSet` composition and will read
  cells from the grid container once it exists.
- `src/berliner/repair`: repair reports attach to cells and preserve the native
  axis tuple.
- `src/berliner/download`: MIST download already supports `afe` and `vvcrit`;
  PARSEC rotation selection follows the same pattern later.

## Validation plan

1. **Structural checks**: enumerate MIST v2.5 as 168 cells with the two missing
   `afe=+0.6` cells marked invalid; MIST v1.2 as 30 cells; PARSEC v2.0 as 7
   rotation cells at `Z=0.014` plus separate VLMS.
2. **Physical sensitivity**: compare `afe=0.0` and `afe=+0.4` isochrones at the
   same `feh`, `age`, and `vvcrit`; assert measurable turnoff/color differences
   rather than identical output.
3. **Official isochrones**: compare synthesized MIST v2.5 isochrones with
   `raw/mist/v2.5/isochrones/theoretical/` and PARSEC v2.0 rotation isochrones
   with `raw/parsec/v2.0/isochrones/` at matching parameters.
4. **LACHESIS cross-check**: compare the `afe=0.0`, `vvcrit=0.4` slice with the
   LACHESIS cube at the same `(feh, log age)`; LACHESIS has no equivalent at
   other alpha or rotation values.
5. **Regression**: existing `TrackSet` and `eep_contour` results for the
   `afe=0.0`, `vvcrit=0.4` slice must remain unchanged; all tests must pass
   without loading the full 27.6 GiB MIST v2.5 archive.

## Risks and open questions

- **Lazy loading**: MIST v2.5 is 27.6 GiB compressed across 168 archives; the
  grid container must scan metadata without unpacking every track file, and
  tests must use small synthetic fixtures or one selected cell.
- **Discrete-axis interpolation**: `afe`, `vvcrit`, and `rotation` may
  eventually be interpolatable, but only after validation against official
  isochrones; defaults stay discrete or exact.
- **Missing cells**: a missing native cell must remain a structural fact, not
  be filled by interpolation unless explicitly requested.
- **Versioned axis registry**: MIST v1.2 and v2.5 have different axes; the
  axis schema is part of the model/version contract.
- **EEP consistency**: verify that MIST header anchors and the EEP metric are
  consistent across all 168 cells before enabling interpolation across
  composition axes.

## Implementation checklist

1. Add `GridAxis`, `GridCell`, and `ModelGrid` with lazy cell loaders and unit
   tests on synthetic cells.
2. Extend `adapters.mist` to parse and validate `feh`, `afe`, and `vvcrit`
   metadata; add the MIST v2.5 and v1.2 grid builders.
3. Build the PARSEC v2.0 `Z` x rotation grid from the generated FITS files.
4. Implement `select` and `synthesize` with native-axis metadata propagation.
5. Implement and validate optional `feh`/`afe` interpolation against held-out
   cells and official isochrones.
6. Extend the `observables` API and population sampler to accept native axes.
