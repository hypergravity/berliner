# Ecosystem positioning and model support

This page records the ecosystem survey behind berliner's roadmap: how existing
tools overlap with berliner, where berliner is intentionally different, and
which stellar evolution models are worth supporting next.

## Landscape

Most existing tools fall into one of three groups:

- **Grid access and interpolation**: `StellarTracks.jl`, `isochrones`, `MADYS`,
  `jjmodel`, `ysoisochrone`.
- **Bayesian parameter inference**: `isochrones`, `brutus`, `LACHESIS`, `BASTA`,
  `MADYS`.
- **Population synthesis**: `SPISEA`, `ProGeny`, `jjmodel`.

| Tool | Language | Main purpose | Model grids |
| --- | --- | --- | --- |
| `isochrones` | Python | MIST grid access + MCMC fitting | MIST (v2; v1 also had Dartmouth) |
| `brutus` | Python | Photometry + astrometry inference, 3D dust | MIST v1.2 |
| `StellarTracks.jl` | Julia | Track/isochrone interpolation + BC | PARSEC v1.2S, MIST v1.2/v2.5, BaSTI v1/v2 |
| `LACHESIS` | Python | Nested sampling + Bayesian model averaging | MIST v2.5, PARSEC v1.25, Dartmouth, BaSTI, YaPSI (+ Geneva, STAREVOL, BHAC15 single-grid) |
| `MADYS` | Python | Isochrone fitting for young/substellar objects | ~24 models, ~222 grids, ~300 filters |
| `SPISEA` | Python | Resolved/integrated cluster populations | MIST, Geneva, PARSEC, COSMIC |
| `BASTA` | Python | Asteroseismic + photometric inference | BaSTI, MIST, and others (HDF5) |
| `jjmodel` | C++/Python | Milky Way CMD modelling | PARSEC, MIST, BaSTI |
| `ProGeny` | R | Simple stellar population spectra | MIST, PARSEC, BaSTI |
| `ysoisochrone` | Python | Young-star isochrone fitting | MIST, PARSEC, Feiden, Baraffe |

`lachesis-grids`, the data package behind LACHESIS, already ships eight models
on a common `([Fe/H], log age, EEP)` HDF5 layout. Its rebuild scripts document
that Dartmouth, BaSTI, YaPSI, and PARSEC each needed a custom EEP-like
coordinate before interpolation worked: native row indices were not homologous
across ages, and YaPSI had to be anchored on central hydrogen. This is direct
evidence that the coordinate-repair problem berliner targets is real, and that
a harmonized isochrone cube alone is not a differentiator.

## Comparison with LACHESIS

- `lachesis-grids` ships eight models on a common `([Fe/H], log age, EEP)`
  layout. The MIST cube is `mist_v2.5_vvcrit0.4.h5`; its array has only
  `(n_feh, n_age, n_eep, n_cols)` axes, with `alpha_feh` and `vvcrit` stored
  as header attributes rather than interpolation axes. PARSEC is v1.25 (no
  v2.0 rotation), Geneva is non-rotating, and STAREVOL is the only grid with a
  rotation axis, which is excluded from Bayesian model averaging.
- LACHESIS interpolates `log_age` continuously with a
  `RegularGridInterpolator` over `(feh, age, eep)`, so arbitrary age within
  the grid range is not a gap. The real gaps are native alpha and rotation
  axes, track-level synthesis, repair and provenance, and population
  simulation.

## Overlap and differentiation

Where berliner overlaps with existing tools:

- Track and isochrone reading and interpolation: overlaps with
  `StellarTracks.jl`, `isochrones`, and `MADYS`.
- Isochrone synthesis: every grid tool does this; `eep_contour` follows the
  Dotter (2016) idea.
- IMF support: overlaps with `SPISEA` and `ProGeny`.
- Fitting and sampling: overlaps with `isochrones`, `brutus`, `LACHESIS`, and
  `MADYS`. berliner does not yet provide priors or likelihoods.

What berliner should be, and what existing tools do not expose as reusable
products:

1. **Auditable repair and provenance.** Versioned EEP specifications
   (`EEPSpec`), an explicit `berliner.repair` module with structured reports,
   SHA256 checksums, and per-directory manifests. Existing tools either trust
   upstream grids or hide ad hoc fixes inside loaders or private scripts.
2. **Versioned model contracts.** MIST v1.2/v2.5 and PARSEC v1.2s/v2.0 each
   have their own anchors, metric, and column conventions; header anchors are
   validated against physical events.
3. **Batch performance.** Numba linear/PCHIP/Hermite paths, rectified index
   space, `nan_policy`, and multi-observable batches, benchmarked on real 4D and
   5D grids.
4. **Native model dimensions.** Keep each model's native parameter axes
   instead of flattening everything to `([Fe/H], log age, EEP)`: MIST v2.5 has
   `[Fe/H]` x `[alpha/Fe]` x `v/vcrit`, PARSEC v2.0 has `Z` x rotation, and
   other models carry helium or alpha axes.
5. **Track-level synthesis and forward modeling.**
   `(age, mass, metallicity, alpha, rotation) -> observation` and
   resolved-population simulation from the same track-level core, rather than
   only interpolating precomputed isochrone cubes.
6. **Multi-model support at track level.** Extending the LACHESIS five is
   valuable only if it is done in this framework (tracks + native axes + EEP
   spec + repair + validation), not as a second copy of `lachesis-grids`.

Positioning: berliner is a **model-data and forward-modeling substrate**
(validated, repaired, versioned grids with native model dimensions plus fast
evaluation and population simulation). Inference tools are consumers of such a
substrate, not competitors. If berliner merely duplicated a fitting application
without a distinct data and repair story, the overlap criticism would be fair.

## The five LACHESIS models

| Model | Version | Tracks | Native EEP | Official isochrones | Status in berliner | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| MIST | v1.2, v2.5 | yes | yes | yes | supported; alpha and rotation axes not yet exposed | keep |
| PARSEC | v1.2s, v2.0 | yes | no (phase labels) | yes (CMD) | supported at Z=0.014; rotation axis and full Z sweep pending | high |
| Dartmouth (DSEP) | Dotter 2008 | yes | EEP column, not homologous | yes (web generator) | not supported | high |
| BaSTI | v2 (Hidalgo 2018) | yes | no (mass-sorted key points) | yes (~2100 points) | not supported | medium |
| YaPSI | Spada 2017 | yes (FITS track bundles) | no (rebuilt from tracks) | yes | not supported | medium |

Native parameter axes already present in the downloaded data:

- MIST v2.5: 168 track archives = 17 `[Fe/H]` x 5 `[alpha/Fe]` (-0.2 to +0.6)
  x 2 `v/vcrit` (0.0, 0.4); MIST v1.2: 30 archives = 15 `[Fe/H]` x 2 `v/vcrit`.
- PARSEC v2.0: 7 rotations (0.0, 0.3, 0.6, 0.8, 0.9, 0.95, 0.99) per Z.

Model notes:

- **Dartmouth**: official isochrones expose an EEP column, but the lower main
  sequence has mass holes and the index is not homologous across ages.
  Reconciling it needs either tracks or homologous resampling. Official
  isochrone files are large and released per photometric system, so start with
  one canonical system plus tracks.
- **BaSTI**: isochrones are sampled on about 2100 points with fixed key-point
  rows. The row index is not a phase coordinate, so a homologous metric or a
  track-based EEP is required. Tracks are available on the BaSTI-IAC site
  (`http://basti-iac.oa-abruzzo.inaf.it/`).
- **YaPSI**: the raw FITS bundle stores tracks as Chebyshev coefficients per
  mass and exposes central hydrogen, so EEP can be computed from tracks the
  same way as for MIST and PARSEC. The original download URL was unreachable
  when checked on 2026-12-24; availability must be re-checked before scheduling
  work.

Required infrastructure before adding models:

1. A native-axis model grid container: named axes (`feh`, `alpha_feh`,
   `vvcrit`, rotation, helium) with values, units, and provenance, where each
   cell holds a track set or isochrone grid.
2. An isochrone-grid canonical layer for models that ship isochrones without
   tracks.
3. New versioned `EEPSpec` or coordinate entries per model and version.
4. `berliner.repair` with structured reports; migrate PARSEC HB stitching and
   homologous resampling rules there.
5. Download scripts with manifests, checksums, and README per directory under
   `berliner-data/raw/<model>/<version>/`.
6. A validation harness comparing synthesized isochrones against official
   isochrones, reporting coverage and residuals.
7. A canonical filter and BC registry; photometric-system heterogeneity is the
   largest hidden cost of multi-model support.

## Other mainstream models

| Tier | Models | Rationale |
| --- | --- | --- |
| 1 (next beyond LACHESIS) | Geneva/SYCLIST | rotating massive stars; MIST/PARSEC are weak above ~15 Msun |
| 2 | Yonsei-Yale (Y2), STAREVOL, GARSTEC | widely used; STAREVOL adds rotation as a parameter |
| 3 (separate track) | BPASS | binary population synthesis, not single-star EEPs |
| 3 (separate track) | Lyon/Baraffe (BHAC15), AMES-Cond/Dusty, BT-Settl, ATMO | substellar/young, isochrone-only; different coordinate contract |

BPASS and substellar models should not be forced into the single-star EEP
framework: BPASS requires binary evolution, and substellar grids are
isochrone-only. They fit better as separate adapters under an isochrone-grid
layer.

## Recommended staging

- **Stage A: native-dimension grids for MIST and PARSEC.** Expose MIST v2.5
  `[alpha/Fe]` and `v/vcrit` axes (168 track archives already downloaded) and
  the PARSEC v2.0 rotation axis (7 rotation FITS already generated); finish
  the PARSEC metallicity sweep, move HB stitching into `repair`, validate
  against official isochrones, and implement repair reports and provenance.
- **Stage B: coverage for the remaining LACHESIS models.** Dartmouth, YaPSI,
  and BaSTI add coverage rather than a distinct capability; add them only if
  needed for comparison studies, with versioned coordinates and validation.
- **Stage C: more native axes and regimes.** Geneva/SYCLIST adds rotation and
  massive stars; Y2 and STAREVOL add further coverage; keep BPASS and
  substellar models as separate branches.

## Non-goals

- Reimplementing nested sampling or Bayesian model averaging; consume
  `berliner.sampling` or external tools instead.
- Reproducing the full MADYS matrix of 222 grids and 300 filters for
  young/substellar objects.
- Treating a harmonized isochrone cube as the product; the product is the
  track-level repaired versioned dataset plus a fast forward-modeling engine.
