# Tutorial: comparing MIST and PARSEC isochrones

berliner normalizes MIST and PARSEC tracks onto a common interface so that
isochrones at the same age and composition can be compared directly.

## Available model versions

EEP definitions are versioned per model:

| Model | Version | Spec |
| --- | --- | --- |
| MIST | 1.2 | `MIST_V12_SPEC` |
| MIST | 2.5 | `MIST_V25_SPEC` |
| PARSEC | 1.2s | `PARSEC_V12S_SPEC` |
| PARSEC | 2.0 | `PARSEC_V20_SPEC` |

## Synthesizing and plotting

1. Load each model's EEP tracks with `load_mist_track_set` or
   `load_parsec_track_set_fits`.
2. Call `synthesize_isochrone` at the same target `log_age`.
3. Plot the resulting temperature–luminosity loci on the same axes.

The repository script `scripts/compare_isochrones.py` performs this comparison
for `logAge=9, feh=0, afe=0, v/vcrit=0`, and the generated figure is
`benchmark/results/isochrone_logage9_feh0_4models.png`.

## What to look for

- MIST v2.5 and MIST v1.2 share the same anchor scheme, so differences come
  from the underlying evolution models rather than the coordinate definition.
- PARSEC v2.0 tracks are stitched from TAB + non-rotating HB and resampled
  onto MIST-style EEPs.
- PARSEC v1.2s uses a degraded spacing metric because central structure
  columns are absent from parts of the data.

See {doc}`../concepts/eep-coordinates` and {doc}`../concepts/isochrones` for
details on the EEP construction.
