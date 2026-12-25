# Model comparison

## Four-model isochrone comparison

At `log_age=9, feh=0, alpha_feh=0, vvcrit=0`:

| Model | Version | Notes |
| --- | --- | --- |
| MIST | 1.2 | MIST anchors and metric |
| MIST | 2.5 | reference implementation of MIST EEP |
| PARSEC | 1.2s | degraded metric without central structure columns |
| PARSEC | 2.0 | stitched TAB + non-rotating HB, resampled to MIST-style EEP |

Figure: `benchmark/results/isochrone_logage9_feh0_4models.png`.

## Notes on the comparison

- The common EEP range is `1–808`. MIST tracks extend to post-AGB/WD indices
  (`1409–1721`), while current PARSEC output stops at `TPAGB`.
- PARSEC v2.0 tracks for low-mass stars are stitched from the TAB file and a
  horizontal-branch track interpolated at `M_TRGB` from the non-rotating HB
  grid.
- Very low mass PARSEC tracks (0.09–0.7 Msun) are kept as raw FITS because
  they do not reach the RGB tip.

## Published EEP convention and isochrone validation

`benchmark/benchmark_eep_isochrones.py` audits the published tracks against
the versioned EEP specs and compares the synthesized isochrone at
`log_age=9` with the official published isochrone at the same composition.
It runs per-model tasks in parallel with joblib (`--n-jobs auto` uses the
idle CPU count) and uses PCHIP contour interpolation by default. Latest
results: `benchmark/results/eep_isochrone_latest.{md,json}`.

EEP scheme audit: every track has sequential EEP labels, passes the primary
anchor check, and has a monotone spacing metric between anchors:

| Model | Tracks | Sequential EEP | Primary anchors pass | Metric segments | Non-monotonic | Metric residual median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MIST v1.2 | 196 | 196/196 | 196/196 | 1511 | 0 | 0.1215 | 0.3207 |
| MIST v2.5 | 171 | 171/171 | 171/171 | 1453 | 0 | 0.0008 | 0.0925 |
| PARSEC v1.2s | 84 | 84/84 | 84/84 | 588 | 0 | 0.0012 | 0.0487 |
| PARSEC v2.0 | 72 | 72/72 | 72/72 | 493 | 0 | 0.0007 | 0.6041 |

Metric residuals are the maximum absolute difference between the normalized
cumulative line-element distance and the normalized EEP coordinate inside
each primary-anchor segment. MIST v1.2 has a larger residual because its
published EEP resampling uses a different metric/weight convention; the
berliner spec follows the current MIST v2.5 definition rather than
reproducing the legacy v1.2 spacing. MIST v2.5 and PARSEC v2.0 residuals are
dominated by the finite EEP sampling and the near-constant-age bridges
(`RGBTip -> ZACHeB` for PARSEC, low-mass HB for MIST v2.5).

Published isochrone comparison (synthesized vs official, common mass range):

| Model | Synth points | Common mass range [Msun] | median \|ΔlogTeff\| | RMS logTeff | median \|ΔlogL\| | RMS logL | median \|Δlogg\| | RMS logg |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MIST v1.2 | 615 | 0.102–2.288 | 0.0003 | 0.0047 | 0.0017 | 0.0620 | 0.0013 | 0.0803 |
| MIST v2.5 | 619 | 0.100–2.288 | 0.0026 | 0.0093 | 0.0116 | 0.1154 | 0.0152 | 0.1489 |
| PARSEC v1.2s | 531 | 0.752–2.299 | 0.0004 | 0.0016 | 0.0041 | 0.0178 | 0.0051 | 0.0240 |
| PARSEC v2.0 | 528 | 0.810–2.268 | 0.0030 | 0.0061 | 0.0142 | 0.0760 | 0.0140 | 0.0986 |

Figure: `benchmark/results/eep_isochrone_validation.png`.

See {doc}`../concepts/eep-coordinates` for the construction details.
