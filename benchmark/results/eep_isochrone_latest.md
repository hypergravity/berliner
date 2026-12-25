# EEP convention and isochrone benchmark

- log age: `9`
- contour interpolation: `pchip`
- joblib n_jobs: `4`

## EEP scheme validation

| Model | Tracks | Sequential EEP | Primary anchors pass | Metric segments | Non-monotonic | Metric residual median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MIST v1.2 | 196 | 196/196 | 196/196 | 1511 | 0 | 0.1215 | 0.3207 |
| MIST v2.5 | 171 | 171/171 | 171/171 | 1453 | 0 | 0.0008 | 0.0925 |
| PARSEC v1.2s | 84 | 84/84 | 84/84 | 588 | 0 | 0.0012 | 0.0487 |
| PARSEC v2.0 | 72 | 72/72 | 72/72 | 493 | 0 | 0.0007 | 0.6041 |

Metric residuals are the maximum absolute difference between the normalized cumulative line-element distance and the normalized EEP coordinate inside each primary-anchor segment.  They are not strictly zero because the metric is evaluated on the finite EEP-sampled tracks rather than on the original continuous history.

## Published isochrone comparison

| Model | Synth points | Common mass range [Msun] | median |ΔlogTeff| | RMS logTeff | median |ΔlogL| | RMS logL | median |Δlogg| | RMS logg |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MIST v1.2 | 615 | 0.102–2.288 | 0.0003 | 0.0047 | 0.0017 | 0.0620 | 0.0013 | 0.0803 |
| MIST v2.5 | 619 | 0.100–2.288 | 0.0026 | 0.0093 | 0.0116 | 0.1154 | 0.0152 | 0.1489 |
| PARSEC v1.2s | 531 | 0.752–2.299 | 0.0004 | 0.0016 | 0.0041 | 0.0178 | 0.0051 | 0.0240 |
| PARSEC v2.0 | 528 | 0.810–2.268 | 0.0030 | 0.0061 | 0.0142 | 0.0760 | 0.0140 | 0.0986 |

Figure: `eep_isochrone_validation.png`.
