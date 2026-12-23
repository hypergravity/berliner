# Model comparison

## Four-model isochrone comparison

At `logAge=9, feh=0, afe=0, v/vcrit=0`:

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

See {doc}`../concepts/eep-coordinates` for the construction details.
