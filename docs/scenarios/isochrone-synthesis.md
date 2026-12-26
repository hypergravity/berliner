# Isochrone synthesis and model comparison

## The scenario

Given stellar evolution tracks, a target age, and a chemical composition,
produce the corresponding isochrone and compare models on the same EEP
footing:

```text
(tracks, age, metallicity, [alpha/Fe], rotation, ...)
    -> synthesized isochrone
    -> comparison across MIST and PARSEC versions
```

Tracks from MIST and PARSEC differ in file format, EEP conventions, and
treatment of post-MS phases. The goal is to normalize them into one track
representation so that isochrones at the same age and composition can be
compared directly.

## Current status

`berliner.isochrones` provides the canonical `Track` container, MIST/PARSEC
loaders, and `synthesize_isochrone` with the default `eep_contour` method and
shape-preserving PCHIP interpolation (`interpolation="pchip"`, with
`interpolation="linear"` as fallback). The construction and the difference
from `method="track"` are described in {doc}`../concepts/isochrones`. The
four-model comparison is produced by `scripts/compare_isochrones.py`; the
published-data EEP convention and official-isochrone validation are produced
by `benchmark/benchmark_eep_isochrones.py` and summarized in
{doc}`../benchmarks/model-comparison`; track repair and EEP recalibration
live in `berliner.repair`.

## Related pages

- {doc}`../concepts/isochrones`: isochrone construction and model comparison
- {doc}`../concepts/eep-coordinates`: EEP conventions and versions
- {doc}`../tutorials/model-comparison`: executable comparison tutorial
- {doc}`../benchmarks/model-comparison`: validation figure and caveats
- {doc}`../api/isochrones`: API reference
