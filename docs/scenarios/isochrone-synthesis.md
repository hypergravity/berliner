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

## How it works

1. Load EEP tracks with the model-specific loader.
2. Follow the EEP contour across the track grid at the target age.
3. At each EEP step, interpolate the initial mass that reaches the target age.
4. Interpolate all stellar properties at that mass and EEP.

The default `method="eep_contour"` follows the construction idea of Dotter
(2016), resolving rapid phases such as the IAMS–TAMS hook.

## What is implemented today

| Component | Module | Status |
| --- | --- | --- |
| Track reading and canonicalization | `berliner.adapters` | implemented for MIST and PARSEC |
| Versioned EEP definitions | `berliner.coordinates` | implemented for MIST 1.2/2.5 and PARSEC 1.2s/2.0 |
| Isochrone synthesis | `berliner.isochrones.synthesis` | implemented, default `eep_contour` |
| Four-model comparison | `scripts/compare_isochrones.py` | implemented; figure in `benchmark/results/` |
| Track / isochrone repair | `berliner.repair` | planned |

## Related pages

- {doc}`../concepts/isochrones`: isochrone construction and model comparison
- {doc}`../concepts/eep-coordinates`: EEP conventions and versions
- {doc}`../tutorials/model-comparison`: step-by-step comparison tutorial
- {doc}`../benchmarks/model-comparison`: validation figure and caveats
- {doc}`../api/isochrones`: API reference
