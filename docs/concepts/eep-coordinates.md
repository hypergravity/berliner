# EEP coordinates

## What an EEP is

An Equivalent Evolutionary Point (EEP) is a reparameterization of a stellar
evolution track from time to a dimensionless coordinate with fixed physical
meaning. Instead of storing "the 143rd row of this track", an EEP coordinate
says "this star is at ZAMS" or "this star is 3% of the way from IAMS to TAMS".

This matters because tracks have very different time samplings. Massive stars
spend most of their life on the main sequence but change rapidly near the
terminal age main sequence; low-mass stars have a long pre-main-sequence and a
dense post-main-sequence. EEP coordinates align physically equivalent phases
across masses and metallicities, which makes cross-track interpolation and
cross-model comparison possible.

## Anchor events

berliner follows the MIST event sequence:

| Event | Meaning |
| --- | --- |
| `PreMS` | pre-main-sequence start |
| `ZAMS` | zero-age main sequence |
| `IAMS` | intermediate-age main sequence |
| `TAMS` | terminal-age main sequence |
| `RGBTip` | tip of the red giant branch |
| `ZACHeB` | zero-age core helium burning |
| `TACHeB` | terminal-age core helium burning |
| `TPAGB` | thermally pulsing AGB |
| `PostAGB` | post-AGB start after the TP-AGB superwind |

The MIST v2.5 anchor EEP indices are `PreMS=1`, `ZAMS=202`, `IAMS=353`,
`TAMS=454`, `RGBTip=605`, `ZACHeB=631`, `TACHeB=707`, `TPAGB=808`,
`PostAGB=1409`, `WDCS=1420`, and `END=1721`; MIST v1.2 ends at `PostAGB=1409`
and `WDCS=1710`.

## Versioned EEP specifications

EEP definitions are not universal. berliner registers them per model family
and version through `EEPSpec` and `get_eep_spec`:

| Spec (`get_eep_spec`) | Python constant | Model / version | Notes |
| --- | --- | --- | --- |
| `mist_v1.2` | `MIST_V12_SPEC` | MIST 1.2 | native header anchors; MIST spacing metric |
| `mist_v2.5` | `MIST_V25_SPEC` | MIST 2.5 | native header anchors; full spacing metric |
| `parsec_v1.2s_bln` | `PARSEC_V12S_SPEC` | PARSEC 1.2s | berliner-derived; degraded metric when `LOG_TC`/`LOG_RHC` are absent |
| `parsec_v2.0_bln` | `PARSEC_V20_SPEC` | PARSEC 2.0 | berliner-derived; full metric on TAB+HB stitched tracks |
| `parsec_v1.2s_r16` | `PARSEC_V12S_R16_NATIVE_SPEC` | PARSEC 1.2s + COLIBRI PR16 | raw R16 MATCH rows kept unchanged; `eep = 1..N` row number |
| `parsec_v1.2s_r16_bln` | `PARSEC_V12S_R16_SPEC` | PARSEC 1.2s + COLIBRI PR16 | berliner-recalibrated; anchors 1–808 plus `PostAGB = 1409` for the COLIBRI TP-AGB segment |

The `_bln` suffix marks EEP definitions that berliner itself derives or
recalibrates; grids whose released EEP rows are kept unchanged keep their
native names (`mist_v1.2`, `mist_v2.5`, `parsec_v1.2s_r16`). The spec name is
also the `jam/model_grid/<eep_spec>/` directory key. Earlier spellings such as
`mist_v2.5_bln`, `parsec_v2.0`, and `parsec_v12s_r16` remain accepted as
`get_eep_spec` aliases.

The spacing metric converts track columns into a cumulative distance that is
resampled uniformly between anchors:

```text
Teff_scale=2, logL_scale=0.125, age_scale=1, Tc_scale=1, Rhoc_scale=1
```

PARSEC v1.2s tracks do not always contain central temperature / central
density columns, so the v1.2s spec falls back to a metric based on temperature,
luminosity, and age. This is explicit in the spec rather than silently
inferred from missing data.

For MIST, `parse_mist_header_anchors`, `events_from_header_anchors`, and
`validate_mist_track` read the EEP anchors declared in the track header and
check them against the physical events detected in the data.

## PARSEC track stitching

PARSEC v2.0 rotation grids do not ship a `.tab.hb` file for every rotation:
rotation is switched off at the ZAHB and the subsequent horizontal branch uses
the non-rotating ZAHB grid. berliner therefore:

1. loads the non-rotating HB grid;
2. interpolates an HB track at the TAB track's `M_TRGB` from the ZAHB mass
   grid;
3. stitches the HB track onto the end of the TAB track with an age offset;
4. resamples the stitched track onto the MIST-style EEP anchors.

The Rosenfield et al. (2016) `padova_tracks` v2.0 grid provides PARSEC v1.2s
tracks spliced with COLIBRI TP-AGB tracks. The raw grid keeps the released
rows unchanged under `parsec_v1.2s_r16` (`eep = 1..N`), while berliner also
recalibrates it onto the `parsec_v1.2s_r16_bln` spec: 1930-row
intermediate-mass tracks map the COLIBRI
TP-AGB rows onto `TPAGB = 808 -> PostAGB = 1409`, while low-mass HB-stitched
tracks and 1730-row massive tracks end at `TPAGB = 808`. The `PostAGB = 1409`
anchor is taken from the MIST v2.5 EEP scale, where the R16 final state matches
EEP 1409 for all 24 common masses 1.95–6.0 Msun near solar metallicity; the
six-column MATCH files lack core masses, so the Dotter (2016)
`(C+O core)/mass >= 0.8` criterion cannot be evaluated directly.

Tracks whose initial mass is high enough that the TAB file already includes
core helium burning (in the current Z=0.014 data this is `M >= 2.05 Msun`) are
resampled directly without stitching.

The very low mass regime (0.09–0.7 Msun in the current data) follows the legacy
Chen et al. (2014) 22-column format, lacks `LOG_TC`/`LOG_RHC`, and ends before
the RGB tip. These tracks are preserved as raw FITS rather than forced onto the
MIST EEP sequence.

## Key functions

- `compute_metric_distance(columns, spec=...)`
- `detect_primary_events(columns, spec=...)`
- `detect_hb_events(columns, spec=...)`
- `resample_to_eep(columns, events, spec=...)`
- `age_to_eep(eep, age, target_age, *, age_coordinate="log_age",
  interpolation="pchip", ...)` for single-star `age -> EEP` inversion; PCHIP
  is the default and `interpolation="linear"` is the explicit fallback
- `get_eep_spec(model, version)`

See {doc}`../api/coordinates` for signatures and docstrings.

## Known limitations

- PARSEC v1.2s and v2.0 EEP output stops at `TPAGB=808`; the MIST post-AGB/WD
  range (`1409–1721`) is not populated. The Rosenfield et al. (2016) grids
  (`parsec_v1.2s_r16` and `parsec_v1.2s_r16_bln`) extend the COLIBRI TP-AGB
  segment to `PostAGB=1409` but do not continue to WD cooling.
- The `RGBTip -> ZACHeB` bridge (EEP 606–630) is a linear connection rather
  than PARSEC's own sampling.
- The HB age convention is `TAB_end_age + (HB_age - HB_age[0])`; the PARSEC
  papers do not define a track-level stitched age.
- VLMS tracks are kept outside the EEP sequence.
