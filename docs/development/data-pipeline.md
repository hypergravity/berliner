# Data pipeline: PARSEC and MIST EEP tracks

This page covers the stellar-evolution EEP pipeline. For the complete model
and bolometric-correction data inventory, see {doc}`../data/tracks` and
{doc}`../data/bc`.

## PARSEC v2.0 rotation grids

Source data (example, Z=0.014):

```text
raw/parsec/v2.0/tracks/ALL_ROT_Z0.014_Y0.273/  (or the .zip archive)
  VAR_ROT0.00_SH_Z0.014_Y0.273/
  VAR_ROT0.30_SH_Z0.014_Y0.273/
  ...
```

Each rotation directory contains TAB tracks and a shared non-rotating HB file.
The rotation grid intentionally has no per-rotation `.TAB.HB`. Per the PARSEC
papers, rotation is switched off at the ZAHB and the horizontal branch uses
the non-rotating ZAHB grid.

`repair_parsec_grid` performs:

1. parse rotation and metallicity from directory/file names;
2. read TAB tracks and build a non-rotating HB ZAHB grid (`ParsecHBGrid`);
3. for low-mass tracks (`M_TRGB` below the high-mass threshold), locate the
   RGB tip, take `M_TRGB`, interpolate an HB track from the ZAHB grid, offset
   HB ages to `TAB_end_age`, and stitch;
4. for high-mass tracks whose TAB already contains core helium burning,
   resample directly;
5. resample onto the MIST-style EEP anchors using `PARSEC_V20_SPEC`
   (`parsec_v2.0_bln`);
6. write one compact FITS binary table per rotation, plus a separate FITS file
   for VLMS tracks.

Outputs are written under `processed/parsec/v2.0/Z0.014_Y0.273/` (repaired
FITS files plus `repair_report.json`), and one jam `.npz` per metallicity is
written to `jam/model_grid/parsec_v2.0_bln/`.

## Edge cases and current conventions

| Case | Handling |
| --- | --- |
| `M_TRGB` slightly above the HB ZAHB grid maximum | clamp within 0.05 Msun and emit a warning |
| VLMS 0.09–0.7 Msun, 22-column format, no `LOG_TC`/`LOG_RHC` | kept in separate `VLMS_*.fits`, not resampled to EEP |
| `RGBTip -> ZACHeB` | linear bridge (EEP 606–630) |
| HB age | `TAB_end_age + (HB_age - HB_age[0])` |
| Post-AGB / WD | not populated; PARSEC v1.2s/v2.0 data stops at `TPAGB=808` |

## PARSEC v1.2s

PARSEC v1.2s uses `.DAT` and `.HB.DAT` files. `inspect_parsec_grid` and
`repair_parsec_grid` support the older naming and use `PARSEC_V12S_SPEC`
(`parsec_v1.2s_bln`), whose metric omits central temperature and density when
those columns are missing.

## PARSEC v1.2s + COLIBRI PR16

The Rosenfield et al. (2016) `padova_tracks` v2.0 release supplies PARSEC v1.2s
upper main-sequence/RGB tracks spliced with COLIBRI TP-AGB tracks at 15
metallicities. Each MATCH track file has six columns
(`logAge Mass logTe Mbol logg C/O`); file names end in `_M<mass>.dat` for TAB,
massive, and COLIBRI tracks and `_M<mass>.HB.dat` for HB tracks. `berliner`
derives `LOG_L = (4.77 - Mbol) / 2.5`, keeps `logg` as `LOG_G`, infers
`LOG_R` from `LOG_G` and the current mass, and carries `C_OVER_O`.

`build_parsec_rosenfield2016_native_grid` keeps the released rows unchanged
under `parsec_v1.2s_r16` (`eep` = 1-based row number `1..N`, 600-row HB tracks
in a separate `hb_` group, VLMS in `vlms_`). `repair_parsec_rosenfield2016_grid`
recalibrates the rows onto `PARSEC_V12S_R16_SPEC` (`parsec_v1.2s_r16_bln`),
which uses the standard anchors `1..808` plus `PostAGB = 1409`:

| Rows | Role | Mapping |
| ---: | --- | --- |
| 600 | VLMS regular (0.1–0.7 Msun) | kept as separate VLMS tracks, not resampled |
| 1100 | low-mass TAB (ends at RGB tip) | `RGBTip` = last row; stitched to the shared HB grid and resampled to `1..808` |
| 600 | HB (`ZAHB` to end of PARSEC HB) | `TACHeB` at row 500; `TPAGB` age taken from the matching PARSEC v1.2s HB track |
| 1730 | massive (ends at `TPAGB_BEG`) | `RGBTip` 1100, `ZACHeB` 1130, `TACHeB` 1630, `TPAGB` 1729; resampled to `1..808` |
| 1930 | intermediate mass with COLIBRI TP-AGB | `TPAGB` 1730, `FIN`/`PostAGB` 1929; resampled to `1..1409` |

The low-mass HB stitching uses the PARSEC v1.2s HB grid because the six-column
release files do not contain core masses, and the HB `TPAGB` anchor is mapped
by age from the matching raw PARSEC v1.2s HB track. The `PostAGB = 1409`
anchor is anchored on the MIST v2.5 EEP scale: for all 24 common masses
1.95–6.0 Msun near solar metallicity the R16 final state's closest MIST EEP in
808–1409 is EEP 1409, and MIST enters the WD cooling sequence immediately
after 1409. The six-column files lack core masses, so the Dotter (2016)
`(C+O core)/mass >= 0.8` PostAGB criterion cannot be evaluated directly.

At `Z = 0.04` the released COLIBRI tracks start at 2.6 Msun (the 2.4 Msun
track has 1730 rows), while the CMD COLIBRI isochrone places TP-AGB stars near
2.385 Msun at `log_age = 9`. This coverage difference is recorded in the
validation reports.

Validation against the CMD COLIBRI reference isochrones at `log_age = 9.0`
(`linear`) gives solar RMS residuals of 0.0016 (`log_teff`), 0.0193 (`log_l`),
and 0.0255 (`log_g`) over EEP 1–808, and median full-range residuals of 0.0025
(`log_teff`) and 0.016 (`log_l`) over EEP 1–1409. Outputs are written to
`processed/parsec/rosenfield2016/Z<z>_Y<y>/` (recalibrated),
`processed/parsec/rosenfield2016_native/Z<z>_Y<y>/` (raw rows),
`jam/model_grid/parsec_v1.2s_r16_bln/`, and `jam/model_grid/parsec_v1.2s_r16/`.

PARSEC tracks do not print surface gravity, so every berliner PARSEC product
adds `log_g = log10(G * M / R^2)` from `RSTAR` (v2.0) or `LOG_R` (v1.2s) and
the current mass; the raw R16 MATCH files already carry `logg` and are kept as
released.

## MIST

MIST tracks are read directly from `.track.eep` files (or tar/txz archives)
through `load_mist_tracks`; the same loader reads the packed jam `.npz`
products. `validate_mist_track` checks the EEP anchors declared in the header
against the physical events detected in the data.

The official MIST EEP resampling is kept unchanged when packing jam tracks,
so the MIST specs stay native (`mist_v1.2`, `mist_v2.5`, no `_bln` suffix):
`save_mist_tracks_jam` streams one `_EEPS.txz` archive, stores the canonical
columns with per-track row counts (`n_pts`), composition metadata (`alpha_feh`
in `Track.meta` and in the manifest axes), and the EEP provenance fields
(`spec`, `eep_status="native"`, `eep_origin="native_mist_header_anchors"`),
and `build_track_jam.py` builds every v1.2 and v2.5 composition into
`jam/model_grid/mist_v1.2/` and `jam/model_grid/mist_v2.5/` and writes
`manifest.json` next to the `.npz` files. Use `--keys` for a pilot subset and
`--overwrite` to rebuild existing files; `--n-jobs auto` sizes a joblib
worker pool from the idle CPUs. `verify_track_jam.py` accepts
`--interpolation pchip` (default) or `linear` and the same `--n-jobs auto`
option.

## Verification

Stored output tracks are checked for:

- EEP values `1..808` present (COLIBRI tracks in the Rosenfield2016 grid
  extend to `1..1409`);
- all finite values;
- monotonically increasing `AGE` and `MASS`.

## Remaining decisions

- whether the `RGBTip -> ZACHeB` linear bridge is acceptable or should be
  replaced by a physical interpolation;
- whether the HB age offset convention should be documented as a berliner
  convention or revisited;
- whether the tiny `M_TRGB` overshoot should be clamped or the track flagged;
- whether VLMS should receive a simplified EEP sequence;
- whether to download and process the full metallicity set.
