# Data pipeline: PARSEC and MIST EEP tracks

This page covers the stellar-evolution EEP pipeline. For the complete model
and bolometric-correction data inventory, see {doc}`../data/tracks` and
{doc}`../data/bc`.

## PARSEC v2.0 rotation grids

Source data (example, Z=0.014):

```text
docker/parsec/ALL_ROT_Z0.014_Y0.273/
  VAR_ROT0.00_SH_Z0.014_Y0.273/
  VAR_ROT0.30_SH_Z0.014_Y0.273/
  ...
```

Each rotation directory contains TAB tracks and a shared non-rotating HB file.
The rotation grid intentionally has no per-rotation `.TAB.HB`. Per the PARSEC
papers, rotation is switched off at the ZAHB and the horizontal branch uses
the non-rotating ZAHB grid.

`process_parsec_z_grid` performs:

1. parse rotation and metallicity from directory/file names;
2. read TAB tracks and build a non-rotating HB ZAHB grid (`ParsecHBGrid`);
3. for low-mass tracks (`M_TRGB` below the high-mass threshold), locate the
   RGB tip, take `M_TRGB`, interpolate an HB track from the ZAHB grid, offset
   HB ages to `TAB_end_age`, and stitch;
4. for high-mass tracks whose TAB already contains core helium burning,
   resample directly;
5. resample onto the MIST-style EEP anchors using `PARSEC_V20_SPEC`;
6. write one compact FITS binary table per rotation, plus a separate FITS file
   for VLMS tracks.

Outputs are written under `docker/parsec_eep_v2.0/Z0.014_Y0.273/`.

## Edge cases and current conventions

| Case | Handling |
| --- | --- |
| `M_TRGB` slightly above the HB ZAHB grid maximum | clamp within 0.05 Msun and emit a warning |
| VLMS 0.09–0.7 Msun, 22-column format, no `LOG_TC`/`LOG_RHC` | kept in separate `VLMS_*.fits`, not resampled to EEP |
| `RGBTip -> ZACHeB` | linear bridge (EEP 606–630) |
| HB age | `TAB_end_age + (HB_age - HB_age[0])` |
| Post-AGB / WD | not populated; PARSEC data stops at `TPAGB=808` |

## PARSEC v1.2s

PARSEC v1.2s uses `.DAT` and `.HB.DAT` files. `process_parsec_z_grid` supports
the older naming and uses `PARSEC_V12S_SPEC`, whose metric omits central
temperature and density when those columns are missing.

## MIST

MIST tracks are read directly from `.track.eep` files (or tar/txz archives)
through `load_mist_tracks`; the same loader reads the packed jam `.npz`
products. `validate_mist_track` checks the EEP anchors declared in the header
against the physical events detected in the data.

The official MIST EEP resampling is kept unchanged when packing jam tracks:
`save_mist_tracks_jam` streams one `_EEPS.txz` archive, stores the canonical
columns with per-track row counts (`n_pts`) and composition metadata
(`alpha_feh` in `Track.meta` and in the manifest axes), and
`build_track_jam.py` builds every v1.2 and v2.5 composition and writes
`manifest.json` next to the `.npz` files. Use `--keys` for a pilot subset and
`--overwrite` to rebuild existing files; `--n-jobs auto` sizes a joblib
worker pool from the idle CPUs. `verify_track_jam.py` accepts
`--interpolation pchip` (default) or `linear` and the same `--n-jobs auto`
option.

## Verification

Stored output tracks are checked for:

- EEP values `1..808` present;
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
