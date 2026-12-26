# Stellar evolution grids

## Inventory

| Model | Version | Raw data under `raw/` | Status in berliner |
| --- | --- | --- | --- |
| MIST | v1.2 | 30 EEP track archives (15 `[Fe/H]` x 2 `v/vcrit`); theoretical and synthetic-photometry isochrones | tracks packed to jam, EEP specs, and isochrone synthesis supported; native rotation axis not yet exposed |
| MIST | v2.5 | 168 EEP track archives (17 `[Fe/H]` x 5 `[alpha/Fe]` x 2 `v/vcrit`); theoretical and synthetic-photometry isochrones | tracks packed to jam, EEP specs, and isochrone synthesis supported; native `[alpha/Fe]` and `v/vcrit` axes not yet exposed |
| PARSEC | v1.2s | 15 track archives; 15 official CMD isochrones | tracks packed to jam, EEP specs, and HB stitching supported |
| PARSEC | v2.0 | 13 track archives (7 rotations at solar `Z`) plus VLMS; 19 official CMD isochrones | all 13 `Z` packed to jam, EEP specs, and HB stitching supported |
| PARSEC + COLIBRI | v1.2s + PR16 | 15 MATCH track archives (Rosenfield et al. 2016) and COLIBRI reference isochrones | raw rows packed to jam as `parsec_v1.2s_r16` (`eep = 1..N`) and recalibrated onto berliner EEPs as `parsec_v1.2s_r16_bln`; COLIBRI TP-AGB extends to `PostAGB = 1409` |
| Dartmouth (DSEP) | v2008, v2018 | isochrones and HB-AGB tracks | archived; adapter not implemented |
| BaSTI | v2 | isochrones and tracks | archived; adapter not implemented |
| BHAC15 | 2015 | tracks+structure and isochrone tables | archived; adapter not implemented |
| LACHESIS (reference) | 0.0.10 | 8 HDF5 grids | reference and cross-validation only |
| YaPSI | 2017 | not downloaded (source unavailable on 2026-12-24) | pending |

### Sources and references

| Model / version | Source and download | Reference |
| --- | --- | --- |
| MIST v1.2 | [model grid page](https://mist.science/model_grids.html); [EEP track tarballs](https://mist.science/data/tarballs_v1.2/) (`MIST_v1.2_<feh>_<afe>_<vvcrit>_EEPS.txz`); theoretical and synthetic isochrone tarballs in the same archive folder | Choi et al. (2016), ApJ, 823, 102; Dotter (2016), ApJS, 222, 8 |
| MIST v2.5 | [model grid page](https://mist.science/model_grids.html); [EEP track tarballs](https://mist.science/data/tarballs_v2.5/eeps/); [synthetic isochrones](https://mist.science/data/tarballs_v2.5/isos/); rerun inputs: [Zenodo 15213406](https://zenodo.org/records/15213406) (MESA r11701) and [Zenodo 15232687](https://zenodo.org/records/15232687) (workdirs) | Dotter et al. (2026), ApJS, 283, 64; Choi et al. (2016), ApJ, 823, 102 |
| PARSEC v1.2s | [track database](https://stev.oapd.inaf.it/PARSEC/tracks_v12s.html); [track archives](https://stev.oapd.inaf.it/PARSEC/Database/PARSECv1.2/) (`Z<Z>Y<Y>.zip`); isochrones via [CMD 3.9](https://stev.oapd.inaf.it/cgi-bin/cmd) | Bressan et al. (2012), MNRAS, 427, 127; Marigo et al. (2017), ApJ, 835, 77 |
| PARSEC v2.0 | [track database](https://stev.oapd.inaf.it/PARSEC/tracks_v2_rot.html); [rotation archives](https://stev.oapd.inaf.it/PARSEC/Database/PARSECv2.0_ROT_2025/) (`ALL_ROT_Z<Z>_Y<Y>.zip`); isochrones via [CMD 3.9](https://stev.oapd.inaf.it/cgi-bin/cmd) | Nguyen et al. (2022), A&A, 665, A126; Nguyen et al. (2025), A&A, 701, A258 |
| PARSEC v1.2s + COLIBRI PR16 | [padova_tracks](https://github.com/philrosenfield/padova_tracks) release v2.0 ([Zenodo 61584](https://doi.org/10.5281/zenodo.61584)); reference isochrones via [CMD 3.9](https://stev.oapd.inaf.it/cgi-bin/cmd) with `track_colibri=parsec_CAF09_v1.2S_NOV13` | Rosenfield et al. (2016), ApJ, 822, 73; Marigo et al. (2013), MNRAS, 434, 488 |
| Dartmouth (DSEP) | [grid page](https://rcweb.dartmouth.edu/stellar/grid.html); [legacy 2008 grid page](https://rcweb.dartmouth.edu/stellar/grid_old.html) | Dotter et al. (2008), ApJS, 178, 89 |
| BaSTI v2 | [isochrone interface](http://basti-iac.oa-abruzzo.inaf.it/isocs.html); [track interface](http://basti-iac.oa-abruzzo.inaf.it/tracks.html) | Hidalgo et al. (2018), ApJ, 856, 125; Pietrinferni et al. (2021), ApJ, 908, 102; Pietrinferni et al. (2024), MNRAS, 527, 2065 |
| BHAC15 | [BHAC15 directory](https://perso.ens-lyon.fr/isabelle.baraffe/BHAC15dir/) | Baraffe et al. (2015), A&A, 577, A42 |
| LACHESIS (reference) | [GitHub repository](https://github.com/jvines/LACHESIS); `lachesis-grids==0.0.10` on PyPI | Vines & Ware (2026), A&A, 715, A434 |
| YaPSI | [official site](http://www.astro.yale.edu/yapsi/) (unavailable on 2026-12-24; only the LACHESIS reference cube is local) | Spada et al. (2017), ApJ, 838, 161 |

Exact per-file URLs, sizes, and SHA-256 checksums for every archive are
recorded in the `README.md` under each `raw/<model>/<version>/` folder and in
`manifests/*.json`.

### Model-specific raw layout

- **MIST v1.2 / v2.5**: `raw/mist/v<version>/tracks/*_EEPS.txz` hold the
  official EEP-resampled tracks; `isochrones/theoretical/` and
  `isochrones/synthetic_photometry/` hold official isochrones; `bc/` holds
  bolometric-correction archives (see {doc}`bc`). MIST v2.5 rerun inputs are
  archived under `raw/mist/v2.5/mesa/`, `workdirs/`, and `rerun/` with
  provenance in `manifests/mist_rerun_manifest.json`.
- **PARSEC v1.2s**: `raw/parsec/v1.2s/tracks/` (`.DAT`/`.HB.DAT` archives) and
  `raw/parsec/v1.2s/isochrones/` (official CMD isochrones).
- **PARSEC v2.0**: `raw/parsec/v2.0/tracks/` (`ALL_ROT_*` archives with one
  directory per rotation) and `raw/parsec/v2.0/isochrones/`. Processed EEP
  FITS products live under `processed/parsec/v2.0/Z<z>_Y<y>/` as described in
  {doc}`../development/data-pipeline`.
- **PARSEC v1.2s + COLIBRI PR16**: `raw/parsec/rosenfield2016/` holds
  `releasev2.tar.gz`, the 15 per-metallicity `extracted/Z<Z>Y<Y>.tar.gz`
  archives, an unpacked `solar/` copy, and `isochrones/` with COLIBRI
  reference isochrones.

EEP definitions map one-to-one onto the jam directories
(`jam/model_grid/<eep_spec>/`). The `_bln` suffix marks definitions berliner
itself derives or recalibrates: `parsec_v1.2s_bln`, `parsec_v2.0_bln`, and
`parsec_v1.2s_r16_bln`. Grids whose released EEP rows are kept unchanged keep
their native names: `mist_v1.2`, `mist_v2.5`, and `parsec_v1.2s_r16` (the raw
Rosenfield et al. 2016 MATCH rows, listed in the inventory as
`parsec_v1.2s_r16_bln` for the recalibrated companion). The corresponding
module constants are `MIST_V12_SPEC`, `MIST_V25_SPEC`, `PARSEC_V12S_SPEC`,
`PARSEC_V20_SPEC`, `PARSEC_V12S_R16_SPEC`, and `PARSEC_V12S_R16_NATIVE_SPEC`;
see {doc}`../concepts/eep-coordinates` for the anchor definitions and spacing
metrics.

## Track jam products

Track jam products live under `jam/model_grid/<eep_spec>/`, keyed by the
berliner canonical EEP spec.

```{figure} ../_static/mist-tracks-grid.png
:alt: MIST v2.5 native grid coverage and example tracks with an isochrone
:width: 100%

Left: MIST v2.5 native grid coverage (17 `[Fe/H]` x 5 `[alpha/Fe]` x 2
`v/vcrit`, 168 archives; the two missing `[alpha/Fe]=+0.6` cells are marked
with crosses). Right: a few solar-composition MIST v2.5 tracks from jam and
the `eep_contour` isochrone at `log age = 9` restricted to EEP 1–808.
```

Official MIST EEP tracks are packed unchanged into compressed jam `.npz`
files under `jam/model_grid/`:

```text
jam/model_grid/mist_v1.2/<feh>_<afe>_<vvcrit>.npz   # 30 files: 15 [Fe/H] x 2 v/vcrit
jam/model_grid/mist_v2.5/<feh>_<afe>_<vvcrit>.npz   # 168 files: 17 [Fe/H] x 5 [alpha/Fe] x 2 v/vcrit
jam/model_grid/mist_v<version>/manifest.json
```

The official MIST EEP resampling is not redone, so the MIST spec names carry
no `_bln` suffix. Each file has schema `berliner.tracks.mist.v1` and stores:

- `schema_version`: `"berliner.tracks.mist.v1"`;
- `initial_mass`: sorted initial masses of the tracks in the archive
  (196 tracks per v1.2 file, 155–171 per v2.5 file);
- `n_pts`: valid row count of each track;
- `column_names` and a padded 3D `columns` array with the canonical columns
  `eep`, `age`, `mass`, `log_l`, `log_teff`, `log_g`, `log_r`, `log_tc`,
  `log_rhoc`, `center_h1`, `center_he4`, `he_core_mass`, `c_core_mass`,
  `o_core_mass`, `log_lh`, `log_lhe`, and `phase`;
- `meta_json`: model, version, native EEP spec (`spec`, e.g. `mist_v2.5`),
  origin (`eep_status="native"`,
  `eep_origin="native_mist_header_anchors"`), and header composition
  (`y`, `z`, `feh`, `alpha_feh`, `vvcrit`). File names keep the upstream
  `afe` tag (for example `feh_p000_afe_p0_vvcrit0.4.npz`), while the manifest
  and `Track.meta` use `alpha_feh`.

Track lengths follow the official EEP coverage (`202–1710` EEPs in v1.2 and
`202–1721` in v2.5, up to WD cooling for low-mass tracks), so columns are
padded with `NaN` along the EEP axis and `n_pts` records the valid length of
each track. The complete jam track set is 30 + 168 files (3.8 GiB).

Load one composition and synthesize an isochrone:

```python
from berliner.data import mist_tracks_jam_path
from berliner.isochrones import load_mist_tracks, synthesize_isochrone

tracks = load_mist_tracks(
    mist_tracks_jam_path("2.5", "feh_p000_afe_p0_vvcrit0.4", root=root)
)
iso = synthesize_isochrone(tracks, log_age=9.0)
```

`load_mist_tracks` also accepts `.track.eep` files, directories, and raw
`.txz` archives. Pass `extra_columns=(...)` to keep additional raw columns when
present, and `validate=True` when loading raw `.track.eep` text to run the
physical anchor validation.

`manifest.json` (schema `berliner.tracks.jam.manifest.v1`) lists every jam
file with track count, column names, row-count range, composition, raw file
path, raw size, and raw SHA-256; it also records `eep_spec`,
`eep_status="native"`, and `eep_origin`. Pack or update the files from
`raw/` with:

```bash
PYTHONPATH=../berliner/src python scripts/build_track_jam.py --root . --n-jobs auto
PYTHONPATH=../berliner/src python scripts/verify_track_jam.py --root . \
  --interpolation pchip --n-jobs auto
```

The build script skips existing files unless `--overwrite` is passed and
supports `--keys` for a pilot subset. Both scripts use joblib to process
archives in parallel, with `--n-jobs auto` sizing the pool from the currently
idle CPUs. The verification script checks the manifest, reloads every jam file,
and runs the track-to-isochrone chain for the requested ages, synthesis
methods, and interpolation (`pchip` by default, `linear` as fallback).

## PARSEC tracks

PARSEC jam products pack the repaired EEP tracks for each metallicity into one
`.npz` file per `Z` (schema `berliner.tracks.parsec.grid.v1`), keyed by the
canonical EEP spec:

```text
jam/model_grid/parsec_v1.2s_bln/Z<z>_Y<y>.npz        # 15 files
jam/model_grid/parsec_v2.0_bln/Z<z>_Y<y>.npz         # 13 files
jam/model_grid/parsec_v1.2s_r16_bln/Z<z>_Y<y>.npz    # 15 files (recalibrated R16)
jam/model_grid/parsec_v1.2s_r16/Z<z>_Y<y>.npz        # 15 files (raw R16 MATCH rows)
```

Each archive stores the EEP-resampled tracks grouped by rotation, keeps VLMS
tracks in a separate `vlms_` group, and carries `meta_json` with model,
version, `eep_spec`, `eep_status`, `eep_origin`, coverage, repair report, and
validation summary. The raw R16 grid (`parsec_v1.2s_r16`) additionally stores
the 600-row HB tracks in an `hb_` group. The accompanying `manifest.json`
(schema `berliner.tracks.parsec.manifest.v1`) records `eep_spec`,
`eep_status`, `eep_origin`, the `z` and `rotation` axes, and per-file track
counts, SHA-256, and size.

The same repair call writes canonical EEP FITS products and a
`repair_report.json` under `processed/parsec/<version>/Z<z>_Y<y>/`:

```python
from berliner.isochrones import load_parsec_tracks

tracks = load_parsec_tracks(
    "/path/to/processed/parsec/v2.0/Z0.014_Y0.273/"
    "VAR_ROT0.00_SH_Z0.014_Y0.273.fits"
)
```

Each FITS file stores `INITIAL_MASS`, `EEP`, and the original track columns,
with `MODEL`, `Z`, `Y`, `ROT`, `EEDEF`, and `EEMETRIC` in the header. The
loader returns a mass-sorted tuple of `Track` objects whose `meta` includes
`model`, `z`, `y`, `rotation`, `EEDEF`, `EEMETRIC`, and `source`.

Rebuild the PARSEC jam products from `raw/` with:

```bash
PYTHONPATH=../berliner/src python scripts/repair_parsec_grids.py --root . \
  --versions v2.0,v1.2s,rosenfield2016 --n-jobs auto
```

PARSEC v2.0 rotation grids stitch low-mass TAB tracks to a non-rotating ZAHB
HB grid (`M_TRGB` interpolation) before resampling to MIST-style EEP anchors;
VLMS tracks stay in a separate group. PARSEC v1.2s uses a degraded spacing
metric because its tracks lack `LOG_TC`/`LOG_RHC`.

Rosenfield et al. (2016) `padova_tracks` v2.0 supplies PARSEC v1.2s tracks
spliced with COLIBRI TP-AGB tracks in a six-column MATCH format
(`logAge`, `Mass`, `logTe`, `Mbol`, `logg`, `C/O`). Two grids coexist:
`parsec_v1.2s_r16` keeps the released rows unchanged with `eep` equal to the
1-based row number (`1..N`), the 600-row HB tracks in a separate `hb_` group,
and 600-row VLMS tracks in `vlms_`. `parsec_v1.2s_r16_bln` is berliner's
recalibration: low-mass TAB tracks are stitched to the PARSEC v1.2s HB grid and
end at `TPAGB = 808`; 1730-row massive tracks end at `TPAGB = 808`; 1930-row
intermediate-mass tracks map their COLIBRI TP-AGB rows onto
`TPAGB = 808 -> PostAGB = 1409` (601 EEP steps); 600-row VLMS tracks stay
separate. `PostAGB = 1409` is anchored on the MIST v2.5 EEP scale, where the
R16 final state matches EEP 1409 for all 24 common masses 1.95–6.0 Msun near
solar metallicity.

See {doc}`../development/data-pipeline` for the stitching, recalibration, and
verification rules.

## Track container

`load_mist_tracks` and `load_parsec_tracks` return a tuple of `Track` objects
sorted by initial mass. `Track` subclasses `astropy.table.Table`: columns are
accessed as `track["age"]` or `track.columns["age"]`, and `track.meta` stores
`initial_mass`, model/version, native composition keys and provenance.
`Track.initial_mass` is a convenience property for `track.meta["initial_mass"]`.
