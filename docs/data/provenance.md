# Building and provenance

## Pipeline scripts

The `berliner-data/scripts/` directory contains the acquisition and build
scripts. They write into `raw/`, `jam/`, `manifests/`, and `checksums/`, and
are the only supported way to regenerate data products.

| Script | Purpose |
| --- | --- |
| `download_grid.py`, `download_parsec_isochrones.py`, `download_mist_bc.py`, `download_ybc.py` | primary model, isochrone, and BC downloads |
| `download_dartmouth.py`, `download_basti.py`, `download_bhac15.py`, `download_lachesis_grids.py` | additional model archive downloads |
| `build_bc_jam.py` | convert raw YBC and MIST BC archives into `jam/bc/` |
| `build_track_jam.py` | pack official MIST EEP tracks into `jam/model_grid/mist_v<version>/` |
| `verify_track_jam.py` | validate jam tracks and run the track-to-isochrone chain |
| `repair_parsec_grids.py`, `repair_parsec_grid.py` | repair PARSEC v1.2s, v2.0, and Rosenfield2016 grids into `processed/parsec/` and `jam/model_grid/parsec_*_bln/` plus the raw R16 grid `parsec_v1.2s_r16` |
| `make_doc_figures.py` | regenerate the static figures in the documentation |

## Download manifests and checksums

Raw acquisition is recorded at three levels:

- per-folder `README.md` files under `raw/` list every archive with its exact
  source URL, size, SHA-256, and download status;
- `manifests/*.json` store machine-readable records: `download_manifest.json`
  for the primary downloads plus per-model manifests for MIST BC, MIST rerun
  inputs, YBC, PARSEC isochrones, Dartmouth, BaSTI, BHAC15, LACHESIS grids,
  and YaPSI. Each record includes `updated_at`, source page, and per-target
  URL/path/size/checksum/status fields;
- `checksums/SHA256SUMS` lists raw archive checksums, and per-source files
  (`MIST_BC_SHA256SUMS`, `PARSEC_ISOCHRONES_SHA256SUMS`, `YBC_SHA256SUMS`,
  `BASTI_SHA256SUMS`, `DARTMOUTH_SHA256SUMS`, `BHAC15_SHA256SUMS`,
  `LACHESIS_GRIDS_SHA256SUMS`) separate the individual sources.

`raw/` is immutable: corrections or rebuilds go into `jam/` or into an
explicitly versioned raw folder, never by editing upstream archives in place.

## Jam product schemas

### Tracks

One MIST track jam file (`berliner.tracks.mist.v1`) stores:

| Field | Meaning |
| --- | --- |
| `schema_version` | `"berliner.tracks.mist.v1"` |
| `initial_mass` | sorted initial masses of the tracks |
| `n_pts` | valid row count of each track |
| `columns` | padded `(n_tracks, max_pts, n_columns)` float array |
| `column_names` | ordered canonical column names |
| `meta_json` | model, version, EEP spec (`spec`), `eep_status`, `eep_origin`, composition, schema |

The accompanying `manifest.json` (`berliner.tracks.jam.manifest.v1`) stores
the model/version, `eep_spec`, `eep_status`, `eep_origin`, native `axes`,
`column_names`, `n_files`, `n_raw_files`, `missing`, and one entry per file
with `file`, `n_tracks`, `n_columns`, `column_names`, `n_pts_min`, `n_pts_max`,
`composition`, `raw_file`, `raw_size_bytes`, and `raw_sha256`.

One PARSEC track jam file (`berliner.tracks.parsec.grid.v1`) stores
`meta_json` (model, version, `eep_spec`, `eep_status`, `eep_origin`,
`source_eep` when the EEP was recalibrated, provenance, coverage, repair
report, validation) plus flattened track arrays (`data`, `track_start`,
`track_n_pts`, `track_initial_mass`, `track_rotation`, `column_names`) and a
separate `vlms_` set of arrays for the very-low-mass tracks. The raw
Rosenfield2016 grid (`parsec_v1.2s_r16`) also carries an `hb_` group for the
600-row HB tracks. The accompanying manifest
(`berliner.tracks.parsec.manifest.v1`) records the `z` and `rotation` axes,
`eep_spec`, `eep_status`, `eep_origin`, and per-file `n_eep_tracks`,
`n_vlms_tracks`, `n_hb_tracks` (when present), `sha256`, and `size_bytes`.

### Bolometric corrections

MIST BC jam files (`schema_version = 1`) store `source`, `version`,
`filter_set`, `filter_names`, the explicit axes `log_teff`, `log_g`, `feh`,
`alpha_feh`, `av`, `rv`, and the `values` grid with the filter axis trailing.

YBC jam files (`schema_version = 1`) store `source`, `release`, `filter_set`,
`list_name`, `filter_names`, `av_nodes`, solar constants (`mbol_sun`,
`lum_sun`, `header_version`), per-table metadata (`table_meta`), and flattened
patch arrays (`axis_teff`, `axis_teff_offsets`, `axis_grid`,
`axis_grid_offsets`, `shape_teff`, `shape_grid`, `row_offsets`, `values`).

## Reproducing the builds

Convert raw BC archives into jam products:

```bash
PYTHONPATH=../berliner/src python scripts/build_bc_jam.py --root .
PYTHONPATH=../berliner/src python scripts/build_bc_jam.py --root . \
  --kind ybc --ybc-raw-root raw/ybc/YBC_tables --ybc-release 20260309
```

Pack and verify the MIST track grid:

```bash
PYTHONPATH=../berliner/src python scripts/build_track_jam.py --root .
PYTHONPATH=../berliner/src python scripts/verify_track_jam.py --root . \
  --versions 1.2,2.5 --log-ages 9.0 \
  --methods eep_contour,track --interpolation pchip --n-jobs auto
```

Both scripts parallelize per archive with joblib; `--n-jobs auto` sizes the
worker pool from the currently idle CPUs (`os.sched_getaffinity` minus the
1-minute load average). Both build scripts skip existing files; pass
`--overwrite` to rebuild and use `--keys` (tracks) for a pilot subset. Source
URLs, archive sizes, and SHA-256 checksums are tracked in `manifests/` and
`checksums/` alongside the per-folder README files.

Repair the PARSEC grids and write the canonical FITS and jam products:

```bash
PYTHONPATH=../berliner/src python scripts/repair_parsec_grids.py --root . \
  --versions v2.0,v1.2s,rosenfield2016 --n-jobs auto
```

The script writes repaired FITS files plus `repair_report.json` under
`processed/parsec/<version>/Z<z>_Y<y>/` and one jam `.npz` per metallicity
under `jam/model_grid/parsec_v1.2s_bln/`, `jam/model_grid/parsec_v2.0_bln/`,
and `jam/model_grid/parsec_v1.2s_r16_bln/`, each with its `manifest.json`.
The Rosenfield2016 input also produces the unchanged native-row grid
`jam/model_grid/parsec_v1.2s_r16/` (with `eep_status="native"`) and native
FITS products under `processed/parsec/rosenfield2016_native/Z<z>_Y<y>/`.

## Validation checks

- every MIST jam archive loads through `load_mist_tracks`, with sorted
  positive initial masses, sequential `eep = 1..n`, finite columns, and
  monotonic ages/current masses;
- `manifest.json` has no missing raw archives and matches the on-disk files;
- every jam archive synthesizes a finite, mass-sorted isochrone with
  `eep_contour` and `track` at the requested ages;
- MIST jam packing preserves official EEP values bit-for-bit (raw `.txz` vs
  jam regression gives zero column difference);
- PARSEC and Rosenfield2016 jam files match their manifest checksums, store
  `eep_spec` equal to the containing directory, and report zero repair errors
  (the raw R16 grid reports `eep_status="native"`);
- PARSEC repaired grids are compared against official PARSEC CMD isochrones
  and, for the Rosenfield2016 grid, against the CMD COLIBRI reference
  isochrones at `log_age = 9.0`;
- BC jam grids are regression-checked against raw tables (YBC random-point
  comparison and MIST BC grid-node comparison).
