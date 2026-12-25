# Model data inventory

berliner keeps large model products outside the package in a configurable data
root, maintained as the `berliner-data` repository. Upstream archives are kept
under `raw/`, and normalized loader-ready products live under `jam/`.

The data root is resolved by `berliner.data.data_root` in this order:

1. an explicit `root` argument;
2. the `BERLINER_DATA_DIR` environment variable;
3. `[data] root` in `~/.config/berliner/config.toml`;
4. `$XDG_DATA_HOME/berliner`.

Path helpers `raw_path`, `jam_path`, `ybc_jam_path`, `mist_bc_jam_path`, and
`mist_tracks_jam_path` construct paths below those two levels.

## Repository layout

```text
raw/          immutable upstream archives, one README per model/version
jam/          normalized loader-ready products (bc/, tracks/)
manifests/    machine-readable provenance and download manifests
checksums/    SHA-256 checksum lists
scripts/      reproducible data-pipeline scripts
```

## Stellar evolution grids

| Model | Version | Raw data under `raw/` | Status in berliner |
| --- | --- | --- | --- |
| MIST | v1.2 | 30 EEP track archives (15 `[Fe/H]` x 2 `v/vcrit`); theoretical and synthetic-photometry isochrones | tracks packed to jam, EEP specs, and isochrone synthesis supported; native rotation axis not yet exposed |
| MIST | v2.5 | 168 EEP track archives (17 `[Fe/H]` x 5 `[alpha/Fe]` x 2 `v/vcrit`); theoretical and synthetic-photometry isochrones | tracks packed to jam, EEP specs, and isochrone synthesis supported; native `[alpha/Fe]` and `v/vcrit` axes not yet exposed |
| PARSEC | v1.2s | 15 track archives; 15 official CMD isochrones | tracks, EEP specs, and HB stitching supported |
| PARSEC | v2.0 | 13 track archives (7 rotations per `Z`) plus VLMS; 19 official CMD isochrones | tracks, EEP specs, and HB stitching supported; full metallicity sweep pending |
| Dartmouth (DSEP) | v2008, v2018 | isochrones and HB-AGB tracks | archived; adapter not implemented |
| BaSTI | v2 | isochrones and tracks | archived; adapter not implemented |
| BHAC15 | 2015 | tracks+structure and isochrone tables | archived; adapter not implemented |
| LACHESIS (reference) | 0.0.10 | 8 HDF5 grids | reference and cross-validation only |
| YaPSI | 2017 | not downloaded (source unavailable on 2026-12-24) | pending |

See {doc}`development/data-pipeline` for the PARSEC/MIST EEP processing
pipeline.

## Stellar tracks

Official MIST EEP tracks are packed unchanged into compressed jam `.npz`
files under `jam/tracks/mist/`:

```text
jam/tracks/mist/v1.2/<feh>_<afe>_<vvcrit>.npz   # 30 files: 15 [Fe/H] x 2 v/vcrit
jam/tracks/mist/v2.5/<feh>_<afe>_<vvcrit>.npz   # 168 files: 17 [Fe/H] x 5 [alpha/Fe] x 2 v/vcrit
jam/tracks/mist/v<version>/manifest.json
```

The official MIST EEP resampling is not redone: each file stores the canonical
columns (`eep`, `age`, `mass`, `log_l`, `log_teff`, `log_g`, `log_r`, ...),
per-track row counts, sorted `initial_mass`, and the header composition
metadata (`y`, `z`, `feh`, `afe`, `vvcrit`) under schema
`berliner.tracks.mist.v1`. Track lengths follow the official EEP coverage
(for example 808 EEPs for high-mass tracks and 1721 for low-mass tracks up to
WD cooling), so columns are padded with `NaN` along the EEP axis and `n_pts`
records the valid length of each track.

Load one composition and synthesize an isochrone:

```python
from berliner.data import mist_tracks_jam_path
from berliner.isochrones import load_mist_tracks, synthesize_isochrone

tracks = load_mist_tracks(
    mist_tracks_jam_path("2.5", "feh_p000_afe_p0_vvcrit0.4", root=root)
)
iso = synthesize_isochrone(tracks, log_age=9.0)
```

`manifest.json` lists every jam file with track count, column names, row-count
range, composition, and raw archive provenance. Pack or update the files from
`raw/` with:

```bash
PYTHONPATH=../berliner/src python scripts/build_track_jam.py --root .
```

## Bolometric corrections

Bolometric-correction tables are converted into compressed jam `.npz` grids
for the `berliner.observables.bc` loaders. Two families are available:

| Family | Release | Jam path | Coverage |
| --- | --- | --- | --- |
| YBC (Chen et al. 2019) | `20211014` | `jam/bc/ybc/20211014/<filter_set>.npz` | 128 filter sets; 68 non-rotating tables per filter |
| YBC (upstream git snapshot) | `20260309` | `jam/bc/ybc/20260309/<filter_set>.npz` | 150 filter sets; same 68-table default list |
| MIST BC | `v1.2` | `jam/bc/mist/v1.2/<filter_set>.npz` | 24 filter archives; 18 `[Fe/H]` nodes (16 for `WFIRST`), no alpha axis |
| MIST BC | `v2.5` | `jam/bc/mist/v2.5/<filter_set>.npz` | 28 filter archives; 15 `[Fe/H]` x 5 `[alpha/Fe]` nodes |

YBC jam products use the non-rotating `YBC/` tables only; the rotating
`rYBC/` and limb-darkening `iYBC/` archives are not part of this pipeline.
Each filter combines the Phoenix/ATLAS9/COMARCS/WM-basic/PoWR/Koester tables
with the official library-selection weights and `Av = 0, 0.5, 1, 2, 5, 10,
20` nodes. The `20260309` release is the upstream `YBC_tables` git snapshot
(last commit 2026-03-09; tables updated 2026-02-02). It adds 23 filter sets
(for example `Roman2024`, `lsstR1.9`, `lsstDP0`, `jpas`, `unions`, and
narrow-band JWST configurations), drops `flux`, and keeps the same table
files for shared filters; the 11 extra Tlusty tables per filter are not wired
into the loader yet.

MIST BC grids use the native columns `Teff`/`log Teff`, `logg`, `[Fe/H]`,
`[alpha/Fe]`, `Av`, and `Rv` (`Rv = 3.1` only):

- v1.2: 70 `log Teff` x 26 `log g` x 13 `Av` nodes, 5 metadata columns;
- v2.5: 41 `log Teff` x 22 `log g` x 13 `Av` nodes, 6 metadata columns;
- both versions store one value per filter along the trailing axis.

Available MIST filter systems:

```text
v1.2: CFHTugriz, DECam, GALEX, HSC, HST_ACSHR, HST_ACSWF, HST_WFC3,
      HST_WFPC2, IPHAS, JWST, LSST, PanSTARRS, SDSSugriz, SkyMapper,
      SPITZER, SPLUS, Swift, UBVRIplus, UKIDSS, UVIT, VISTA, WashDDOuvby,
      WFIRST, WISE
v2.5: CFHTugriz, DECam, Euclid, GALEX, HSC, HST_ACS_HRC, HST_ACS_SBC,
      HST_ACS_WFC, HST_WFC3, HST_WFPC2, IPHAS, JWST, LSST, NIRISS,
      PanSTARRS, RoboAO, Roman, SDSSugriz, SkyMapper, SPITZER, SPLUS,
      Swift, UBVRIplus, UKIDSS, UVIT, VISTA, WashDDOuvby, WISE
```

YBC filter systems are listed in `raw/ybc/tables/YBC/filters.list` (128) and
`raw/ybc/YBC_tables/YBC/filters.list` (150).

## Using BC jam products

```python
from berliner.data import mist_bc_jam_path, ybc_jam_path
from berliner.observables.bc import load_mist_bc, load_ybc_jam

root = "/path/to/berliner-data"

ybc = load_ybc_jam(ybc_jam_path("CSST", root=root))
ybc_new = load_ybc_jam(
    ybc_jam_path("Roman2024", release="20260309", root=root)
)
mist = load_mist_bc("2.5", "LSST", root=root)

bc_ybc = ybc.bc(5772.0, 4.44, 0.0, 0.0)
bc_mist = mist.bc(5772.0, 4.44, 0.0, 0.0, afe=0.0)
```

Both interpolators return arrays with shape `query_shape + (n_filters,)`; the
band names are available in `filter_names`. See {doc}`concepts/observables`
for the BC contract and {doc}`api/observables` for the full API.

To run the single-star forward model on real tracks and jam BC data:

```python
from berliner.isochrones import load_parsec_tracks
from berliner.observables import forward_star, load_photometric_system

tracks = load_parsec_tracks(
    "../MIST/docker/parsec_eep_v2.0/Z0.014_Y0.273/"
    "VAR_ROT0.00_SH_Z0.014_Y0.273.fits"
)
csst = load_photometric_system("CSST", source="ybc", root=root)
obs = forward_star(
    age=4.57e9,
    initial_mass=1.0,
    metallicity=0.014,
    metallicity_kind="z",
    tracks=tracks,
    photometry=csst,
    bands=("g", "r", "i"),
)
print(obs.eep, obs.teff, obs.magnitudes["g"])
```

## Building and provenance

Convert raw BC archives into jam products with the pipeline script:

```bash
PYTHONPATH=../berliner/src python scripts/build_bc_jam.py --root .
PYTHONPATH=../berliner/src python scripts/build_bc_jam.py --root . \
  --kind ybc --ybc-raw-root raw/ybc/YBC_tables --ybc-release 20260309
```

Source URLs, archive sizes, and SHA-256 checksums are tracked in
`manifests/` and `checksums/` inside `berliner-data`, alongside per-folder
README files for the raw archives.
