# Data root and repository layout

berliner keeps large model products outside the package in a configurable data
root, maintained as the `berliner-data` repository. Upstream archives are kept
under `raw/`, normalized loader-ready products live under `jam/`, and
provenance material lives under `manifests/` and `checksums/`.

```{figure} ../_static/data-flow.png
:alt: raw archives to jam products to berliner loaders
:width: 90%

The offline data flow: immutable `raw/` archives are converted by pipeline
scripts into `jam/` products that the package loaders consume.
```

## Resolving the data root

The data root is resolved by `berliner.data.data_root` in this order:

1. an explicit `root` argument;
2. the `BERLINER_DATA_DIR` environment variable;
3. `[data] root` in `~/.config/berliner/config.toml`;
4. `$XDG_DATA_HOME/berliner`.

The cache root follows the same pattern with `BERLINER_CACHE_DIR`,
`[cache] dir`, and `$XDG_CACHE_HOME/berliner` through
`berliner.data.cache_root`.

## Path helpers

`berliner.data` exposes path constructors instead of hard-coded locations:

| Helper | Returns |
| --- | --- |
| `data_root(root=None)` | configured data root |
| `cache_root(cache_dir=None)` | configured cache root |
| `raw_path(*parts, root=None)` | `<data_root>/raw/...` |
| `jam_path(*parts, root=None)` | `<data_root>/jam/...` |
| `ybc_jam_path(filter_set, release=..., root=None)` | `jam/bc/ybc/<release>/<filter_set>.npz` |
| `mist_bc_jam_path(version, filter_set, root=None)` | `jam/bc/mist/v<version>/<filter_set>.npz` |
| `model_grid_jam_path(spec, *parts, root=None)` | `jam/model_grid/<spec>/...` |
| `mist_tracks_jam_path(version, name, root=None)` | `jam/model_grid/mist_v<version>/<name>.npz` |

```python
from berliner.data import mist_tracks_jam_path, raw_path

root = "/path/to/berliner-data"
archive = raw_path(
    "mist",
    "v2.5",
    "tracks",
    "MIST_v2.5_feh_p000_afe_p0_vvcrit0.4_EEPS.txz",
    root=root,
)
track_file = mist_tracks_jam_path(
    "2.5", "feh_p000_afe_p0_vvcrit0.4", root=root
)
```

## Repository layout

```text
raw/          immutable upstream archives, one README per model/version
jam/          normalized loader-ready products (bc/, model_grid/)
manifests/    machine-readable provenance and download manifests
checksums/    SHA-256 checksum lists
scripts/      reproducible data-pipeline scripts
logs/         download logs
figures/      figure source folders fig-<slug>/
manuscript/   paper draft and task status
```

- `raw/` is never modified by berliner code. Each model/version folder has a
  README with exact source URLs, archive sizes, SHA-256 and download status.
- `jam/` is produced only by scripts under `scripts/`; it contains `jam/bc/`
  (see {doc}`bc`) and `jam/model_grid/<eep_spec>/` (see {doc}`tracks`).
- `manifests/` stores JSON records: `download_manifest.json` plus per-model
  manifests such as `mist_bc_manifest.json`, `mist_rerun_manifest.json`,
  `ybc_manifest.json`, `parsec_isochrones_manifest.json`,
  `dartmouth_manifest.json`, `basti_manifest.json`,
  `bhac15_manifest.json`, `lachesis_grids_manifest.json`, and
  `yapsi_manifest.json`. Records carry `updated_at`, source page, and
  per-target URL/path/size/checksum/status fields.
- `checksums/` holds SHA-256 lists: the aggregate `SHA256SUMS` for raw
  archives plus per-source files such as `MIST_BC_SHA256SUMS`,
  `PARSEC_ISOCHRONES_SHA256SUMS`, `YBC_SHA256SUMS`, `BASTI_SHA256SUMS`,
  `DARTMOUTH_SHA256SUMS`, `BHAC15_SHA256SUMS`, and
  `LACHESIS_GRIDS_SHA256SUMS`.
- `scripts/` contains the acquisition and build scripts described in
  {doc}`provenance`.

## Raw sources and references

Source pages, download locations, and reference publications for the stellar
model grids are collected in {doc}`tracks`, and the bolometric-correction
sources are in {doc}`bc`. Every `raw/` folder also carries a `README.md` with
the exact per-file source URL, size, SHA-256, and download status (for example
`raw/mist/v2.5/bc/README.md`).

## Online download path

The offline data root is complemented by `berliner.download`, an independent
online module for PARSEC CMD isochrones and MIST isochrone/track downloads.
It returns Astropy `Table` objects and raises `WebDownloadError` on network or
parsing failures; it is not coupled to the offline adapter or isochrone
stages. See {doc}`../api/download` for the function signatures and
{doc}`../development/architecture` for the layering rules.
