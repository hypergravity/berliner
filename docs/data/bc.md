# Bolometric corrections

Bolometric-correction tables are converted into compressed jam `.npz` grids
for the `berliner.observables.bc` loaders. Two families are available:

| Family | Release | Jam path | Coverage |
| --- | --- | --- | --- |
| YBC (Chen et al. 2019) | `20211014` | `jam/bc/ybc/20211014/<filter_set>.npz` | 128 filter sets; 68 non-rotating tables per filter |
| YBC (upstream git snapshot) | `20260309` | `jam/bc/ybc/20260309/<filter_set>.npz` | 150 filter sets; same 68-table default list |
| MIST BC | `v1.2` | `jam/bc/mist/v1.2/<filter_set>.npz` | 24 filter archives; 18 `[Fe/H]` nodes (16 for `WFIRST`), no alpha axis |
| MIST BC | `v2.5` | `jam/bc/mist/v2.5/<filter_set>.npz` | 28 filter archives; 15 `[Fe/H]` x 5 `[alpha/Fe]` nodes |

```{figure} ../_static/bc-mist-lsst.png
:alt: MIST BC v2.5 LSST bolometric corrections and extinction effect
:width: 100%

Left: bolometric corrections of the six LSST bands from the MIST v2.5 jam
grid at `log g = 4.4`, `[Fe/H] = 0`, `[alpha/Fe] = 0`, `Av = 0`. Right:
extinction reddens the synthetic colours; shown are `BC_g - BC_r` and
`BC_r - BC_i` at `Av = 0` (blue) and `Av = 1` (red).
```

## Sources and references

| Data | Source and download | Reference |
| --- | --- | --- |
| YBC `20211014` | [YBC page](https://sec.center/YBC/bc_page.php); [archive](https://sec.center/YBC/downloads/ybc_tables_20211014.tar.gz) | Chen et al. (2019), A&A, 632, A105 |
| YBC `20260309` | [YBC_tables repository](https://gitlab.com/parsec-group/public_repos/YBC_tables) (git snapshot) | Chen et al. (2019), A&A, 632, A105 |
| MIST BC v1.2 | [MIST model grids](https://mist.science/model_grids.html); [archive folder](https://mist.science/BC_tables/v1/) (`<filter>.txz`) | Choi et al. (2016), ApJ, 823, 102 |
| MIST BC v2.5 | [MIST model grids](https://mist.science/model_grids.html); [archive folder](https://mist.science/BC_tables/v2/) (`<filter>.txz`) | Dotter et al. (2026), ApJS, 283, 64; Choi et al. (2016), ApJ, 823, 102 |

Exact per-file URLs and SHA-256 checksums are recorded in the
`raw/mist/<version>/bc/README.md` files and in `manifests/mist_bc_manifest.json`.

## YBC tables

YBC jam products use the non-rotating `YBC/` tables only; the rotating
`rYBC/` and limb-darkening `iYBC/` archives are not part of this pipeline.
Each filter combines the Phoenix/ATLAS9/COMARCS/WM-basic/PoWR/Koester tables
with the official library-selection weights and `Av = 0, 0.5, 1, 2, 5, 10,
20` nodes.

The `20260309` release is the upstream `YBC_tables` git snapshot (last commit
2026-03-09; tables updated 2026-02-02). It adds 23 filter sets (for example
`Roman2024`, `lsstR1.9`, `lsstDP0`, `jpas`, `unions`, and narrow-band JWST
configurations), drops `flux`, and keeps the same table files for shared
filters. The 11 extra Tlusty tables per filter are not wired into the loader
yet.

Filter systems are listed in `raw/ybc/tables/YBC/filters.list` (128) and
`raw/ybc/YBC_tables/YBC/filters.list` (150). Each jam file stores patched
Teff/second-axis grids per library table plus the selection weights;
`load_ybc_jam` rebuilds the `YBCInterpolator` without reading FITS files.

## MIST BC tables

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

MIST v1.2 grids have no alpha axis (`alpha_feh` must be `0`); both versions
accept only `Rv = 3.1` and raise for other values.

## Using BC jam products

```python
import numpy as np

from berliner.data import mist_bc_jam_path, ybc_jam_path
from berliner.observables.bc import load_mist_bc, load_ybc_jam

root = "/path/to/berliner-data"

ybc = load_ybc_jam(ybc_jam_path("CSST", root=root))
ybc_new = load_ybc_jam(
    ybc_jam_path("Roman2024", release="20260309", root=root)
)
mist = load_mist_bc("2.5", "LSST", root=root)

log_teff = np.log10(5772.0)
bc_ybc = ybc.bc(log_teff, 4.44, 0.0, 0.0)
bc_mist = mist.bc(log_teff, 4.44, 0.0, 0.0, alpha_feh=0.0)
```

Both interpolators return arrays with shape `query_shape + (n_filters,)`; the
band names are available in `filter_names`. For the unified photometry layer,
`load_photometric_system` wraps either backend into a `PhotometricSystem`:

```python
from berliner.observables import load_photometric_system, list_bands

bands = list_bands("LSST", source="mist", version="2.5", root=root)
photometry = load_photometric_system(
    "CSST", source="ybc", root=root
)
```

See {doc}`../concepts/observables` for the BC and photometry contract and
{doc}`../api/observables` for the full API.

## Single-star forward model on jam data

```python
from berliner.isochrones import load_parsec_tracks
from berliner.observables import forward_star, load_photometric_system

tracks = load_parsec_tracks(
    "/path/to/processed/parsec/v2.0/Z0.014_Y0.273/"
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

`forward_star` uses shape-preserving PCHIP interpolation by default
(`interpolation="pchip"`); pass `interpolation="linear"` for the
piecewise-linear convention.

See {doc}`provenance` for how the jam BC products are built and verified.
