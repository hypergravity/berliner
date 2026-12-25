# Quickstart

## Interpolate a regular grid

`berliner.interpolation` uses a uniform shape contract:

- `axes = (axis_0, ..., axis_{D-1})`, each a strictly increasing 1D array;
- `values.shape == (N_0, ..., N_{D-1}) + value_shape`;
- `points.shape == (..., D)`;
- output shape is `points.shape[:-1] + value_shape`.

```python
import numpy as np
from berliner.interpolation import NumbaRegularGridInterpolator

age = np.linspace(8.0, 10.0, 11)
feh = np.linspace(-2.0, 0.5, 6)
values = np.add.outer(age, feh)  # shape (11, 6)

interp = NumbaRegularGridInterpolator(
    (age, feh),
    values,
    bounds_error=False,
    fill_value=np.nan,
)
points = np.array([[9.0, -1.0], [9.5, 0.0]])
print(interp(points))
```

For flat scatter-style inputs:

```python
interp = NumbaRegularGridInterpolator.init_from_flatten_array(
    flat_points,   # (n_points, n_dim)
    flat_values,   # (n_points, ...)
)
```

## Sample from an IMF

```python
from berliner.physics import sample_imf

masses = sample_imf(
    n=10_000,
    mmin=0.1,
    mmax=100.0,
    kind="kroupa2001",
    seed=42,
)
```

Supported built-in IMFs include `salpeter1955`, `kroupa2001`,
`chabrier2003`, `broken_power_law`, and `lognormal`.

## Synthesize an isochrone

```python
from berliner.isochrones import (
    load_mist_tracks,
    synthesize_isochrone,
)

tracks = load_mist_tracks("/path/to/mist/tracks")
iso = synthesize_isochrone(tracks, log_age=9.0)
print(iso.keys())
```

The default synthesis mode is `eep_contour`, following the isochrone
construction idea of Dotter (2016): for each EEP step, interpolate the target
age in initial mass across tracks, then interpolate stellar properties at that
mass. This preserves rapid phases such as the IAMS–TAMS hook better than
sampling only one point per track. Both interpolation steps use the
shape-preserving `PchipCurve` (`interpolation="pchip"`, default); pass
`interpolation="linear"` for the piecewise-linear convention.

## Forward-model a single star

```python
from berliner.isochrones import load_mist_tracks
from berliner.observables import forward_star, load_photometric_system

tracks = load_mist_tracks("/path/to/mist/tracks")
photometry = load_photometric_system(
    "LSST", source="mist", version="2.5", root="/path/to/berliner-data"
)
obs = forward_star(
    age=1.0e9,
    initial_mass=1.0,
    metallicity=0.0,
    tracks=tracks,
    photometry=photometry,
    bands=("LSST_g", "LSST_r", "LSST_i"),
)
print(obs.eep, obs.teff, obs.log_g, obs.magnitudes["LSST_g"])
```

`forward_star` combines track interpolation in `log10(initial_mass)`, the
`age_to_eep` inversion in `berliner.coordinates`, and synthetic magnitudes
from a `PhotometricSystem`. Both the mass and age relations use PCHIP by
default (`interpolation="pchip"`; `interpolation="linear"` is the fallback),
and `age_coordinate` selects `"log_age"` (default) or `"age"` for the age
inversion. Inputs broadcast over arbitrary array shapes; see
{doc}`scenarios/single-star-forward` and
{doc}`tutorials/single-star-forward`, and {doc}`tutorials/stellar-inference`
for an MCMC inference walkthrough.

## Where to go next

- {doc}`data/repository`: data root, raw/jam layout, and provenance
- {doc}`data/tracks` and {doc}`data/bc`: stellar evolution grids and bolometric corrections
- {doc}`scenarios/single-star-forward`: `(age, mass, metallicity) -> observation`
- {doc}`tutorials/stellar-inference`: MCMC parameter inference from synthetic photometry
- {doc}`scenarios/population-simulation`: IMF + population parameters + N stars
- {doc}`concepts/eep-coordinates`: MIST/PARSEC EEP conventions and versions
- {doc}`api/isochrones` and {doc}`api/observables`: track/isochrone and photometry API
