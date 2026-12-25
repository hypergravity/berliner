---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Tutorial: single-star forward modeling

This tutorial walks through the full `(age, mass, metallicity) -> observation`
path: `age_to_eep` inversion, track interpolation, bolometric corrections and
the `forward_star` facade. It uses a small synthetic track set and a small
synthetic BC jam grid so the notebook stays self-contained and fast; the same
calls work with `load_mist_tracks`, `load_parsec_tracks` and the
jam products in the data root.

```{note}
This page is an executable MyST Markdown notebook. The code cells run during
the documentation build, so the outputs and figures below are generated from
the current `berliner` code.
```

## 1. Build a synthetic track set

`forward_star` works on canonical EEP-resampled tracks. Here four tracks share
the MIST-style pre-TPAGB EEP range `1..808`:

```{code-cell} python
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from berliner.coordinates import age_to_eep
from berliner.data import mist_bc_jam_path
from berliner.isochrones import Track
from berliner.observables import forward_star, load_photometric_system

eep_grid = np.arange(1.0, 809.0)
tracks = []
for mass in (0.8, 1.0, 1.5, 2.0):
    log_m = np.log10(mass)
    tracks.append(
        Track(
            initial_mass=mass,
            columns={
                "eep": eep_grid,
                "age": 10.0 ** (6.0 + 4.0 * (eep_grid / 808.0) - 0.5 * log_m),
                "log_teff": 3.95 - 0.25 * (eep_grid / 808.0) - 0.15 * log_m,
                "log_g": 4.6 - 1.2 * (eep_grid / 808.0) - 0.3 * log_m,
                "log_l": 2.5 * (eep_grid / 808.0) ** 1.5 + 2.0 * log_m,
            },
            meta={"feh": 0.0, "alpha_feh": 0.0},
        )
    )
tracks = tuple(tracks)
print(len(tracks), "tracks with", eep_grid.size, "EEP steps")
```

The tracks share the same EEP grid but differ in age scale, temperature,
gravity, and luminosity:

```{code-cell} python
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for track in tracks:
    ax.plot(
        track["log_teff"],
        track["log_l"],
        linewidth=1.2,
        label=f"{track.initial_mass:g} Msun",
    )
ax.invert_xaxis()
ax.set_xlabel("log Teff")
ax.set_ylabel("log L / Lsun")
ax.set_title("Synthetic EEP tracks")
ax.legend(fontsize=8)
plt.show()
```

## 2. Invert age to EEP

Along a single track `age(eep)` is monotonic, so a target age maps to one EEP.
`age_to_eep` performs the inversion in `log10(age)` with the shape-preserving
PCHIP interpolator by default; `interpolation="linear"` selects the
piecewise-linear convention:

```{code-cell} python
track_1msun = tracks[1]
target_age = 1.0e9
eep_star = float(
    age_to_eep(
        track_1msun.columns["eep"],
        track_1msun.columns["age"],
        target_age,
    )
)
print(f"age {target_age:.1e} yr -> EEP {eep_star:.1f}")
```

The inversion is a one-dimensional root find on the monotonic `age(eep)`
curve:

```{code-cell} python
fig, ax = plt.subplots(figsize=(6.5, 4.0))
ax.semilogy(track_1msun["eep"], track_1msun["age"], linewidth=1.4)
ax.axhline(target_age, color="tab:red", linestyle="--", label="target age")
ax.axvline(eep_star, color="0.5", linestyle=":", label=f"EEP = {eep_star:.1f}")
ax.scatter([eep_star], [target_age], color="tab:red", zorder=5)
ax.set_xlabel("EEP")
ax.set_ylabel("age [yr]")
ax.set_title("Age to EEP inversion on the 1 Msun track")
ax.legend()
plt.show()
```

`age_to_eep` also accepts arrays of target ages and batched track grids; the
same helper is used inside `forward_star` after interpolating between the
enclosing mass tracks.

## 3. Load a photometric system

A `PhotometricSystem` bundles a jam bolometric-correction grid with its band
metadata. For this self-contained tutorial we write a tiny two-band MIST BC
jam file into a temporary directory and load it through the public loader:

```{code-cell} python
tmp = tempfile.TemporaryDirectory()
demo_root = Path(tmp.name)
jam_path = mist_bc_jam_path("2.5", "DEMO", root=demo_root)
jam_path.parent.mkdir(parents=True, exist_ok=True)

log_teff = np.linspace(3.5, 4.0, 6)
log_g = np.linspace(1.5, 5.0, 5)
feh = np.array([-1.0, 0.0])
alpha_feh = np.array([0.0])
av = np.array([0.0, 1.0])
rv = np.array([3.1])

log_teff_grid = log_teff[:, None, None, None, None, None]
log_g_grid = log_g[None, :, None, None, None, None]
feh_grid = feh[None, None, :, None, None, None]
av_grid = av[None, None, None, None, :, None]
# Toy linear BC surfaces: only the API contract matters in this tutorial.
bc_g = (
    0.5 * (log_teff_grid - 3.76)
    + 0.1 * (log_g_grid - 4.4)
    - 0.1 * feh_grid
    - 0.25 * av_grid
    - 0.30
)
bc_r = bc_g - 0.45
values = np.stack([bc_g, bc_r], axis=-1).astype(np.float32)

np.savez_compressed(
    jam_path,
    schema_version=np.int64(1),
    source=np.array("mist"),
    version=np.array("2.5"),
    filter_set=np.array("DEMO"),
    filter_names=np.array(["g", "r"]),
    log_teff=log_teff,
    log_g=log_g,
    feh=feh,
    alpha_feh=alpha_feh,
    av=av,
    rv=rv,
    values=values,
)
photometry = load_photometric_system(
    "DEMO", source="mist", version="2.5", root=demo_root
)
print(photometry)
```

The toy BC surfaces encode the band responses that the forward model will
use:

```{code-cell} python
fig, ax = plt.subplots(figsize=(6.5, 4.0))
index_g = int(np.argmin(np.abs(log_g - 4.4)))
index_feh = int(np.where(feh == 0.0)[0][0])
index_av = int(np.where(av == 0.0)[0][0])
ax.plot(log_teff, bc_g[:, index_g, index_feh, 0, index_av, 0], label="g")
ax.plot(log_teff, bc_r[:, index_g, index_feh, 0, index_av, 0], label="r")
ax.set_xlabel("log Teff")
ax.set_ylabel("BC [mag]")
ax.set_title("Synthetic BC grid at log g ~ 4.4, [Fe/H] = 0, Av = 0")
ax.legend()
plt.show()
```

## 4. Run `forward_star`

`forward_star` interpolates the tracks in `log10(initial_mass)` at fixed EEP
with the default PCHIP scheme (`interpolation="pchip"`; the linear option is
`interpolation="linear"`), inverts `age(eep)`, evaluates the surface
properties at that EEP, and converts them to magnitudes:

```{code-cell} python
obs = forward_star(
    age=1.0e9,
    initial_mass=1.0,
    metallicity=0.0,
    tracks=tracks,
    photometry=photometry,
    bands=("g", "r"),
    av=0.0,
    distance_pc=100.0,
)
print(
    f"EEP={float(obs.eep):.1f}  Teff={float(obs.teff):.0f} K  "
    f"log g={float(obs.log_g):.2f}  log L={float(obs.log_l):.2f}"
)
for band in obs.photometry.bands:
    print(
        f"{band}: M={float(obs.magnitudes[band]):.2f}  "
        f"m={float(obs.apparent_magnitudes[band]):.2f}"
    )
```

The result is a `StarObservation` with the EEP coordinate, surface
properties, and a `PhotometryResult`. Pass `distance_pc` to obtain apparent
magnitudes and the distance modulus; the `Av` coordinate of the BC grid
already includes extinction in the band magnitudes while `m_bol` stays
intrinsic.

## 5. Batch broadcasting

All parameters broadcast together, so a grid of ages and masses can be
evaluated in one call:

```{code-cell} python
ages = np.array([[1.0e8], [1.0e9], [5.0e9]])
masses = np.array([[1.0, 1.5, 2.0]])
batch = forward_star(
    ages,
    masses,
    0.0,
    tracks=tracks,
    photometry=photometry,
    bands=("g", "r"),
)
print("broadcast shape:", batch.eep.shape)
print(np.round(batch.eep, 1))
```

The batch result is a small age–mass grid; a heatmap shows how the g-band
magnitude varies across it:

```{code-cell} python
fig, ax = plt.subplots(figsize=(6.4, 4.2))
image = ax.pcolormesh(
    masses.ravel(),
    np.log10(ages.ravel()),
    np.asarray(batch.magnitudes["g"]),
    shading="auto",
    cmap="viridis",
)
ax.set_xlabel("initial mass [Msun]")
ax.set_ylabel("log10(age / yr)")
ax.set_title("Broadcast g-band magnitude")
fig.colorbar(image, ax=ax, label="M_g")
plt.show()
```

## 6. Trace a track with `forward_star`

Evaluating `forward_star` over a sequence of ages traces the same track curve
used by isochrone synthesis:

```{code-cell} python
age_curve = 10.0 ** np.linspace(7.0, 9.5, 80)
hr = forward_star(
    age_curve,
    1.0,
    0.0,
    tracks=tracks,
    photometry=photometry,
    bands=("g", "r"),
)

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(hr.log_teff, hr.log_l, label="1 Msun track")
ax.scatter(
    [float(obs.log_teff)],
    [float(obs.log_l)],
    color="tab:red",
    zorder=5,
    label="forward_star at 1 Gyr",
)
ax.invert_xaxis()
ax.set_xlabel("log Teff")
ax.set_ylabel("log L / Lsun")
ax.set_title("Synthetic track and single-star forward model")
ax.legend()
plt.show()
```

## Using real model data

Replace the synthetic inputs with the real data products:

- tracks: `load_mist_tracks(...)` (MIST v1.2/v2.5 track archives) or
  `load_parsec_tracks(...)` (PARSEC adapter FITS);
- photometry: `load_photometric_system("CSST", source="ybc", root=...)` for
  YBC, or `load_photometric_system("LSST", source="mist", version="2.5",
  root=...)` for MIST BC;
- metallicity: `[Fe/H]` by default, or `metallicity_kind="z"` with a total
  `Z` value matching the tracks.

See {doc}`../data/repository` for the jam layout, {doc}`../data/bc` for the
filter systems, and {doc}`../scenarios/single-star-forward` for the full
contract.
