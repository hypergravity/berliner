---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Tutorial: population simulation

```{note}
This page is an executable MyST Markdown notebook. To keep the build fast and
self-contained, it uses synthetic EEP tracks; replace them with
`load_mist_track_set` or `load_parsec_track_set_fits` for real model grids.
```

## 1. Draw stellar masses from an IMF

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np

from berliner.isochrones import Track, TrackSet, synthesize_isochrone
from berliner.physics import available_imfs, integrate_imf, sample_imf

masses = sample_imf(
    n=10_000,
    mmin=0.1,
    mmax=100.0,
    kind="kroupa2001",
    seed=42,
)

print("available IMFs:", ", ".join(available_imfs()))
print(f"sampled {masses.size} stars")
print(f"median mass = {np.median(masses):.3f} Msun")
print(f"mean mass   = {np.mean(masses):.3f} Msun")
```

Other IMFs are available through `available_imfs()`. Here is the sampled
initial mass distribution:

```{code-cell} python
fig, ax = plt.subplots(figsize=(6.5, 4.2))
bins = np.logspace(np.log10(0.1), np.log10(100.0), 50)
ax.hist(masses, bins=bins, histtype="step", linewidth=1.8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Initial mass [Msun]")
ax.set_ylabel("Count")
ax.set_title("Kroupa (2001) IMF sample")
plt.show()
```

## 2. Build an isochrone at the population age

For a real model grid, load tracks with `load_mist_track_set` or
`load_parsec_track_set_fits` and call `synthesize_isochrone`. For this
self-contained tutorial we construct a small synthetic track set:

```{code-cell} python
eep = np.arange(1.0, 81.0)
track_masses = np.array([0.6, 0.8, 1.0, 1.5, 2.0])
tracks = []
for mass in track_masses:
    log_m = np.log10(mass)
    age = 10.0 ** (6.0 + 4.0 * (eep / eep[-1]) - 0.6 * log_m)
    tracks.append(
        Track(
            initial_mass=float(mass),
            columns={
                "eep": eep,
                "age": age,
                "log_teff": 3.9 - 0.2 * (eep / eep[-1]) - 0.15 * log_m,
                "log_g": 4.5 - 0.8 * (eep / eep[-1]) - 0.3 * log_m,
                "log_l": 0.5 * (eep / eep[-1]) + 2.0 * log_m,
            },
        )
    )

tracks = TrackSet(tracks=tuple(tracks))
iso = synthesize_isochrone(
    tracks,
    log_age=9.0,
    interpolation="log_age",
)

print("isochrone keys:", sorted(iso))
print("isochrone points:", iso["initial_mass"].size)
```

The result is a dictionary of arrays, one entry per column, sampled along the
EEP contour. The default `eep_contour` mode keeps narrow phases such as the
main-sequence hook.

```{code-cell} python
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(
    iso["log_teff"],
    iso["log_l"],
    marker="o",
    markersize=4,
    linewidth=1.2,
)
ax.invert_xaxis()
ax.set_xlabel("log Teff")
ax.set_ylabel("log L / Lsun")
ax.set_title("Synthetic isochrone at log(age/yr) = 9")
plt.show()
```

## 3. Weight isochrone points by the IMF

Each isochrone point corresponds to a small initial-mass interval along the
contour. Weighting by the IMF turns the contour into a discrete mass
distribution:

```text
w_i ~ integral_{m_i - dm/2}^{m_i + dm/2} IMF(m) dm
```

```{code-cell} python
iso_mass = iso["initial_mass"]
edges = np.linspace(iso_mass.min(), iso_mass.max(), iso_mass.size + 1)
weights = np.array(
    [
        integrate_imf(edges[i], edges[i + 1], kind="kroupa2001")
        for i in range(iso_mass.size)
    ]
)
weights /= weights.sum()

print("normalized weight sum:", weights.sum())
print("first weights:", np.round(weights[:5], 4))
```

This is the classical isochrone-integration route for large populations.

## 4. Resolved populations

For a resolved population catalog, each drawn mass is mapped through the
single-star forward model:

```text
(age, mass_i, metallicity) -> observation_i
```

`forward_star` in `berliner.observables` implements this mapping on top of
the bolometric-correction grids in `berliner.observables.bc`. A population
generator facade that batches IMF draws through `forward_star` is still
planned. See {doc}`../tutorials/single-star-forward`,
{doc}`../scenarios/single-star-forward`, and
{doc}`../scenarios/population-simulation`.
