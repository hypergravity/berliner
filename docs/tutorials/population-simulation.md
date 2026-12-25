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
`load_mist_tracks` or `load_parsec_tracks` for real model grids.
```

## 1. Draw stellar masses from an IMF

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np

from berliner.isochrones import Track, synthesize_isochrone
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

For a real model grid, load tracks with `load_mist_tracks` or
`load_parsec_tracks` and call `synthesize_isochrone`. For this
self-contained tutorial we construct a small synthetic track collection:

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

tracks = tuple(tracks)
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

The weights turn the isochrone into a discrete mass distribution; the figure
below sizes each point by its IMF weight and colours it by `log10(weight)`:

```{code-cell} python
fig, ax = plt.subplots(figsize=(6.5, 4.2))
sizes = 8.0 + 120.0 * weights / weights.max()
scatter = ax.scatter(
    iso["log_teff"],
    iso["log_l"],
    s=sizes,
    c=np.log10(weights),
    cmap="viridis",
    edgecolors="none",
)
ax.invert_xaxis()
ax.set_xlabel("log Teff")
ax.set_ylabel("log L / Lsun")
ax.set_title("Isochrone points weighted by the IMF")
fig.colorbar(scatter, ax=ax, label="log10(IMF weight)")
plt.show()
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
planned. To see how discrete draws populate the same contour, the figure below
places a small IMF sample along the isochrone:

```{code-cell} python
resolved_masses = sample_imf(
    n=400,
    mmin=float(iso_mass.min()),
    mmax=float(iso_mass.max()),
    kind="kroupa2001",
    seed=11,
)
resolved_log_l = np.interp(resolved_masses, iso_mass, iso["log_l"])
resolved_log_teff = np.interp(resolved_masses, iso_mass, iso["log_teff"])

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(
    iso["log_teff"],
    iso["log_l"],
    color="0.4",
    linewidth=1.2,
    label="isochrone",
)
ax.scatter(
    resolved_log_teff,
    resolved_log_l,
    s=12,
    alpha=0.5,
    color="tab:red",
    label="resolved IMF draws",
)
ax.invert_xaxis()
ax.set_xlabel("log Teff")
ax.set_ylabel("log L / Lsun")
ax.set_title("Resolved stars placed on the isochrone")
ax.legend()
plt.show()
```

See {doc}`../tutorials/single-star-forward`,
{doc}`../tutorials/stellar-inference`, {doc}`../scenarios/single-star-forward`,
and {doc}`../scenarios/population-simulation`.
