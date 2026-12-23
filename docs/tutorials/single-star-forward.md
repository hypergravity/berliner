---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Tutorial: single-star forward modeling

This tutorial walks through the pieces that constitute the scenario
`(age, mass, metallicity) -> observation`. The photometric stage is not yet
implemented, so the walkthrough stops at surface properties and shows how the
remaining layer plugs in.

```{note}
This page is an executable MyST Markdown notebook. The code cells run during
the documentation build, so the outputs and figures below are generated from
the current `berliner` code.
```

## 1. Interpolate a track grid

Load or construct a three-dimensional grid over `(log_mass, metallicity, eep)`
with multiple observables. Here we build a small synthetic grid to keep the
tutorial self-contained and fast:

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np

from berliner.interpolation import NumbaRegularGridInterpolator

log_mass = np.linspace(-1.0, 1.0, 21)
feh = np.linspace(-2.0, 0.5, 6)
eep = np.linspace(1.0, 808.0, 81)

# Toy surfaces used only to demonstrate multi-observable interpolation.
lm = log_mass[:, None, None]
f = feh[None, :, None]
e = eep[None, None, :]
log_teff = 3.8 + 0.10 * lm - 0.05 * f - 0.25 * (e / 808.0)
log_g = 4.5 - 0.35 * lm - 0.30 * f - 1.50 * (e / 808.0)
log_l = 0.5 * lm - 0.10 * f + 0.80 * (e / 808.0)

# values.shape = (n_mass, n_feh, n_eep, n_observables)
values = np.stack([log_teff, log_g, log_l], axis=-1)
interp = NumbaRegularGridInterpolator(
    (log_mass, feh, eep),
    values,
    bounds_error=False,
    fill_value=np.nan,
)

print("grid shape: ", values.shape)
print("observables:", values.shape[-1])
```

At this point `interp(points)` returns all observables for an array of
parameter triples:

```{code-cell} python
points = np.array(
    [
        [np.log10(1.0), 0.0, 202.0],
        [np.log10(2.0), -0.5, 454.0],
    ]
)
properties = interp(points)
print(np.round(properties, 4))
```

## 2. Find the EEP for a target age

For a single star, `(age, mass, metallicity)` determines a point on a track.
The track's `age(eep)` relation is monotonic, so the EEP can be found by
inverting the relation along `eep`:

```text
eep_star = invert_age(track_like_curve, age)
```

In practice one interpolates between neighboring tracks first (in mass and
metallicity) and then inverts `age(eep)` along the resulting track slice. The
isochrone synthesizer already performs the inverse operation (mass for a given
age at each EEP), and the single-star helper will expose the transposed
operation.

```{code-cell} python
# Toy monotonic age(eep) relation for one star.
eep_curve = np.linspace(1.0, 808.0, 400)
age_curve = 10.0 ** (6.0 + 4.0 * (eep_curve / 808.0) ** 2)
target_age = 1.0e9
eep_star = float(
    np.interp(np.log10(target_age), np.log10(age_curve), eep_curve)
)
print(f"target age: {target_age:.1e} yr -> EEP {eep_star:.1f}")
```

## 3. Evaluate surface properties

```{code-cell} python
point = np.array([[np.log10(1.0), 0.0, eep_star]])
log_Teff, log_g, log_L = interp(point)[0]
print(f"log_Teff = {log_Teff:.3f}")
print(f"log_g    = {log_g:.3f}")
print(f"log_L    = {log_L:.3f}")
```

To see what the grid contains, evaluate a slice at `[Fe/H] = 0` for several
masses:

```{code-cell} python
eep_slice = np.linspace(1.0, 808.0, 200)
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for mass in (0.5, 1.0, 2.0):
    points = np.column_stack(
        [
            np.full_like(eep_slice, np.log10(mass)),
            np.zeros_like(eep_slice),
            eep_slice,
        ]
    )
    properties = interp(points)
    ax.plot(properties[:, 0], properties[:, 2], label=f"{mass:g} Msun")

ax.invert_xaxis()
ax.set_xlabel("log Teff")
ax.set_ylabel("log L / Lsun")
ax.set_title("Toy track slices at [Fe/H] = 0")
ax.legend()
plt.show()
```

## 4. Photometry (planned)

Once `berliner.observables` provides bolometric corrections, the remaining
step is:

```text
log_L            -> M_bol
(Teff, log_g, feh) + BC(band) -> M_band
M_band + distance modulus + extinction -> m_band
```

The bolometric correction lookup is itself a regular-grid interpolation with
one trailing value per band, so it uses the same interpolator family.

```{note}
The bolometric corrections and filter integration live in the planned
`berliner.observables` layer; see {doc}`../concepts/observables`.
```

## What exists today

- track grid interpolation: `berliner.interpolation`
- versioned EEP coordinates: `berliner.coordinates`
- track reading for MIST and PARSEC: `berliner.adapters`
- photometry / BCs: planned, see {doc}`../concepts/observables`
