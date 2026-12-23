# Tutorial: single-star forward modeling

This tutorial walks through the pieces that constitute the scenario
`(age, mass, metallicity) -> observation`. The photometric stage is not yet
implemented, so the walkthrough stops at surface properties and shows how the
remaining layer plugs in.

## 1. Interpolate a track grid

Load or construct a three-dimensional grid over `(log_mass, metallicity, eep)`
with multiple observables:

```python
import numpy as np
from berliner.interpolation import NumbaRegularGridInterpolator

log_mass = np.linspace(-1.0, 1.0, 41)
feh = np.linspace(-2.0, 0.5, 11)
eep = np.linspace(1, 808, 808)

# values.shape = (41, 11, 808, n_observables)
values = np.zeros((41, 11, 808, 3))  # log_Teff, log_g, log_L

interp = NumbaRegularGridInterpolator(
    (log_mass, feh, eep),
    values,
    bounds_error=False,
    fill_value=np.nan,
)
```

At this point `interp(points)` returns all observables for an array of
parameter triples.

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

## 3. Evaluate surface properties

```python
point = np.array([[np.log10(1.0), 0.0, eep_star]])
log_Teff, log_g, log_L = interp(point)[0]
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

## What exists today

- track grid interpolation: `berliner.interpolation`
- versioned EEP coordinates: `berliner.coordinates`
- track reading for MIST and PARSEC: `berliner.adapters`
- photometry / BCs: planned, see {doc}`../concepts/observables`
