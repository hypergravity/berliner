# Tutorial: population simulation

## 1. Draw stellar masses from an IMF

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

Other IMFs are available through `available_imfs()`:

```python
from berliner.physics import available_imfs

print(available_imfs())
```

## 2. Build an isochrone at the population age

```python
from berliner.isochrones import load_mist_track_set, synthesize_isochrone

tracks = load_mist_track_set("/path/to/mist/tracks")
iso = synthesize_isochrone(
    tracks,
    log_age=9.0,
    interpolation="log_age",
)
```

The result is a dictionary of arrays, one entry per column, sampled along the
EEP contour. The default `eep_contour` mode keeps narrow phases such as the
main-sequence hook.

## 3. Weight isochrone points by the IMF

Each isochrone point corresponds to a small initial-mass interval along the
contour. Weighting by the IMF turns the contour into a discrete mass
distribution:

```text
w_i ~ integral_{m_i - dm/2}^{m_i + dm/2} IMF(m) dm
```

This is the classical isochrone-integration route for large populations.

## 4. Resolved populations (planned photometric stage)

For a resolved population catalog, each drawn mass is mapped through the
single-star forward model:

```text
(age, mass_i, metallicity) -> observation_i
```

The photometric stage is planned in `berliner.observables`; see
{doc}`../scenarios/single-star-forward` and
{doc}`../scenarios/population-simulation`.
