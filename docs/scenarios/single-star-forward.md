# Single-star forward modeling

## The scenario

Given a star's parameters

```text
age, initial_mass, metallicity ([Fe/H] or Z), [alpha/Fe], ...
```

predict its observable state:

```text
EEP, Teff, log g, log L, surface abundances, absolute magnitudes, colours
```

This is the inverse of fitting stellar parameters from observations, and it is
the building block of population synthesis: once a single star can be mapped
from parameters to observations, a population is a draw of many such stars.

## Why this is a separate scenario

A common shortcut is to interpolate a pre-computed isochrone table at a fixed
age and metallicity. That is convenient for CMD fitting, but it is not a
general single-star map:

1. It only works at isochrone grid ages and metallicities.
2. It loses the track-level EEP coordinate, which is the natural continuous
   variable for rapid evolution phases.
3. It cannot represent a star whose parameters come from a prior or a
   posterior sample outside the tabulated grid.

berliner instead treats the track grid as the primary object:

```text
parameters
  -> locate the enclosing tracks (mass, metallicity, ...)
  -> find the EEP (or continuous position along the track) matching the age
  -> interpolate stellar properties and magnitudes
```

The same EEP machinery is shared with isochrone synthesis, so a single-star
prediction and a synthesized isochrone are consistent by construction.

## Implemented pipeline

```text
(age, mass, metallicity, ...)
    -> age_to_eep
    -> interpolate track properties at (mass, eep)
    -> bolometric correction / bolometric magnitude
    -> band magnitudes and colours
    -> observation
```

Each stage maps to a module:

| Stage | Module | Status |
| --- | --- | --- |
| Track reading and canonicalization | `berliner.adapters` | implemented for MIST and PARSEC |
| EEP definitions and resampling | `berliner.coordinates` | implemented, versioned |
| Grid interpolation | `berliner.interpolation` | implemented, benchmarked |
| Age to EEP mapping | `berliner.coordinates` | `age_to_eep` implemented |
| Bolometric corrections | `berliner.observables.bc` | YBC and MIST BC jam grids implemented |
| Photometric systems and magnitudes | `berliner.observables.photometry` | `PhotometricSystem`, `photometry` implemented |
| Forward-model facade | `berliner.observables.forward` | `forward_star` implemented |

## Using `forward_star`

```python
from berliner.isochrones import load_mist_track_set
from berliner.observables import forward_star, load_photometric_system

tracks = load_mist_track_set(
    "/path/to/MIST_v2.5_feh_p000_afe_p0_vvcrit0.0_EEPS.txz"
)
photometry = load_photometric_system(
    "LSST", source="mist", version="2.5", root="/path/to/berliner-data"
)

obs = forward_star(
    age=4.57e9,                   # yr
    initial_mass=1.0,             # Msun
    metallicity=0.0,              # [Fe/H]; or Z with metallicity_kind="z"
    tracks=tracks,
    photometry=photometry,
    bands=("LSST_g", "LSST_r", "LSST_i"),
    distance_pc=1000.0,
)
print(obs.eep, obs.teff, obs.log_g, obs.magnitudes["LSST_g"])
```

The PARSEC v2.0 solar track FITS and YBC jam data follow the same path, with
the native tracking metallicity passed as `Z`:

```python
from berliner.isochrones import load_parsec_track_set_fits

tracks = load_parsec_track_set_fits("VAR_ROT0.00_SH_Z0.014_Y0.273.fits")
photometry = load_photometric_system("CSST", source="ybc", root="/path/to/berliner-data")

obs = forward_star(
    age=4.57e9,
    initial_mass=1.0,
    metallicity=0.014,
    metallicity_kind="z",
    tracks=tracks,
    photometry=photometry,
    bands=("g", "r", "i"),
)
```

For the real PARSEC v2.0 `Z=0.014`, `ROT=0.00` FITS and YBC `CSST` jam
release `20211014`, this example gives `EEP ≈ 352`, `Teff ≈ 5910 K`,
`log g ≈ 4.42`, `M_g ≈ 4.92`, and `M_r ≈ 4.52` at 4.57 Gyr; the MIST v2.5
`[Fe/H]=0`, `[alpha/Fe]=0` track archive with MIST BC v2.5 `LSST` gives
`EEP ≈ 354`, `Teff ≈ 5834 K`, `log g ≈ 4.43`, `M_g ≈ 4.97`, and
`M_r ≈ 4.55`.

## Contract

`forward_star`:

- accepts scalar or array-like parameters and broadcasts them together,
  including `av`, `distance_pc`, and an optional `alpha_feh`;
- supports MIST and PARSEC EEP tracks through the canonical `TrackSet`
  interface;
- works in `eep` space internally so that age inversion is monotonic and
  auditable;
- validates `metallicity` against track metadata when available and uses
  the native track composition for the BC grid;
- defaults to `eep_range=(1, 808)`, the shared MIST/PARSEC pre-TPAGB range,
  and returns NaN with a warning for out-of-domain masses or ages unless
  `bounds_error=True`;
- returns a `StarObservation` with the `eep`, surface properties
  (`log_teff`, `log_g`, `log_l`, `teff`), and a `PhotometryResult`
  (`m_bol`, per-band absolute magnitudes, and optional distance modulus and
  apparent magnitudes).

The `Av` coordinate of the BC grids already encodes extinction in the band
magnitudes; `m_bol` is intrinsic. `StarObservation.magnitudes` are absolute
magnitudes, and `apparent_magnitudes` are present only when `distance_pc` is
given.

Track sets currently represent a single composition. Interpolating across
metallicity or other native axes is planned for the native-dimension model
grid described in {doc}`../development/native-dimensions`; for now load the
`TrackSet` matching the requested composition.

## Related pages

- {doc}`../tutorials/single-star-forward`: executable walkthrough
- {doc}`../concepts/eep-coordinates`
- {doc}`../concepts/interpolation`
- {doc}`../concepts/observables`
- {doc}`population-simulation`
