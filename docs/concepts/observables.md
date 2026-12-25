# Observables

## What belongs here

`berliner.observables` is the transformation layer from stellar surface
properties to observations:

- bolometric corrections (BC) as functions of `Teff`, `log g`, `[Fe/H]` (or
  `Z`), `[alpha/Fe]`, and extinction;
- band sets and photometric-system metadata;
- synthetic absolute and apparent magnitudes and colours;
- observed-frame quantities (reddening, distance modulus, apparent
  magnitudes).

Filter-bandpass integration from spectra is not part of the BC grids; the
current photometric layer works directly from tabulated bolometric
corrections.

## Bolometric-correction grids

Bolometric corrections are implemented in `berliner.observables.bc` for two
data families:

- **YBC** (Chen et al. 2019): non-rotating tables loaded as a multi-patch
  `PatchGridInterpolator` with `YBCWeightPolicy` for library blending
  (Phoenix, ATLAS9, COMARCS, WM-basic, PoWR, Koester). Jam releases
  `20211014` (128 filter sets) and `20260309` (150 filter sets) are
  available.
- **MIST BC**: multilinear grids over `(log Teff, log g, [Fe/H], [alpha/Fe],
  Av, Rv)` for v1.2 (no alpha axis) and v2.5, loaded through
  `MISTBCInterpolator`.

See {doc}`../data/bc` for the data inventory and filter systems.

## Photometric systems and magnitudes

`PhotometricSystem` bundles a jam BC interpolator with its band metadata
(`name`, `source`, `filter_set`, `bands`, `mbol_sun`, `release`/`version`).
`load_photometric_system` loads either backend into the same descriptor, and
`list_bands` reads the available band names without loading the grid. Both
YBC and MIST BC are first-class backends; the package does not choose a
hidden default between them.

The transformation from surface properties to magnitudes is:

```text
Teff, log g, [Fe/H] (or Z), [alpha/Fe], log L
    -> bolometric corrections BC_band (YBC or MIST BC grid)
    -> M_bol = M_bol_sun - 2.5 log10(L / L_sun)
    -> M_band = M_bol - BC_band
    -> m_band = M_band + mu,   mu = 5 log10(d / 10 pc)
```

The `Av` coordinate of both BC grids already includes extinction in the band
magnitudes: `absolute_magnitudes` are extincted, while `m_bol` stays
intrinsic. `photometry(...)` returns a `PhotometryResult` with the BC values,
intrinsic `m_bol`, absolute magnitudes per band, and optional distance modulus
and apparent magnitudes when `distance_pc` is supplied. Inputs broadcast over
arbitrary array shapes.

`metallicity` is interpreted as `[Fe/H]` or total `Z` through
`metallicity_kind`. Converting between them uses `DEFAULT_Z_SUN = 0.01524`
(Caffau et al. 2011, the PARSEC/YBC convention) unless `z_sun` is given
explicitly. YBC grids take `Z` and reject a non-zero `[alpha/Fe]` or
`Rv != 3.1`; MIST grids take `[Fe/H]`, `alpha_feh` and `Rv = 3.1`.

## Single-star forward model

`forward_star(age, initial_mass, metallicity, ...)` combines `age_to_eep`
from `berliner.coordinates`, track interpolation over `(log mass, EEP)`, and
`photometry`. It returns a `StarObservation` containing the EEP coordinate,
surface properties, and the `PhotometryResult`.

The implementation:

- interpolates the enclosing tracks in `log10(initial_mass)` at fixed EEP
  with shape-preserving PCHIP (`interpolation="pchip"`, default); pass
  `interpolation="linear"` for the piecewise-linear convention;
- inverts the resulting `age(eep)` relation with `age_to_eep`, using the
  same PCHIP/linear choice and `age_coordinate` (`"log_age"` by default);
- validates the requested metallicity and `alpha_feh` against `Track.meta`
  when composition metadata is present, and uses the native track composition
  for the BC grid;
- defaults to the shared pre-TPAGB range `eep_range=(1, 808)` and follows the
  track coverage for shorter tracks;
- broadcasts scalar and array inputs, returning NaN (with a warning) for
  masses or ages outside the track domain unless `bounds_error=True`.

Public parameter names follow one convention throughout the package:
`log_teff`, `log_g`, `alpha_feh`, `z_sun`, `initial_mass`, `metallicity`
(with `metallicity_kind`), and `age_coordinate`; short aliases are not
accepted. See {doc}`../development/naming`.

A `Track` sequence currently represents one composition. Interpolating across
metallicity, `[alpha/Fe]`, or rotation requires the `ModelGrid` described in
{doc}`../development/native-dimensions`.

The single-star scenario is documented in
{doc}`../scenarios/single-star-forward`; the executable walkthrough is
{doc}`../tutorials/single-star-forward`.

## Integration with the rest of the package

- BC grids are multi-dimensional grids with multiple observables (one per
  band) along the trailing `value_shape` axis, which fits the contract of
  `berliner.interpolation`.
- The same `photometry` function can be applied to a synthesized isochrone or
  to a sampled stellar population, guaranteeing consistency between the
  isochrone and resolved routes.
