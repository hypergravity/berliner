# Observables

## What belongs here

`berliner.observables` is the transformation layer from stellar surface
properties to observations:

- bolometric corrections (BC) as functions of `Teff`, `log g`, `[Fe/H]`, and
  extinction;
- filter bandpass integration;
- synthetic magnitudes and colours;
- observed-frame quantities (reddening, distance modulus, apparent
  magnitudes).

## Status

The package is currently a placeholder. The interfaces and data files for
bolometric corrections are not yet included. This page defines the intended
structure so that the single-star and population scenarios have a stable
target.

## Planned design

```text
stellar surface properties
    Teff, log g, [Fe/H], [alpha/Fe], log L
        -> bolometric magnitude
        -> band magnitudes (absolute)
        -> extinction / distance
        -> apparent magnitudes, colours
```

The layer should be built around a small set of composable pieces:

1. **BC grid**: a `RegularGridInterpolator` over `(Teff, log g, Fe/H)`
   storing BC per band. This reuses the existing interpolation layer directly.
2. **Band set**: a named collection of filters.
3. **Photometry function**: maps a table of surface properties to magnitudes.
4. **Forward-model facade**: `forward_star(age, mass, metallicity, ...)`
   combining EEP lookup, track interpolation, and photometry.

The single-star forward model is documented separately in
{doc}`../scenarios/single-star-forward`.

## Integration with the rest of the package

- BC grids are multi-dimensional regular grids with multiple observables
  (one per band), which fits the trailing `value_shape` contract of
  `berliner.interpolation`.
- The same photometry function can be applied to a synthesized isochrone or
  to a sampled stellar population, guaranteeing consistency between the
  isochrone and resolved routes.
