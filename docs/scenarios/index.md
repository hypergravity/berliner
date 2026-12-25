# Scenarios

berliner is organized around four scenarios. The first two are the
science-facing directions; the other two are the machinery that makes them
trustworthy and fast.

```{toctree}
:maxdepth: 2

single-star-forward
population-simulation
isochrone-synthesis
data-repair
```

## 1. Single-star forward modeling

Map a star's intrinsic parameters directly to its observable properties:

```text
(age, initial_mass, metallicity, [alpha/Fe], rotation, ...)
        -> EEP coordinate
        -> stellar surface properties (Teff, log g, log L, magnitudes)
        -> observation (photometry, colours, spectra)
```

This is a first-class scenario in berliner, not a by-product of isochrone
interpolation. The design intent is to answer "what would a star with these
parameters look like?" at arbitrary parameter points, including points that
fall between the discrete masses of an isochrone table. See
{doc}`single-star-forward` for the implemented `forward_star` pipeline and its
contract.

## 2. Population simulation

Given an IMF, population parameters, and a number of stars, synthesize a
population:

```text
(IMF, age / SFH, metallicity, [alpha/Fe], N_stars) -> stellar population
```

Typical outputs include resolved stellar catalogs, colour-magnitude diagrams,
luminosity functions, and integrated quantities. Because berliner starts from
tracks and EEP coordinates, the same simulation can switch between discrete
star-by-star sampling and isochrone-contour integration. See
{doc}`population-simulation`.

## 3. Isochrone synthesis and model comparison

Tracks from MIST and PARSEC are different in format, EEP conventions, and
treatment of post-MS phases. berliner normalizes them into one track
representation and synthesizes isochrones with a Dotter (2016)-style
`eep_contour` algorithm. See {doc}`isochrone-synthesis` for the user-facing
workflow and {doc}`../concepts/isochrones` for the underlying construction.

## 4. EEP coordinate auditing and data repair

EEP coordinates are the contract between stellar evolution tracks and
everything built on top of them. berliner treats them as versioned,
inspectable objects:

- model- and version-specific EEP definitions (`MIST 1.2`, `MIST 2.5`,
  `PARSEC 1.2s`, `PARSEC 2.0`);
- configurable spacing metrics;
- PARSEC TAB/HB stitching into a MIST-like single grid;
- explicit validation and warnings when data does not match assumptions.

See {doc}`data-repair`, {doc}`../concepts/eep-coordinates`, and
{doc}`../development/data-pipeline`.

## How the pieces connect

```text
online model services
    -> download        -> Astropy tables (independent path)

tracks (MIST / PARSEC)
    -> adapters        -> canonical tracks with EEP
    -> repair          -> auditable corrections and repair reports (planned)
    -> coordinates     -> EEP definitions, metric, resampling
    -> interpolation   -> fast multi-dimensional grid evaluation
    -> isochrones      -> isochrone synthesis
    -> physics         -> IMF and population ingredients
    -> observables     -> BC grids, photometry and forward_star (implemented); spectra (planned)
    -> sampling        -> posterior sampling and population draws
```

Single-star forward modeling and population simulation are the two top-level
consumers of this stack. Both are designed to work from canonical tracks and
EEP coordinates first, so they do not depend on pre-tabulated isochrones.
