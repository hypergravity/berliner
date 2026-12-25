# Isochrone synthesis

## From tracks to an isochrone

An isochrone is the locus of stars with the same age and chemical composition
but different initial masses. In berliner it is built from canonical EEP
tracks:

1. Load tracks for the relevant metallicity grid (`load_mist_tracks`,
   `load_parsec_tracks`).
2. For a target age, follow the EEP contour across the track grid.
3. At each EEP step, interpolate the initial mass that reaches the target age.
4. Interpolate all properties at that mass and EEP.

Steps 3 and 4 use the shape-preserving, differentiable PCHIP curve
(`interpolation="pchip"`, default) on the `(initial_mass, EEP)` grid; the
piecewise-linear convention remains available through
`interpolation="linear"`. The target age is supplied as `log_age` and
interpreted with `age_coordinate="log_age"` (default) or `"age"`.

## `eep_contour` versus track sampling

The default `method="eep_contour"` follows the construction idea of Dotter
(2016): instead of taking one point per track, it walks through EEP steps and
finds where the target age intersects the mass–age relation on each EEP step.
This resolves rapid phases such as the IAMS–TAMS hook and avoids straight-line
segments between widely spaced track points.

The older `method="track"` keeps one sampled point per track and is retained
for comparison. It produces visibly worse isochrones between IAMS and TAMS in
all models except MIST v2.5, because the mass–age relation changes quickly
there.

## Track loading

| Loader | Input |
| --- | --- |
| `load_mist_tracks` | MIST `.track.eep` file, directory, `.tar`, `.txz` |
| `load_parsec_tracks` | berliner PARSEC EEP FITS files |

Both return a mass-sorted tuple of canonical `Track` objects.  `Track`
subclasses `astropy.table.Table`; track arrays live in the columns (`eep`,
`age`, `log_teff`, `log_g`, `log_l`, ...) and `Track.meta` stores
`initial_mass`, model/version, native composition coordinates and provenance.

## Model comparison

A four-model comparison at `log_age=9, feh=0, alpha_feh=0, vvcrit=0` compares:

- MIST v1.2
- MIST v2.5
- PARSEC v1.2s
- PARSEC v2.0

The generated figure is `benchmark/results/isochrone_logage9_feh0_4models.png`.
The v1.2s PARSEC track layout and the MIST post-AGB EEP range differ, so the
comparison is only meaningful on the shared EEP interval; this is why the
versioned EEP specs exist.

See {doc}`../api/isochrones` for the API and
{doc}`../benchmarks/model-comparison` for validation figures.
