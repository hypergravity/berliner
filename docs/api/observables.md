# `berliner.observables`

`berliner.observables` turns stellar surface properties into synthetic
photometry and provides the single-star forward-model facade:

- `berliner.observables.bc`: bolometric-correction grids for YBC and MIST BC,
  including jam `.npz` loaders and interpolators;
- `berliner.observables.photometry`: photometric-system metadata, the
  `PhotometricSystem` wrapper, and absolute/apparent magnitude synthesis;
- `berliner.observables.forward`: `forward_star`, combining track
  interpolation, `age_to_eep` inversion and photometry.

All public entries use canonical parameter names (`log_teff`, `log_g`,
`alpha_feh`, `z_sun`, `initial_mass`, `metallicity` with `metallicity_kind`,
`age_coordinate`, `interpolation`); short aliases are not accepted. See
{doc}`../development/naming`.

```{eval-rst}
.. automodule:: berliner.observables.photometry
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: berliner.observables.forward
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: berliner.observables.bc
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: berliner.observables.bc.ybc
   :members:
   :undoc-members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: berliner.observables.bc.mist
   :members:
   :undoc-members:
   :show-inheritance:
```
