# Naming conventions

berliner uses one canonical spelling for each public parameter and metadata
key. Short aliases such as `lt`, `lg`, `afe`, `zsun`, or `mass` are not
accepted at public call sites: they hide units, mix conventions across
modules, and make signatures hard to compare.

## Canonical names

| Concept | Public name | Notes |
| --- | --- | --- |
| Logarithmic effective temperature | `log_teff` | `log10(Teff / K)`; never `teff` or `lt` |
| Logarithmic surface gravity | `log_g` | `log10(g / (cm s^-2))`; never `logg` or `lg` |
| Logarithmic luminosity | `log_l` | `log10(L / Lsun)` |
| Effective temperature | `teff` | Linear Kelvin, returned values only |
| Alpha-element enhancement | `alpha_feh` | `[alpha/Fe]`; never `afe` or `alpha_fe` |
| Solar metallicity scale | `z_sun` | Never `zsun` |
| Generic metallicity | `metallicity` | Pair with `metallicity_kind` |
| Initial mass | `initial_mass` | Solar masses; never `mass` |
| Logarithmic age | `log_age` | `log10(age / yr)` |
| Age | `age` | Years |
| Age interpolation coordinate | `age_coordinate` | `"log_age"` (default) or `"age"` |
| Interpolation algorithm | `interpolation` | `"pchip"` (default) or `"linear"` |
| Extinction and reddening | `av`, `rv` | Magnitudes and ratio |

`metallicity_kind` is module-specific where the underlying convention differs:
`berliner.observables` uses `{"feh", "z"}` for `[Fe/H]` and `Z`, while
`berliner.download.get_parsec_isochrone` uses `{"z", "mh"}` because the PARSEC
CMD form accepts `Z` or `[M/H]`.

`Track.meta` stores the native composition keys `feh`, `z`, `alpha_feh`, `y`,
`vvcrit`, and `rotation` when present. Jam file names keep the upstream MIST
`afe` tag for compatibility with the archived raw file names; `Track.meta`,
the jam manifest axes, and every public API use `alpha_feh`.

## Rules

- Do not add short or convenience aliases: `log_teff`, not `teff` or `lt`;
  `log_g`, not `logg` or `lg`; `initial_mass`, not `mass`.
- Keep units implicit in the documented name (`Teff` in K, `log_teff` is
  `log10(Teff / K)`, ages in years) and validate them at entry points.
- Use `age_coordinate` to choose between logarithmic and linear age, and
  `interpolation` to choose between `"pchip"` and `"linear"`.
- Do not overload one parameter with two meanings; split it when the
  convention can vary (for example `age_coordinate` versus `interpolation`).
- Keep return attributes and metadata aligned with the parameter names:
  `StarObservation.log_teff`, `StarObservation.log_g`,
  `StarObservation.metallicity`, and `Track.meta["alpha_feh"]`.
