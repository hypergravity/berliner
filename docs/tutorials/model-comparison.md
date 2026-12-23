---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Tutorial: comparing MIST and PARSEC isochrones

berliner normalizes MIST and PARSEC tracks onto a common interface so that
isochrones at the same age and composition can be compared directly.

```{note}
This page is an executable MyST Markdown notebook. The plot below uses small
synthetic track sets; the real four-model benchmark figure is shown at the
end.
```

## Available model versions

EEP definitions are versioned per model:

| Model | Version | Spec |
| --- | --- | --- |
| MIST | 1.2 | `MIST_V12_SPEC` |
| MIST | 2.5 | `MIST_V25_SPEC` |
| PARSEC | 1.2s | `PARSEC_V12S_SPEC` |
| PARSEC | 2.0 | `PARSEC_V20_SPEC` |

## Synthesizing and plotting

1. Load each model's EEP tracks with `load_mist_track_set` or
   `load_parsec_track_set_fits`.
2. Call `synthesize_isochrone` at the same target `log_age`.
3. Plot the resulting temperature–luminosity loci on the same axes.

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np

from berliner.isochrones import Track, TrackSet, synthesize_isochrone


def make_toy_tracks(teff_shift=0.0, log_l_shift=0.0):
    eep = np.arange(1.0, 81.0)
    masses = np.array([0.6, 0.8, 1.0, 1.5, 2.0])
    tracks = []
    for mass in masses:
        log_m = np.log10(mass)
        age = 10.0 ** (6.0 + 4.0 * (eep / eep[-1]) - 0.6 * log_m)
        tracks.append(
            Track(
                initial_mass=float(mass),
                columns={
                    "eep": eep,
                    "age": age,
                    "log_teff": (
                        3.9
                        - 0.2 * (eep / eep[-1])
                        - 0.15 * log_m
                        + teff_shift
                    ),
                    "log_g": 4.5 - 0.8 * (eep / eep[-1]) - 0.3 * log_m,
                    "log_l": (
                        0.5 * (eep / eep[-1])
                        + 2.0 * log_m
                        + log_l_shift
                    ),
                },
            )
        )
    return TrackSet(tracks=tuple(tracks))


model_a = make_toy_tracks()
model_b = make_toy_tracks(teff_shift=0.03, log_l_shift=-0.10)
iso_a = synthesize_isochrone(model_a, log_age=9.0)
iso_b = synthesize_isochrone(model_b, log_age=9.0)

print(f"model A points: {iso_a['initial_mass'].size}")
print(f"model B points: {iso_b['initial_mass'].size}")
```

```{code-cell} python
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(
    iso_a["log_teff"],
    iso_a["log_l"],
    marker="o",
    markersize=4,
    label="Toy model A",
)
ax.plot(
    iso_b["log_teff"],
    iso_b["log_l"],
    marker="s",
    markersize=4,
    label="Toy model B",
)
ax.invert_xaxis()
ax.set_xlabel("log Teff")
ax.set_ylabel("log L / Lsun")
ax.set_title("Toy model comparison at log(age/yr) = 9")
ax.legend()
plt.show()
```

The repository script `scripts/compare_isochrones.py` performs the real
comparison for `logAge=9, feh=0, afe=0, v/vcrit=0`, and the generated figure
is `benchmark/results/isochrone_logage9_feh0_4models.png`:

```{code-cell} python
from pathlib import Path

from IPython.display import Image, display

figure = (
    Path.cwd().parents[1]
    / "benchmark"
    / "results"
    / "isochrone_logage9_feh0_4models.png"
)
print("benchmark figure:", figure)
if figure.exists():
    display(Image(filename=str(figure)))
else:
    print("Run scripts/compare_isochrones.py to regenerate the figure.")
```

## What to look for

- MIST v2.5 and MIST v1.2 share the same anchor scheme, so differences come
  from the underlying evolution models rather than the coordinate definition.
- PARSEC v2.0 tracks are stitched from TAB + non-rotating HB and resampled
  onto MIST-style EEPs.
- PARSEC v1.2s uses a degraded spacing metric because central structure
  columns are absent from parts of the data.

See {doc}`../concepts/eep-coordinates` and {doc}`../concepts/isochrones` for
details on the EEP construction.
