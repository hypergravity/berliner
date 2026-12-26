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
| MIST | 1.2 | `mist_v1.2` |
| MIST | 2.5 | `mist_v2.5` |
| PARSEC | 1.2s | `parsec_v1.2s_bln` |
| PARSEC | 2.0 | `parsec_v2.0_bln` |

The PARSEC v1.2s + COLIBRI PR16 grid (`parsec_v1.2s_r16_bln`) extends the
PARSEC sequence to `PostAGB = 1409`; the raw released MATCH grid is
`parsec_v1.2s_r16` (`eep = 1..N` row number). The models do not cover the same
EEP extent: MIST tracks extend beyond `TPAGB = 808` into post-AGB/WD-cooling
indices, while the PARSEC v1.2s and v2.0 products stop at 808. Comparisons
therefore use the shared `1–808` interval:

```{code-cell} python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7.5, 2.8))
coverage = [
    ("MIST v1.2", 1710),
    ("MIST v2.5", 1721),
    ("PARSEC v1.2s", 808),
    ("PARSEC v2.0", 808),
]
for y_index, (label, end) in enumerate(coverage):
    color = "#4c78a8" if "MIST" in label else "#dd6b20"
    ax.barh(y_index, end, height=0.5, color=color, alpha=0.85)
    ax.text(end + 25, y_index, f"EEP 1-{end}", va="center", fontsize=8)
for anchor in (202, 454, 605, 631, 707, 808, 1409):
    ax.axvline(anchor, color="0.6", linestyle=":", linewidth=0.8)
ax.axvline(808, color="0.25", linestyle="--", linewidth=1.1)
ax.text(808, 3.55, "808", ha="center", va="bottom", fontsize=8)
ax.set_yticks(range(len(coverage)), [label for label, _ in coverage])
ax.set_xlim(0, 1900)
ax.set_xlabel("EEP index")
ax.set_title("EEP coverage: shared 1-808 range vs post-AGB/WD indices")
ax.invert_yaxis()
plt.show()
```

## Synthesizing and plotting

1. Load each model's EEP tracks with `load_mist_tracks` or
   `load_parsec_tracks`.
2. Call `synthesize_isochrone` at the same target `log_age`.
3. Plot the resulting temperature–luminosity loci on the same axes.

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np

from berliner.isochrones import Track, synthesize_isochrone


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
    return tuple(tracks)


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
comparison for `log_age=9, feh=0, alpha_feh=0, vvcrit=0`, and the generated
figure is `benchmark/results/isochrone_logage9_feh0_4models.png`:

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

`benchmark/benchmark_eep_isochrones.py` additionally validates each model's
versioned EEP convention against the published tracks and compares the
synthesized isochrone with the official isochrone at the same composition.
It runs all models in parallel with joblib; `--n-jobs auto` sizes the pool
from the currently idle CPUs. The latest results are in
`benchmark/results/eep_isochrone_latest.md` and summarized in
{doc}`../benchmarks/model-comparison`:

```{code-cell} python
validation_figure = (
    Path.cwd().parents[1]
    / "benchmark"
    / "results"
    / "eep_isochrone_validation.png"
)
print("published-isochrone validation figure:", validation_figure)
if validation_figure.exists():
    display(Image(filename=str(validation_figure)))
else:
    print("Run benchmark/benchmark_eep_isochrones.py to regenerate the figure.")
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
