---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Tutorial: stellar parameter inference

This tutorial turns the forward model into a likelihood and uses
`berliner.sampling` to infer the age and initial mass of a star from synthetic
multi-band photometry. It is self-contained: synthetic EEP tracks and a
synthetic four-band bolometric-correction grid stand in for the real model
grids (see {doc}`../data/tracks` and {doc}`../data/bc`). The final sections
show an MCMC corner plot and compare the recovered uncertainty with the input
photometric error.

```{note}
This page is an executable MyST Markdown notebook. The code cells run during
the documentation build, so the figures and numbers below are generated from
the current `berliner` code.
```

## 1. A mock star and synthetic photometric system

We build five synthetic EEP tracks (`0.5–2.0 Msun`), a four-band MIST-style
BC jam grid (`g`, `r`, `i`, `z`), and choose a true star at
`log10(age / yr) = 9.05`, `initial_mass = 0.95 Msun`, `[Fe/H] = 0`, `Av = 0`.
Its mock magnitudes are the forward model plus Gaussian noise with
`sigma_phot = 0.01 mag`.

```{code-cell} python
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from berliner.data import mist_bc_jam_path
from berliner.isochrones import Track
from berliner.observables import forward_star, load_photometric_system
from berliner.sampling import MetropolisHastingsSampler

truth = np.array([9.05, 0.95])  # log10(age / yr), initial mass [Msun]
bands = ("g", "r", "i", "z")

eep_grid = np.arange(1.0, 809.0)
tracks = []
for mass in (0.5, 0.8, 1.0, 1.3, 2.0):
    log_m = np.log10(mass)
    frac = eep_grid / eep_grid[-1]
    tracks.append(
        Track(
            initial_mass=mass,
            columns={
                "eep": eep_grid,
                "age": 10.0 ** (6.0 + 4.0 * frac - 0.5 * log_m),
                "log_teff": 4.05 - 0.55 * frac**0.8 + 0.25 * log_m,
                "log_g": 4.7 - 1.4 * frac + 0.6 * log_m,
                "log_l": 3.2 * frac**1.5 + 2.2 * log_m,
            },
            meta={"feh": 0.0, "afe": 0.0},
        )
    )
tracks = tuple(tracks)

tmp = tempfile.TemporaryDirectory()
demo_root = Path(tmp.name)
jam_path = mist_bc_jam_path("2.5", "DEMO", root=demo_root)
jam_path.parent.mkdir(parents=True, exist_ok=True)

log_teff = np.linspace(3.4, 4.0, 7)
log_g = np.linspace(1.5, 5.5, 7)
feh = np.array([-1.0, 0.0])
afe = np.array([0.0])
av = np.array([0.0, 0.5, 1.0])
rv = np.array([3.1])

lt = log_teff[:, None, None, None, None, None]
lg = log_g[None, :, None, None, None, None]
fh = feh[None, None, :, None, None, None]
avv = av[None, None, None, None, :, None]

# Toy colour responses: bluer bands react more strongly to Teff and log g.
coeffs = {
    "g": (3.0, 0.80, -0.30, 0.55),
    "r": (1.6, 0.45, -0.12, 0.38),
    "i": (0.9, 0.25, -0.02, 0.28),
    "z": (0.5, 0.12, 0.06, 0.22),
}
bcs = []
for band in bands:
    slope_t, slope_g, offset, extinction = coeffs[band]
    bcs.append(
        slope_t * (lt - 3.76)
        + slope_g * (lg - 4.4)
        + offset
        - 0.1 * fh
        - extinction * avv
    )
values = np.stack(bcs, axis=-1).astype(np.float32)
np.savez_compressed(
    jam_path,
    schema_version=np.int64(1),
    source=np.array("mist"),
    version=np.array("2.5"),
    filter_set=np.array("DEMO"),
    filter_names=np.array(bands),
    log_teff=log_teff,
    log_g=log_g,
    feh=feh,
    afe=afe,
    av=av,
    rv=rv,
    values=values,
)
photometry = load_photometric_system(
    "DEMO", source="mist", version="2.5", root=demo_root
)


def model_magnitudes(log_age, initial_mass):
    obs = forward_star(
        age=10.0**log_age,
        initial_mass=initial_mass,
        metallicity=0.0,
        tracks=tracks,
        photometry=photometry,
        bands=bands,
    )
    return np.stack(
        [np.asarray(obs.magnitudes[band], dtype=float) for band in bands],
        axis=-1,
    )


noise_unit = np.random.default_rng(7).normal(0.0, 1.0, size=len(bands))
sigma_phot = 0.01
true_magnitudes = model_magnitudes(*truth)
observed_magnitudes = true_magnitudes + sigma_phot * noise_unit
print("true model:", np.round(true_magnitudes, 3))
print("mock data :", np.round(observed_magnitudes, 3))
```

```{code-cell} python
true_obs = forward_star(
    age=10.0**truth[0],
    initial_mass=truth[1],
    metallicity=0.0,
    tracks=tracks,
    photometry=photometry,
    bands=bands,
)
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2))
for track in tracks:
    left.plot(track["log_teff"], track["log_l"], color="0.75", linewidth=0.9)
left.scatter(
    [float(true_obs.log_teff)],
    [float(true_obs.log_l)],
    color="tab:red",
    marker="*",
    s=130,
    zorder=5,
    label="true star",
)
left.invert_xaxis()
left.set_xlabel("log Teff")
left.set_ylabel("log L / Lsun")
left.set_title("Synthetic tracks and true star")
left.legend()

right.errorbar(
    range(len(bands)),
    observed_magnitudes,
    yerr=sigma_phot,
    fmt="o",
    color="tab:blue",
    label="mock data",
)
right.plot(
    range(len(bands)),
    true_magnitudes,
    "s",
    color="tab:red",
    label="true model",
)
right.set_xticks(range(len(bands)), bands)
right.set_xlabel("band")
right.set_ylabel("absolute magnitude")
right.invert_yaxis()
right.set_title(f"Mock photometry (sigma = {sigma_phot} mag)")
right.legend()
plt.show()
```

## 2. Likelihood and chi-square surface

We restrict the fit to a two-dimensional parameter vector
`theta = (log10(age / yr), initial_mass)` with a flat prior box
`log_age in [8.8, 9.3]` and `mass in [0.85, 1.15] Msun`; metallicity and
extinction stay fixed at the values used to build the mock data. Assuming
independent Gaussian magnitude errors, the log likelihood is
`-0.5 * sum(((model - observed) / sigma_phot)^2)`.

```{code-cell} python
def _gaussian_log_prob(theta, observed_magnitudes, sigma):
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    log_age = theta[:, 0]
    initial_mass = theta[:, 1]
    inside = (
        (log_age >= 8.8)
        & (log_age <= 9.3)
        & (initial_mass >= 0.85)
        & (initial_mass <= 1.15)
    )
    log_prob = np.full(theta.shape[0], -np.inf)
    if np.any(inside):
        predicted = model_magnitudes(log_age[inside], initial_mass[inside])
        chi2 = np.sum(
            ((predicted - observed_magnitudes) / sigma) ** 2, axis=1
        )
        log_prob[inside] = -0.5 * chi2
    return log_prob


def log_likelihood(theta):
    return _gaussian_log_prob(theta, observed_magnitudes, sigma_phot)
```

Evaluate the chi-square surface on a fixed grid to see the shape of the
likelihood before sampling:

```{code-cell} python
log_age_grid = np.linspace(8.8, 9.3, 41)
mass_grid = np.linspace(0.85, 1.15, 41)
LA, MASS = np.meshgrid(log_age_grid, mass_grid, indexing="ij")
predicted = model_magnitudes(LA.ravel(), MASS.ravel()).reshape(
    LA.shape + (len(bands),)
)
chi2 = np.sum(
    ((predicted - observed_magnitudes) / sigma_phot) ** 2, axis=-1
)
best = np.unravel_index(np.argmin(chi2), chi2.shape)
best_fit = np.array([log_age_grid[best[0]], mass_grid[best[1]]])
print(
    f"grid best fit: log_age={best_fit[0]:.3f}, "
    f"mass={best_fit[1]:.3f}, chi2={chi2[best]:.2f}"
)

fig, ax = plt.subplots(figsize=(6.4, 4.6))
delta = chi2 - chi2.min()
mesh = ax.pcolormesh(
    log_age_grid, mass_grid, delta.T, shading="auto", cmap="viridis", vmax=25.0
)
contours = ax.contour(
    log_age_grid,
    mass_grid,
    delta.T,
    levels=[1.0, 4.0, 9.0],
    colors="white",
    linewidths=1.0,
)
ax.clabel(contours, fmt={1.0: "1", 4.0: "4", 9.0: "9"})
ax.scatter(
    [truth[0]], [truth[1]], marker="*", s=140, color="tab:red", label="truth"
)
ax.scatter(
    [best_fit[0]],
    [best_fit[1]],
    marker="+",
    s=120,
    color="tab:orange",
    label="grid best fit",
)
ax.set_xlabel("log10(age / yr)")
ax.set_ylabel("initial mass [Msun]")
ax.set_title("Chi-square surface (sigma_phot = 0.01 mag)")
ax.legend()
fig.colorbar(mesh, ax=ax, label="Delta chi2")
plt.show()
```

The white contours are elongated along an age–mass degeneracy: a slightly
more massive star at a younger age can reproduce a similar luminosity and
colour pattern. The likelihood already shows the scale of the uncertainty;
MCMC will sample this surface without relying on a Gaussian approximation.

## 3. Run MCMC

A random-walk Metropolis–Hastings sampler needs a sensible proposal scale.
We build a local Fisher matrix `J^T J` from finite differences of the forward
model at the grid best fit and scale it by the input error, then let
`MetropolisHastingsSampler` adapt the overall proposal scale during burn-in.

```{code-cell} python
step = np.array([1.0e-3, 1.0e-3])


def jacobian(theta):
    columns = []
    for index in range(theta.size):
        plus = theta.copy()
        plus[index] += step[index]
        minus = theta.copy()
        minus[index] -= step[index]
        columns.append(
            (model_magnitudes(*plus) - model_magnitudes(*minus))
            / (2.0 * step[index])
        )
    return np.column_stack(columns)


fisher = jacobian(best_fit).T @ jacobian(best_fit)
proposal_cov = np.linalg.inv(fisher) * sigma_phot**2

result = MetropolisHastingsSampler(
    log_likelihood,
    x0=best_fit,
    proposal_cov=proposal_cov,
    burn_in=1000,
).sample(2500, rng=11)
posterior_std = np.sqrt(np.diag(result.covariance()))
print("acceptance rate:", round(result.diagnostics["acceptance_rate"], 3))
print("posterior mean:", np.round(result.mean(), 4))
print("posterior std :", np.round(posterior_std, 4))
```

A trace plot of the stored samples checks that the chain is stationary after
burn-in:

```{code-cell} python
fig, axes = plt.subplots(2, 1, figsize=(6.8, 4.4), sharex=True)
labels = ("log10(age / yr)", "initial mass [Msun]")
for ax, index, label in zip(axes, range(2), labels, strict=True):
    ax.plot(result.samples[:, index], linewidth=0.7, color="0.35")
    ax.axhline(truth[index], color="tab:red", linestyle="--", label="truth")
    ax.set_ylabel(label)
    ax.legend(fontsize=8)
axes[1].set_xlabel("stored MCMC sample")
axes[0].set_title("Posterior chain after burn-in")
plt.show()
```

## 4. Corner plot and comparison with the input error

A corner plot shows the 1D marginal posteriors on the diagonal and the 2D
joint posterior below it, with the injected truth overlaid. The small helper
below builds it with matplotlib directly, so no extra plotting dependency is
needed.

```{code-cell} python
def corner_plot(samples, truth_values, names):
    n_dim = samples.shape[1]
    fig, axes = plt.subplots(n_dim, n_dim, figsize=(6.4, 6.2))
    for row in range(n_dim):
        for col in range(n_dim):
            ax = axes[row, col]
            if row < col:
                ax.axis("off")
                continue
            if row == col:
                values = samples[:, col]
                ax.hist(
                    values,
                    bins=40,
                    density=True,
                    histtype="stepfilled",
                    color="#4c78a8",
                    alpha=0.35,
                )
                ax.hist(
                    values,
                    bins=40,
                    density=True,
                    histtype="step",
                    color="#2b4c7e",
                    linewidth=1.2,
                )
                ax.axvline(
                    truth_values[col],
                    color="#c53030",
                    linestyle="--",
                    linewidth=1.2,
                )
                mean = float(np.mean(values))
                std = float(np.std(values, ddof=1))
                ax.set_title(
                    f"{names[col]} = {mean:.3f} +/- {std:.3f}", fontsize=9
                )
                ax.set_yticks([])
            else:
                x_values = samples[:, col]
                y_values = samples[:, row]
                hist, x_edges, y_edges = np.histogram2d(
                    x_values, y_values, bins=40
                )
                x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
                y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
                order = np.argsort(hist.ravel())[::-1]
                cumulative = np.cumsum(hist.ravel()[order]) / hist.sum()
                flat = hist.ravel()[order]
                level_68 = flat[np.searchsorted(cumulative, 0.68)]
                level_95 = flat[np.searchsorted(cumulative, 0.95)]
                ax.contourf(
                    x_centers,
                    y_centers,
                    hist.T,
                    levels=[level_95, level_68, hist.max()],
                    colors=["#9ecae1", "#3182bd"],
                    alpha=0.75,
                )
                ax.contour(
                    x_centers,
                    y_centers,
                    hist.T,
                    levels=[level_95, level_68],
                    colors=["#3182bd", "#08306b"],
                    linewidths=1.0,
                )
                ax.plot(
                    [truth_values[col]],
                    [truth_values[row]],
                    marker="*",
                    color="#c53030",
                    markersize=10,
                    linestyle="none",
                )
                ax.set_xlabel(names[col])
                ax.set_ylabel(names[row])
    fig.suptitle("MCMC posterior (sigma_phot = 0.01 mag)", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return fig


names = ("log10(age / yr)", "initial mass [Msun]")
fig = corner_plot(result.samples, truth, names)
plt.show()
```

The posterior peak lies close to the injected truth, and its width is close
to the Fisher prediction `sqrt(diag(inv(J^T J))) * sigma_phot`. To see how
the result responds to the input error, repeat the inference with a
three-times larger photometric error on the same noise realization:

```{code-cell} python
sigma_high = 3.0 * sigma_phot
observed_high = true_magnitudes + sigma_high * noise_unit

high_result = MetropolisHastingsSampler(
    lambda theta: _gaussian_log_prob(theta, observed_high, sigma_high),
    x0=best_fit,
    proposal_cov=proposal_cov * (sigma_high / sigma_phot) ** 2,
    burn_in=800,
).sample(1600, rng=12)

fisher_std = np.sqrt(np.diag(np.linalg.inv(fisher)))
for label, current, sigma in (
    (f"sigma_phot = {sigma_phot:.2f} mag", result, sigma_phot),
    (f"sigma_phot = {sigma_high:.2f} mag", high_result, sigma_high),
):
    mean = current.mean()
    std = np.sqrt(np.diag(current.covariance()))
    expected = fisher_std * sigma
    print(
        f"{label}: log10(age) = {mean[0]:.3f} +/- {std[0]:.3f} "
        f"(Fisher {expected[0]:.3f}); mass = {mean[1]:.3f} +/- {std[1]:.3f} "
        f"(Fisher {expected[1]:.3f})"
    )

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
for ax, index, name in zip(axes, range(2), names, strict=True):
    for current, sigma, color, label in (
        (result, sigma_phot, "#2b4c7e", f"sigma_phot = {sigma_phot:.2f}"),
        (high_result, sigma_high, "#dd6b20", f"sigma_phot = {sigma_high:.2f}"),
    ):
        ax.hist(
            current.samples[:, index],
            bins=35,
            density=True,
            histtype="step",
            linewidth=1.5,
            color=color,
            label=label,
        )
    ax.axvline(truth[index], color="#c53030", linestyle="--", label="truth")
    ax.set_xlabel(name)
    ax.set_ylabel("density")
    ax.set_title(name)
    ax.legend(fontsize=8)
fig.suptitle("Posterior width follows the input photometric error")
fig.tight_layout()
plt.show()
```

Tripling the input photometric error widens the posterior in both parameters
by roughly a factor of three, matching the Fisher scaling and staying centered
near the truth. That gives a simple end-to-end check of the forward model,
likelihood, and sampler.

For a real analysis, replace the synthetic tracks and `DEMO` grid with
`load_mist_tracks` or `load_parsec_tracks` and a jam BC system such as
`load_photometric_system("LSST", source="mist", version="2.5", root=...)`.
The current `forward_star` takes one composition at a time; fitting
metallicity, `[alpha/Fe]`, or rotation as free parameters requires the
native-axis `ModelGrid` described in {doc}`../development/native-dimensions`.
Correlated photometric errors, distance, and extinction can be added to the
parameter vector in the same likelihood wrapper; because every sampler returns
a `SampleResult`, the analysis code does not change if `EmceeSampler` or
`DynestySampler` replaces `MetropolisHastingsSampler`.
