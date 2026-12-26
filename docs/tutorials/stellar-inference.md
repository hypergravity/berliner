---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Tutorial: stellar parameter inference

This tutorial turns the forward model into a likelihood and uses
`berliner.sampling` to infer the age, initial mass, metallicity and parallax
of a star from five-band photometry plus a parallax measurement. The goal is
to show a complete analysis pattern:

1. build a smooth model grid over `(log_age, log10 initial_mass, [Fe/H],
   parallax)` from EEP tracks and a bolometric-correction grid;
2. evaluate a Gaussian likelihood for apparent magnitudes and parallax;
3. sample the posterior with `MetropolisHastingsSampler` and inspect the
   four-dimensional corner plot;
4. check that the isochrone at the posterior median age crosses the star's
   photometric error ellipse in the colour--magnitude diagram, and compare
   the posterior with the local Fisher prediction.

The tracks and BC table are small synthetic stand-ins for published MIST or
PARSEC products (see {doc}`../data/tracks` and {doc}`../data/bc`), so the page
builds without external data files. The interpolation is **PCHIP by default**
(`interpolation="pchip"`): it is shape-preserving, monotone where the data are
monotone, and has continuous first derivatives, which makes finite-difference
Jacobians and Fisher matrices well behaved. The piecewise-linear option
(`interpolation="linear"`) remains available for comparison.

```{note}
This page is an executable MyST Markdown notebook. The code cells run during
the documentation build, so the figures and numbers below are generated from
the current `berliner` code.
```

## 1. Synthetic model grid

We build synthetic tracks at four metallicity nodes
`[Fe/H] = -0.6, -0.2, +0.2, +0.6`. Each track has 121 EEP points and a
main-sequence/turn-off structure: the age increases monotonically with EEP,
while temperature and luminosity turn over near 72% of the track to represent
the transition from the main sequence to the redward subgiant branch. A
five-band synthetic BC table (`u, g, r, i, z`) covers the temperature and
gravity range of the tracks.

The forward model is evaluated on a grid of `(log_age, initial_mass, [Fe/H],
parallax)` nodes with `forward_star(..., interpolation="pchip")`, converted to
absolute magnitudes with `photometry`, and finally interpolated with
`PchipGridInterpolator`. This surrogate is fast enough for MCMC while keeping
the same surface-property and photometry chain as the published-data
workflow.

```{code-cell} python
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy.optimize import minimize
from scipy.stats import chi2

from berliner.data import mist_bc_jam_path
from berliner.interpolation import (
    PchipCurve,
    PchipGridInterpolator,
    RegularGridInterpolator,
)
from berliner.isochrones import Track, synthesize_isochrone
from berliner.observables import forward_star, load_photometric_system, photometry
from berliner.sampling import MetropolisHastingsSampler

BANDS = ("u", "g", "r", "i", "z")
SIGMA_MAG = np.array([0.03, 0.015, 0.015, 0.02, 0.03])
SIGMA_PARALLAX = 0.10
FEH_NODES = np.array([-0.6, -0.2, 0.2, 0.6])
TRACK_MASSES = (0.6, 0.8, 0.95, 1.05, 1.15, 1.3, 1.5, 1.8)
AGE_NODES = np.linspace(8.55, 9.42, 19)
MASS_NODES = np.linspace(0.75, 1.45, 15)
PARALLAX_NODES = np.linspace(1.8, 2.2, 9)
TRUTH = np.array([9.05, 1.08, -0.2, 2.0])  # log_age, mass, [Fe/H], parallax
PARAM_NAMES = (
    r"$\log_{10}(\mathrm{age/yr})$",
    r"$M_{\mathrm{init}}\ [M_\odot]$",
    r"$[\mathrm{Fe/H}]$",
    r"$\varpi\ [\mathrm{mas}]$",
)


def make_tracks(feh: float) -> tuple[Track, ...]:
    eep = np.arange(1.0, 122.0)
    frac = (eep - eep[0]) / (eep[-1] - eep[0])
    tracks = []
    for initial_mass in TRACK_MASSES:
        log_mass = np.log10(initial_mass)
        log_age = 6.2 + 3.8 * frac**1.1 - 2.4 * log_mass + 0.12 * feh
        main_sequence = np.clip(frac / 0.72, 0.0, 1.0)
        post_turnoff = np.clip((frac - 0.72) / 0.28, 0.0, 1.0)
        log_teff = (
            3.76
            + 0.35 * main_sequence
            - 0.25 * post_turnoff
            + 0.12 * log_mass
            - 0.06 * feh
        )
        log_l = (
            -0.2
            + 1.8 * main_sequence
            + 1.2 * post_turnoff
            + 3.2 * log_mass
            - 0.10 * feh
        )
        log_g = 4.438 + log_mass - log_l + 4.0 * (log_teff - 3.7613)
        tracks.append(
            Track(
                initial_mass=initial_mass,
                columns={
                    "eep": eep,
                    "age": 10.0**log_age,
                    "log_teff": log_teff,
                    "log_g": log_g,
                    "log_l": log_l,
                },
                meta={"feh": feh, "alpha_feh": 0.0},
            )
        )
    return tuple(tracks)


def make_photometric_system(root: Path):
    path = mist_bc_jam_path("2.5", "DEMO", root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    log_teff = np.linspace(3.4, 4.2, 9)
    log_g = np.linspace(1.5, 5.5, 9)
    feh = np.linspace(-0.8, 0.8, 5)
    alpha_feh = np.array([0.0])
    av = np.array([0.0, 0.5, 1.0])
    rv = np.array([3.1])
    log_teff_grid = log_teff[:, None, None, None, None, None, None]
    log_g_grid = log_g[None, :, None, None, None, None, None]
    feh_grid = feh[None, None, :, None, None, None, None]
    alpha_grid = alpha_feh[None, None, None, :, None, None, None]
    av_grid = av[None, None, None, None, :, None, None]
    # (temperature slope, gravity slope, offset, [Fe/H] slope, extinction)
    coefficients = {
        "u": (4.5, 0.12, 0.1, -0.50, 0.70),
        "g": (3.0, 0.08, 0.0, -0.25, 0.55),
        "r": (1.0, 0.06, 0.0, -0.10, 0.38),
        "i": (0.4, 0.05, 0.0, -0.02, 0.30),
        "z": (0.0, 0.05, 0.0, 0.05, 0.22),
    }
    bc_values = []
    for band in BANDS:
        slope_t, slope_g, offset, feh_slope, extinction = coefficients[band]
        bc_values.append(
            slope_t * (log_teff_grid - 3.76)
            + slope_g * (log_g_grid - 4.4)
            + offset
            + feh_slope * feh_grid
            - extinction * av_grid
            + 0.0 * alpha_grid
        )
    values = np.stack(bc_values, axis=-1).astype(np.float32)
    np.savez_compressed(
        path,
        schema_version=np.int64(1),
        source=np.array("mist"),
        version=np.array("2.5"),
        filter_set=np.array("DEMO"),
        filter_names=np.array(BANDS),
        log_teff=log_teff,
        log_g=log_g,
        feh=feh,
        alpha_feh=alpha_feh,
        av=av,
        rv=rv,
        values=values,
    )
    return load_photometric_system(
        "DEMO", source="mist", version="2.5", root=root
    )
```

```{code-cell} python
tmp = tempfile.TemporaryDirectory()
demo_root = Path(tmp.name)
photometric_system = make_photometric_system(demo_root)
tracks_by_feh = {
    float(feh): make_tracks(float(feh)) for feh in FEH_NODES
}

states = np.empty((AGE_NODES.size, MASS_NODES.size, FEH_NODES.size, 3))
for index, feh in enumerate(FEH_NODES):
    obs = forward_star(
        age=(10.0**AGE_NODES)[None, :],
        initial_mass=MASS_NODES[:, None],
        metallicity=float(feh),
        tracks=tracks_by_feh[float(feh)],
        photometry=photometric_system,
        bands=("r",),
        interpolation="pchip",
    )
    states[:, :, index, 0] = obs.log_teff.T
    states[:, :, index, 1] = obs.log_g.T
    states[:, :, index, 2] = obs.log_l.T

feh_broadcast = np.broadcast_to(FEH_NODES[None, None, :], states.shape[:3])
absolute_result = photometry(
    states[..., 0],
    states[..., 1],
    states[..., 2],
    feh_broadcast,
    system=photometric_system,
    metallicity_kind="feh",
    bands=BANDS,
)
absolute_magnitudes = np.stack(
    [absolute_result.absolute_magnitudes[band] for band in BANDS], axis=-1
)
distance_modulus_nodes = 10.0 - 5.0 * np.log10(PARALLAX_NODES)
apparent_values = absolute_magnitudes[..., None, :] + distance_modulus_nodes[
    None, None, None, :, None
]

model_axes = (
    AGE_NODES,
    np.log10(MASS_NODES),
    FEH_NODES,
    PARALLAX_NODES,
)
pchip_model = PchipGridInterpolator(model_axes, apparent_values)
linear_model = RegularGridInterpolator(model_axes, apparent_values)


def predict(theta, *, interpolation="pchip"):
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    grid = pchip_model if interpolation == "pchip" else linear_model
    return grid(
        np.column_stack(
            [
                theta[:, 0],
                np.log10(theta[:, 1]),
                theta[:, 2],
                theta[:, 3],
            ]
        )
    )
```

## 2. Mock observation: five-band photometry and parallax

The true star has `log_age = 9.05`, `initial_mass = 1.08 Msun`,
`[Fe/H] = -0.2`, and parallax `2.0 mas` (500 pc). We add Gaussian noise to the
apparent magnitudes using per-band errors and a `0.10 mas` parallax error.

```{code-cell} python
true_magnitudes = predict(TRUTH)[0]
rng = np.random.default_rng(5)
noise_magnitudes = rng.normal(size=len(BANDS))
noise_parallax = rng.normal()
observed_magnitudes = true_magnitudes + SIGMA_MAG * noise_magnitudes
observed_parallax = TRUTH[3] + SIGMA_PARALLAX * noise_parallax

for band, sigma, true_value, observed in zip(
    BANDS, SIGMA_MAG, true_magnitudes, observed_magnitudes, strict=True
):
    print(
        f"{band}: true = {true_value:.3f}, "
        f"observed = {observed:.3f} +/- {sigma:.3f}"
    )
print(f"parallax: true = {TRUTH[3]:.3f}, "
      f"observed = {observed_parallax:.3f} +/- {SIGMA_PARALLAX:.2f} mas")
```

## 3. Likelihood, prior, and local error propagation

We assume independent Gaussian magnitude errors and a Gaussian parallax
likelihood, with flat priors on the four parameters. This gives

```text
log L(theta) = -0.5 * sum_band [ (m_band(theta) - m_obs) / sigma_band ]^2
               -0.5 * [ (parallax - parallax_obs) / sigma_parallax ]^2.
```

The local Fisher matrix `J^T C^{-1} J` is evaluated at the best fit from a
coarse grid search followed by a Nelder--Mead refinement. Its covariance is
used both to summarize the local uncertainty and as a proposal-shape matrix
for the sampler (scaled down because the posterior ridge is curved and the
adaptive burn-in tunes the overall step size).

```{code-cell} python
prior_bounds = np.array([[8.6, 9.4], [0.75, 1.45], [-0.55, 0.55], [1.8, 2.2]])


def log_probability(theta, *, interpolation="pchip"):
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    inside = np.all(
        (theta >= prior_bounds[:, 0]) & (theta <= prior_bounds[:, 1]),
        axis=1,
    )
    out = np.full(theta.shape[0], -np.inf)
    if np.any(inside):
        subset = theta[inside]
        predicted = predict(subset, interpolation=interpolation)
        chi2_phot = np.sum(
            ((predicted - observed_magnitudes[None, :]) / SIGMA_MAG[None, :]) ** 2,
            axis=1,
        )
        chi2_parallax = (
            (subset[:, 3] - observed_parallax) / SIGMA_PARALLAX
        ) ** 2
        out[inside] = -0.5 * (chi2_phot + chi2_parallax)
    return out


age_grid, mass_grid = np.meshgrid(AGE_NODES, MASS_NODES, indexing="ij")
coarse_candidates = []
for feh in FEH_NODES:
    theta_grid = np.column_stack(
        [
            age_grid.ravel(),
            mass_grid.ravel(),
            np.full(age_grid.size, float(feh)),
            np.full(age_grid.size, observed_parallax),
        ]
    )
    values = log_probability(theta_grid)
    best = int(np.argmax(values))
    coarse_candidates.append((float(values[best]), theta_grid[best]))
_, initial_guess = max(coarse_candidates, key=lambda item: item[0])

fit = minimize(
    lambda t: -float(log_probability(t[None, :])[0]),
    x0=initial_guess,
    method="Nelder-Mead",
    options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 1000},
)
best_fit = fit.x


def observable_vector(theta_row):
    theta = np.atleast_2d(np.asarray(theta_row, dtype=float))
    return np.concatenate([predict(theta)[0], [theta[0, 3]]])


steps = np.array([1e-3, 1e-3, 1e-3, 1e-3])
jacobian_columns = []
for index, step in enumerate(steps):
    plus = best_fit.copy()
    minus = best_fit.copy()
    plus[index] += step
    minus[index] -= step
    jacobian_columns.append(
        (observable_vector(plus) - observable_vector(minus)) / (2.0 * step)
    )
jacobian = np.column_stack(jacobian_columns)
data_variance = np.concatenate([SIGMA_MAG**2, [SIGMA_PARALLAX**2]])
fisher = jacobian.T @ np.diag(1.0 / data_variance) @ jacobian
fisher_covariance = np.linalg.inv(fisher)
fisher_std = np.sqrt(np.diag(fisher_covariance))

print("best fit:", np.round(best_fit, 4))
print("fisher std:", np.round(fisher_std, 4))
```

The linear option is also available for the same model:

```{code-cell} python
linear_difference = np.max(
    np.abs(predict(TRUTH) - predict(TRUTH, interpolation="linear"))
)
print(
    "max |Delta magnitude| between PCHIP and linear at the truth: "
    f"{linear_difference:.2e} mag"
)
```

## 4. MCMC posterior

We run a random-walk Metropolis--Hastings chain on the joint posterior. The
acceptance rate is adapted during burn-in and the stored samples are
after burn-in.

```{code-cell} python
sampler = MetropolisHastingsSampler(
    log_probability,
    x0=best_fit,
    proposal_cov=fisher_covariance * 0.25,
    burn_in=2000,
    adapt_scale=True,
)
result = sampler.sample(12000, rng=11)
posterior_mean = result.mean()
posterior_std = np.sqrt(np.diag(result.covariance()))

print("acceptance rate:", round(result.diagnostics["acceptance_rate"], 3))
print("posterior mean:", np.round(posterior_mean, 4))
print("posterior std :", np.round(posterior_std, 4))
print("truth         :", TRUTH)
```

The chain mixes along an age--mass--metallicity ridge, which is visible in
the corner plot; parallax and the five-band colour pattern break the ridge
enough to recover the injected parameters.

```{code-cell} python
fig, axes = plt.subplots(4, 1, figsize=(7.0, 5.4), sharex=True)
labels = (
    "log10(age / yr)",
    "initial mass [Msun]",
    "[Fe/H]",
    "parallax [mas]",
)
for ax, index, label in zip(axes, range(4), labels, strict=True):
    ax.plot(result.samples[:, index], linewidth=0.6, color="0.35")
    ax.axhline(TRUTH[index], color="tab:red", linestyle="--", label="truth")
    ax.set_ylabel(label, fontsize=8)
    ax.tick_params(labelsize=7)
axes[0].legend(fontsize=7)
axes[-1].set_xlabel("stored MCMC sample")
axes[0].set_title("Posterior chains after burn-in")
plt.tight_layout()
plt.show()
```

## 5. Corner plot

The corner plot shows the 1D marginal posteriors on the diagonal and the
68%/95% joint credible regions below the diagonal, with the injected truth
marked by a star. Titles report the posterior mean and standard deviation for
each parameter.

```{code-cell} python
def corner_plot(samples, truth_values, names):
    n_dim = samples.shape[1]
    fig, axes = plt.subplots(n_dim, n_dim, figsize=(8.4, 8.1))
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
                    color="#9ecae1",
                    alpha=0.45,
                    edgecolor="none",
                )
                ax.hist(
                    values,
                    bins=40,
                    density=True,
                    histtype="step",
                    color="#08519c",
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
                    f"{names[col]} = {mean:.3f} +/- {std:.3f}",
                    fontsize=8,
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
                    linewidths=0.9,
                )
                ax.plot(
                    [truth_values[col]],
                    [truth_values[row]],
                    marker="*",
                    color="#c53030",
                    markersize=9,
                    linestyle="none",
                )
                if row == n_dim - 1:
                    ax.set_xlabel(names[col], fontsize=8)
                if col == 0:
                    ax.set_ylabel(names[row], fontsize=8)
            ax.tick_params(labelsize=7)
    fig.suptitle("Posterior corner plot (photometry + parallax)", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    return fig


fig = corner_plot(result.samples, TRUTH, PARAM_NAMES)
plt.show()
```

The posterior recovers the truth within the quoted uncertainties. The
marginal widths are `0.16, 0.09, 0.17, 0.09` (age, mass, `[Fe/H]`, parallax)
for the run above; the local Fisher widths printed earlier are larger because
the model likelihood is curved along the age--mass ridge, which is exactly why
we sample the posterior instead of stopping at a quadratic approximation.

## 6. Isochrone crossing the observed error ellipse

Finally we synthesize an isochrone at the posterior median age for the
`[Fe/H] = -0.2` track set with the default PCHIP interpolation, convert it to
apparent magnitudes at the posterior median parallax, and compare it with the
observed star and its photometric error ellipse in the `(g - r, r)` colour--
magnitude diagram.

The covariance of `(g - r, r)` follows directly from independent band errors:

```text
Cov(g - r, r) = [[sigma_g^2 + sigma_r^2, -sigma_r^2],
                 [-sigma_r^2,             sigma_r^2]]
```

The right panel zooms on the star and shows how the isochrone passes through
the 68% error ellipse. The posterior predictive cloud (grey points) is drawn
for comparison.

```{code-cell} python
def error_ellipse(ax, mean, covariance, **kwargs):
    scale = np.sqrt(chi2.ppf(0.6827, 2))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    ellipse = Ellipse(
        xy=mean,
        width=2.0 * scale * np.sqrt(eigenvalues[0]),
        height=2.0 * scale * np.sqrt(eigenvalues[1]),
        angle=angle,
        **kwargs,
    )
    ax.add_patch(ellipse)
    return ellipse


age_percentiles = np.percentile(result.samples[:, 0], [16.0, 50.0, 84.0])
feh_plot = -0.2
tracks_plot = tracks_by_feh[feh_plot]
isochrones = [
    synthesize_isochrone(
        tracks_plot,
        log_age=float(age),
        eep_range=(1.0, 121.0),
        interpolation="pchip",
    )
    for age in age_percentiles
]
iso_median = isochrones[1]
iso_linear = synthesize_isochrone(
    tracks_plot,
    log_age=float(age_percentiles[1]),
    eep_range=(1.0, 121.0),
    interpolation="linear",
)
print(
    "max |Delta initial mass| between PCHIP and linear isochrones:",
    f"{np.max(np.abs(iso_median['initial_mass'] - iso_linear['initial_mass'])):.4f} Msun",
)

parallax_median = float(np.median(result.samples[:, 3]))
distance_modulus_median = 10.0 - 5.0 * np.log10(parallax_median)
mass_median = float(np.median(result.samples[:, 1]))


def isochrone_cmd(iso):
    absolute = photometry(
        iso["log_teff"],
        iso["log_g"],
        iso["log_l"],
        np.full(iso["log_teff"].shape, feh_plot),
        system=photometric_system,
        metallicity_kind="feh",
        bands=BANDS,
    )
    color = absolute.absolute_magnitudes["g"] - absolute.absolute_magnitudes["r"]
    r_mag = absolute.absolute_magnitudes["r"] + distance_modulus_median
    return color, r_mag


isochrone_curves = [isochrone_cmd(iso) for iso in isochrones]
iso_color, iso_r = isochrone_curves[1]
iso_mass = iso_median["initial_mass"]

c_obs = observed_magnitudes[1] - observed_magnitudes[2]
r_obs = observed_magnitudes[2]
cov_color_r = np.array(
    [
        [SIGMA_MAG[1] ** 2 + SIGMA_MAG[2] ** 2, -SIGMA_MAG[2] ** 2],
        [-SIGMA_MAG[2] ** 2, SIGMA_MAG[2] ** 2],
    ]
)
dense_mass = np.linspace(iso_mass.min(), iso_mass.max(), 600)
dense_iso = PchipCurve(iso_mass, np.column_stack([iso_color, iso_r]))(
    dense_mass
)
dense_color, dense_r = dense_iso[:, 0], dense_iso[:, 1]
difference = np.column_stack([dense_color - c_obs, dense_r - r_obs])
chi2_iso = np.einsum(
    "ni,ij,nj->n", difference, np.linalg.inv(cov_color_r), difference
)
closest = int(np.argmin(chi2_iso))
print(
    "closest isochrone point to the observed star: "
    f"initial_mass = {dense_mass[closest]:.3f} Msun, "
    f"Delta chi2 = {chi2_iso[closest]:.2f}"
)
print(f"posterior median initial mass = {mass_median:.3f} Msun")
```

```{code-cell} python
posterior_draws = result.samples[::20]
predicted_draws = predict(posterior_draws)
cloud_color = predicted_draws[:, 1] - predicted_draws[:, 2]
cloud_r = predicted_draws[:, 2]

fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), layout="constrained")
for ax in axes:
    ax.scatter(
        cloud_color,
        cloud_r,
        s=5,
        color="#b0b7c3",
        alpha=0.45,
        label="posterior draws",
    )
    for index in (0, 2):
        ax.plot(
            isochrone_curves[index][0],
            isochrone_curves[index][1],
            color="#9ecae1",
            linewidth=1.0,
        )
    ax.plot(dense_color, dense_r, color="#2c4a6b", linewidth=1.3, zorder=3)
    scatter = ax.scatter(
        iso_color,
        iso_r,
        c=iso_mass,
        cmap="viridis",
        s=13,
        zorder=4,
    )
    ax.errorbar(
        [c_obs],
        [r_obs],
        xerr=[np.sqrt(cov_color_r[0, 0])],
        yerr=[SIGMA_MAG[2]],
        fmt="o",
        color="#c53030",
        markersize=5,
        zorder=5,
        label="observed star",
    )
    error_ellipse(
        ax,
        [c_obs, r_obs],
        cov_color_r,
        facecolor="none",
        edgecolor="#c53030",
        linewidth=1.2,
        zorder=6,
    )
    ax.plot(
        [dense_color[closest]],
        [dense_r[closest]],
        marker="*",
        color="#dd6b20",
        markersize=10,
        linestyle="none",
        zorder=7,
        label="closest isochrone point",
    )
    ax.invert_yaxis()
    ax.set_xlabel("g - r [mag]")
    ax.set_ylabel("r [mag]")

axes[0].set_title("CMD: isochrone and posterior predictive cloud")
axes[0].legend(fontsize=7, loc="upper left")
axes[1].set_title("Zoom: isochrone crossing the 68% error ellipse")
axes[1].set_xlim(
    c_obs - 3.5 * np.sqrt(cov_color_r[0, 0]),
    c_obs + 3.5 * np.sqrt(cov_color_r[0, 0]),
)
axes[1].set_ylim(r_obs + 3.5 * SIGMA_MAG[2], r_obs - 3.5 * SIGMA_MAG[2])
fig.colorbar(
    scatter,
    ax=axes,
    label="initial mass [Msun]",
    fraction=0.035,
    pad=0.03,
)
plt.show()
```

The closest point on the isochrone has a mass consistent with the posterior
mass median and lies inside the 68% photometric error ellipse
(`Delta chi2 < 1`), which is the graphical counterpart of the corner plot's
mass--age constraint. The three light curves are the isochrones at the 16th,
50th and 84th percentiles of the posterior age, showing how the age
uncertainty shifts the track relative to the error ellipse.

## 7. Applying this to published model grids

For a real star, replace the synthetic tracks and BC table with published
jam products:

```python
from berliner.isochrones import load_mist_tracks, load_parsec_tracks
from berliner.observables import load_photometric_system

tracks = load_mist_tracks(
    "/path/to/jam/model_grid/mist_v2.5/feh_p000_afe_p0_vvcrit0.4.npz"
)
photometric_system = load_photometric_system(
    "LSST", source="mist", version="2.5", root="/path/to/berliner-data"
)
```

`forward_star`, `synthesize_isochrone` and `age_to_eep` all accept
`interpolation="pchip"` (default) and `interpolation="linear"`;
`Track.meta` carries the native composition so the BC evaluation and
likelihood stay consistent. For a full multi-metallicity or rotating grid,
build a `ModelGrid` over the native axes described in
{doc}`../development/native-dimensions` and reuse the same likelihood,
sampler, corner and CMD diagnostic structure. Correlated photometric errors,
extinction priors, and additional bandpasses enter the same covariance matrix
and parameter vector.
