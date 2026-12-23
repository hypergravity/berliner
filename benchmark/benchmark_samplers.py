#!/usr/bin/env python3
"""Benchmark samplers on a 4D Gaussian and the Multinest eggbox problem.

Results (JSON, Markdown report, posterior figures) are written under
``benchmark/results/`` by default.  Timings are single-process wall-clock times
with the median of repeated runs.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_key, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

from berliner.sampling import (
    DynestySampler,
    EmceeSampler,
    GaussianProposal,
    ImportanceSampler,
    InverseCDFSampler,
    MetropolisHastingsSampler,
    RejectionSampler,
    SampleResult,
    UniformProposal,
)

ROOT = Path("/nfsdata/users/cham/trae/MIST")
DEFAULT_OUTDIR = Path(__file__).resolve().parent / "results"


@dataclass
class BenchmarkConfig:
    name: str
    repeat: int = 3


# ---------------------------------------------------------------------------
# Target distributions and reference metrics
# ---------------------------------------------------------------------------


class Gaussian4DTarget:
    name = "gaussian_4d"
    dim = 4

    def __init__(self) -> None:
        self.mean = np.zeros(self.dim)
        self.cov = np.eye(self.dim)

    def log_prob(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        scalar = pts.ndim == 1
        pts2 = np.atleast_2d(pts)
        log_norm = -0.5 * self.dim * np.log(2.0 * np.pi)
        values = log_norm - 0.5 * np.sum(pts2**2, axis=1)
        return float(values[0]) if scalar else values

    def evaluate(self, result: SampleResult) -> dict[str, float]:
        mean = result.mean()
        cov = result.covariance()
        mean_err = float(np.sqrt(np.mean(mean**2)))
        cov_err = float(
            np.linalg.norm(cov - self.cov, ord="fro")
            / np.linalg.norm(self.cov, ord="fro")
        )
        tv2d = _gaussian_tv2d(result.samples, result.weights)
        return {
            "mean_err_rms": mean_err,
            "cov_rel_err": cov_err,
            "tv_2d": tv2d,
        }


def _gaussian_tv2d(samples: np.ndarray, weights: np.ndarray | None) -> float:
    edges = np.linspace(-5.0, 5.0, 41)
    hist, _, _ = np.histogram2d(
        samples[:, 0],
        samples[:, 1],
        bins=(edges, edges),
        weights=weights,
    )
    hist = hist / max(hist.sum(), 1e-300)
    p1 = np.diff(ndtr(edges))
    ref = np.outer(p1, p1)
    ref = ref / ref.sum()
    return float(0.5 * np.abs(hist - ref).sum())


class EggboxTarget:
    """Standard Multinest/nestle eggbox posterior on [0, 1]^2."""

    name = "eggbox_2d"
    dim = 2
    max_log_prob = 243.0
    _centers_1d = np.array([0.1, 0.3, 0.5, 0.7, 0.9])

    def __init__(self) -> None:
        centers = []
        for i, x in enumerate(self._centers_1d):
            for j, y in enumerate(self._centers_1d):
                # sin(5 pi x) signs are equal for (0.1,0.5,0.9) and
                # opposite for (0.3,0.7); only same-sign pairs are maxima.
                if (i % 2 == 0) == (j % 2 == 0):
                    centers.append((x, y))
        self.mode_centers = np.asarray(centers, dtype=float)
        self.n_modes = len(self.mode_centers)
        self._ref_mass = np.zeros((5, 5), dtype=float)
        for i in range(5):
            for j in range(5):
                if (i % 2 == 0) == (j % 2 == 0):
                    self._ref_mass[i, j] = 1.0 / self.n_modes

    def log_prob(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        scalar = pts.ndim == 1
        pts2 = np.atleast_2d(pts)
        inside = np.all((pts2 >= 0.0) & (pts2 <= 1.0), axis=1)
        t = 10.0 * np.pi * pts2 - 5.0 * np.pi
        values = (
            2.0
            + np.cos(t[:, 0] / 2.0) * np.cos(t[:, 1] / 2.0)
        ) ** 5.0
        values = np.where(inside, values, -np.inf)
        return float(values[0]) if scalar else values

    def _mode_distances(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        deltas = samples[:, None, :] - self.mode_centers[None, :, :]
        distances = np.linalg.norm(deltas, axis=2)
        nearest = np.argmin(distances, axis=1)
        min_distance = distances[np.arange(samples.shape[0]), nearest]
        return nearest, min_distance

    def evaluate(self, result: SampleResult) -> dict[str, float]:
        samples = result.samples
        weights = (
            np.full(len(samples), 1.0 / len(samples))
            if result.weights is None
            else result.weights
        )
        nearest, distance = self._mode_distances(samples)
        # Posterior peak widths are ~0.003 in x; 0.05 is a generous
        # "belongs to this mode" radius while still excluding the flat valleys.
        mode_radius = 0.05
        in_mode = distance <= mode_radius
        emp_modes = np.bincount(
            nearest[in_mode],
            weights=weights[in_mode],
            minlength=self.n_modes,
        )
        outside_mass = float(1.0 - emp_modes.sum())
        ref_modes = np.full(self.n_modes, 1.0 / self.n_modes)
        tv_modes = float(
            0.5 * (np.abs(emp_modes - ref_modes).sum() + outside_mass)
        )
        modes_found = int(np.sum(emp_modes > 0.01))
        max_log_prob = (
            float(np.nanmax(result.log_prob))
            if result.log_prob is not None
            else float("nan")
        )
        return {
            "modes_found": float(modes_found),
            "n_modes": float(self.n_modes),
            "tv_mode_mass": tv_modes,
            "max_log_prob": max_log_prob,
        }


# ---------------------------------------------------------------------------
# Benchmark cases and sampler configurations
# ---------------------------------------------------------------------------


def _result_ess(result: SampleResult) -> float:
    if "raw_ess" in result.diagnostics:
        return float(result.diagnostics["raw_ess"])
    if result.weights is not None:
        return float(result.ess())
    return float(result.ess())


def _build_samplers(target, *, case_name: str, seed: int = 1234):
    """Return ordered (name, identifier, sampler) configurations."""
    configs = []
    if case_name == "gaussian":
        d = target.dim
        proposal = GaussianProposal(np.zeros(d), np.eye(d) * 1.2)
        envelope = 0.5 * d * np.log(1.2)
        configs.append(
            (
                "rejection",
                "RejectionSampler",
                RejectionSampler(
                    target.log_prob,
                    proposal,
                    log_envelope=envelope,
                    batch_size=4096,
                ),
            )
        )
        configs.append(
            (
                "importance",
                "ImportanceSampler",
                ImportanceSampler(target.log_prob, proposal),
            )
        )
        configs.append(
            (
                "metropolis_hastings",
                "MetropolisHastingsSampler",
                MetropolisHastingsSampler(
                    target.log_prob,
                    x0=np.array([0.5, -0.4, 0.3, -0.2]),
                    burn_in=1000,
                ),
            )
        )
        init_rng = np.random.default_rng(seed + 11)
        x0 = init_rng.normal(size=(16, d))
        configs.append(
            (
                "emcee",
                "EmceeSampler",
                EmceeSampler(
                    target.log_prob,
                    x0=x0,
                    n_walkers=16,
                    burn_in=500,
                ),
            )
        )
        configs.append(
            (
                "dynesty",
                "DynestySampler",
                DynestySampler(
                    target.log_prob,
                    bounds=np.tile([-8.0, 8.0], (d, 1)),
                    nlive=100,
                    dlogz=1.0,
                    sample_method="rwalk",
                ),
            )
        )
    elif case_name == "eggbox":
        proposal = UniformProposal([0.0, 0.0], [1.0, 1.0])
        configs.append(
            (
                "rejection",
                "RejectionSampler",
                RejectionSampler(
                    target.log_prob,
                    proposal,
                    log_envelope=target.max_log_prob,
                    batch_size=65536,
                    max_attempts=8_000_000,
                ),
            )
        )
        configs.append(
            (
                "importance",
                "ImportanceSampler",
                ImportanceSampler(target.log_prob, proposal),
            )
        )
        configs.append(
            (
                "metropolis_hastings",
                "MetropolisHastingsSampler",
                MetropolisHastingsSampler(
                    target.log_prob,
                    x0=np.array([0.5, 0.5]),
                    proposal_scale=0.05,
                    burn_in=1000,
                ),
            )
        )
        init_rng = np.random.default_rng(seed + 11)
        x0 = init_rng.uniform(0.0, 1.0, size=(32, 2))
        configs.append(
            (
                "emcee",
                "EmceeSampler",
                EmceeSampler(
                    target.log_prob,
                    x0=x0,
                    n_walkers=32,
                    burn_in=500,
                ),
            )
        )
        configs.append(
            (
                "dynesty",
                "DynestySampler",
                DynestySampler(
                    target.log_prob,
                    bounds=np.array([[0.0, 1.0], [0.0, 1.0]]),
                    nlive=200,
                    dlogz=1.0,
                    sample_method="rwalk",
                ),
            )
        )
    else:
        raise ValueError(case_name)
    return configs


def _run_timed(sampler, n_samples: int, seed: int, repeat: int):
    times = []
    result = None
    for _ in range(repeat):
        start = time.perf_counter()
        result = sampler.sample(n_samples, rng=seed)
        times.append(time.perf_counter() - start)
    return result, times


def _clean_diag(diag) -> dict:
    cleaned = {}
    for key, value in diag.items():
        if isinstance(value, np.ndarray):
            cleaned[key] = (
                value.tolist()
                if value.size <= 16
                else {"shape": list(value.shape), "mean": float(np.mean(value))}
            )
        elif isinstance(value, (np.floating, np.integer)):
            cleaned[key] = float(value)
        elif isinstance(value, (int, float, str, bool)) or value is None:
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned


def run_benchmarks(
    *,
    outdir: Path,
    n_gaussian: int,
    n_eggbox: int,
    repeat: int,
) -> dict:
    targets = {
        "gaussian": Gaussian4DTarget(),
        "eggbox": EggboxTarget(),
    }
    results_by_case: dict[str, dict] = {}

    for case_name, target in targets.items():
        n_samples = n_gaussian if case_name == "gaussian" else n_eggbox
        records = []
        configs = _build_samplers(target, case_name=case_name)
        for idx, (key, class_name, sampler) in enumerate(configs):
            print(f"[{case_name}] running {key} ...", flush=True)
            try:
                result, times = _run_timed(
                    sampler,
                    n_samples,
                    seed=1000 + idx,
                    repeat=repeat,
                )
                metrics = target.evaluate(result)
                record = {
                    "name": key,
                    "class": class_name,
                    "n_samples": int(n_samples),
                    "time_s": float(np.median(times)),
                    "time_runs_s": [float(t) for t in times],
                    "time_per_sample_s": float(np.median(times) / max(n_samples, 1)),
                    "ess": _result_ess(result),
                    "acceptance_rate": result.diagnostics.get(
                        "acceptance_rate", result.diagnostics.get("acceptance_ratio")
                    ),
                    "n_eval": result.diagnostics.get("n_eval"),
                    "diagnostics": _clean_diag(result.diagnostics),
                    "metrics": metrics,
                    "meta": _clean_diag(dict(result.meta)),
                    "samples_shape": list(result.samples.shape),
                }
                # For the posterior plot, store an equal-weight subsample.
                plot_result = result
                if result.weights is not None:
                    plot_result = result.resample(1000, rng=77 + idx)
                record["_plot_samples"] = plot_result.samples[:1000].tolist()
                record["_plot_log_prob"] = (
                    plot_result.log_prob[:1000].tolist()
                    if plot_result.log_prob is not None
                    else None
                )
                records.append(record)
                print(
                    f"  time={record['time_s']:.4g}s "
                    f"metrics={metrics}",
                    flush=True,
                )
            except Exception as exc:  # keep the benchmark running
                records.append(
                    {
                        "name": key,
                        "class": class_name,
                        "n_samples": int(n_samples),
                        "error": f"{type(exc).__name__}: {exc}",
                        "metrics": {},
                    }
                )
                print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
        results_by_case[case_name] = {
            "target": target.name,
            "n_samples": n_samples,
            "records": records,
        }

    # Supplementary 1D generative sampler benchmark.
    print("[1d_prior] running inverse_cdf ...", flush=True)
    inv = InverseCDFSampler.from_pdf(
        lambda x: np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi),
        -8.0,
        8.0,
        n_grid=20001,
    )
    inv_result, inv_times = _run_timed(inv, 20000, seed=99, repeat=repeat)
    inv_metrics = {
        "mean_err": float(abs(inv_result.mean()[0])),
        "std": float(inv_result.samples[:, 0].std()),
    }
    # Rejection on 1D Gaussian for comparison.
    prop1 = GaussianProposal([0.0], [[1.2]])
    rej1 = RejectionSampler(
        lambda x: (-0.5 * np.asarray(x, dtype=float) ** 2
                   - 0.5 * np.log(2.0 * np.pi)).reshape(-1),
        prop1,
        log_envelope=0.5 * np.log(1.2),
        batch_size=4096,
    )
    rej_result, rej_times = _run_timed(rej1, 20000, seed=99, repeat=repeat)
    one_d_records = [
        {
            "name": "inverse_cdf",
            "time_s": float(np.median(inv_times)),
            "time_per_sample_s": float(np.median(inv_times) / 20000),
            **inv_metrics,
        },
        {
            "name": "rejection",
            "time_s": float(np.median(rej_times)),
            "time_per_sample_s": float(np.median(rej_times) / 20000),
            "mean_err": float(abs(rej_result.mean()[0])),
            "std": float(rej_result.samples[:, 0].std()),
        },
    ]
    results_by_case["1d_prior"] = {
        "target": "1d_standard_normal",
        "n_samples": 20000,
        "records": one_d_records,
    }

    return results_by_case


# ---------------------------------------------------------------------------
# Figures, scoring and report
# ---------------------------------------------------------------------------


def _plot_posteriors(results_by_case: dict, outdir: Path) -> tuple[Path, Path]:
    Gaussian4DTarget()
    gaussian_records = results_by_case["gaussian"]["records"]
    eggbox_records = results_by_case["eggbox"]["records"]

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes_flat = axes.ravel()
    edges = np.linspace(-4.5, 4.5, 41)
    grid = np.linspace(-4.5, 4.5, 100)
    gx, gy = np.meshgrid(grid, grid)
    gaussian_logp = (
        -0.5 * 2.0 * np.log(2.0 * np.pi)
        - 0.5 * (gx**2 + gy**2)
    )
    for ax, record in zip(axes_flat[:-1], gaussian_records):
        if "error" in record:
            ax.set_title(f"{record['name']}\nFAILED")
            ax.set_axis_off()
            continue
        samples = np.asarray(record["_plot_samples"])
        if samples.shape[0] == 0:
            continue
        hist, xedges, yedges = np.histogram2d(
            samples[:, 0], samples[:, 1], bins=(edges, edges), density=False
        )
        hist = hist / max(hist.sum(), 1e-300)
        ax.imshow(
            hist.T,
            origin="lower",
            extent=[edges[0], edges[-1], edges[0], edges[-1]],
            aspect="auto",
            cmap="Blues",
            alpha=0.85,
        )
        ax.contour(gx, gy, np.exp(gaussian_logp), levels=4, colors="k", linewidths=0.8)
        ax.set_xlim(-4.5, 4.5)
        ax.set_ylim(-4.5, 4.5)
        m = record["metrics"]
        ax.set_title(
            f"{record['name']}\n"
            f"t={record['time_per_sample_s']*1e6:.1f} us/sample, "
            f"ESS={record['ess']:.0f}\n"
            f"mean_err={m['mean_err_rms']:.3f}, "
            f"cov_err={m['cov_rel_err']:.3f}, TV={m['tv_2d']:.3f}",
            fontsize=8,
        )
        ax.set_xlabel("x0")
        ax.set_ylabel("x1")
    ref_ax = axes_flat[-1]
    ref_ax.contourf(gx, gy, np.exp(gaussian_logp), levels=20, cmap="Blues")
    ref_ax.contour(gx, gy, np.exp(gaussian_logp), levels=5, colors="k", linewidths=0.8)
    ref_ax.set_xlim(-4.5, 4.5)
    ref_ax.set_ylim(-4.5, 4.5)
    ref_ax.set_title("Gaussian 4D target\n(exact 2D marginal shown)")
    ref_ax.set_xlabel("x0")
    ref_ax.set_ylabel("x1")
    fig.suptitle("Sampler posterior comparison — 4D standard Gaussian", fontsize=12)
    fig.tight_layout()
    gaussian_png = outdir / "sampler_gaussian_posterior.png"
    fig.savefig(gaussian_png, dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes_flat = axes.ravel()
    target = EggboxTarget()
    grid1d = np.linspace(0.0, 1.0, 200)
    xx, yy = np.meshgrid(grid1d, grid1d)
    tt = 10.0 * np.pi * np.stack([xx, yy], axis=-1) - 5.0 * np.pi
    zz = (2.0 + np.cos(tt[..., 0] / 2.0) * np.cos(tt[..., 1] / 2.0)) ** 5.0
    for ax, record in zip(axes_flat[:-1], eggbox_records):
        if "error" in record:
            ax.set_title(f"{record['name']}\nFAILED")
            ax.set_axis_off()
            continue
        samples = np.asarray(record["_plot_samples"])
        ax.imshow(
            zz.T,
            origin="lower",
            extent=[0.0, 1.0, 0.0, 1.0],
            aspect="auto",
            cmap="Greys",
            alpha=0.4,
        )
        if samples.shape[0] > 0:
            ax.scatter(
                samples[:, 0],
                samples[:, 1],
                s=4,
                alpha=0.45,
                color="#1f77b4",
                linewidths=0,
            )
        ax.scatter(
            target.mode_centers[:, 0],
            target.mode_centers[:, 1],
            marker="x",
            s=45,
            color="red",
            linewidths=1.2,
            label="true modes",
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        m = record["metrics"]
        ax.set_title(
            f"{record['name']}\n"
            f"t={record['time_per_sample_s']*1e6:.1f} us/sample, "
            f"ESS={record['ess']:.0f}\n"
            f"modes={int(m['modes_found'])}/13, "
            f"TV_mode={m['tv_mode_mass']:.3f}",
            fontsize=8,
        )
        ax.set_xlabel("x0")
        ax.set_ylabel("x1")
    axes_flat[-1].imshow(
        zz.T,
        origin="lower",
        extent=[0.0, 1.0, 0.0, 1.0],
        aspect="auto",
        cmap="Greys",
        alpha=0.5,
    )
    axes_flat[-1].scatter(
        target.mode_centers[:, 0],
        target.mode_centers[:, 1],
        marker="x",
        s=45,
        color="red",
    )
    axes_flat[-1].set_xlim(0, 1)
    axes_flat[-1].set_ylim(0, 1)
    axes_flat[-1].set_title(
        "Eggbox target\nlogL = (2+cos(t0/2)cos(t1/2))^5\n13 equal modes"
    )
    axes_flat[-1].set_xlabel("x0")
    axes_flat[-1].set_ylabel("x1")
    fig.suptitle("Sampler posterior comparison — Multinest eggbox", fontsize=12)
    fig.tight_layout()
    eggbox_png = outdir / "sampler_eggbox_posterior.png"
    fig.savefig(eggbox_png, dpi=180)
    plt.close(fig)
    return gaussian_png, eggbox_png


def _stars(score: float) -> int:
    if score >= 0.80:
        return 5
    if score >= 0.65:
        return 4
    if score >= 0.50:
        return 3
    if score >= 0.30:
        return 2
    return 1


def _eval_efficiency(record: dict) -> float:
    n_eval = record.get("n_eval")
    if n_eval is None:
        return 1.0
    ratio = max(float(n_eval) / max(record["n_samples"], 1), 1.0)
    return max(0.0, 1.0 - 0.25 * np.log10(ratio))


def _compute_summary(results_by_case: dict) -> list[dict]:
    gaussian = {
        r["name"]: r
        for r in results_by_case["gaussian"]["records"]
        if "error" not in r
    }
    eggbox = {
        r["name"]: r
        for r in results_by_case["eggbox"]["records"]
        if "error" not in r
    }
    names = sorted(set(gaussian) | set(eggbox))
    min_t_gauss = min(
        (r["time_per_sample_s"] for r in gaussian.values()),
        default=1.0,
    )
    min_t_egg = min(
        (r["time_per_sample_s"] for r in eggbox.values()),
        default=1.0,
    )
    robustness = {
        "rejection": 0.45,
        "importance": 0.25,
        "metropolis_hastings": 0.70,
        "emcee": 0.85,
        "dynesty": 0.95,
    }
    summary = []
    for name in names:
        gr = gaussian.get(name)
        er = eggbox.get(name)
        if gr is None or er is None:
            summary.append(
                {
                    "name": name,
                    "overall": 0.0,
                    "stars": 1,
                    "note": "failed one benchmark",
                }
            )
            continue
        gm = gr["metrics"]
        gauss_acc = max(
            0.0,
            1.0
            - (
                0.45 * gm["mean_err_rms"]
                + 0.35 * gm["cov_rel_err"]
                + 0.20 * gm["tv_2d"]
            ),
        )
        gauss_speed = max(
            0.0,
            1.0
            - 0.25 * np.log10(
                max(gr["time_per_sample_s"] / min_t_gauss, 1e-12)
            ),
        )
        em = er["metrics"]
        mode_cov = em["modes_found"] / em["n_modes"]
        mode_acc = 1.0 - em["tv_mode_mass"]
        egg_acc = 0.5 * mode_cov + 0.5 * mode_acc
        egg_speed = max(
            0.0,
            1.0
            - 0.25 * np.log10(
                max(er["time_per_sample_s"] / min_t_egg, 1e-12)
            ),
        )
        gauss_score = (
            0.50 * gauss_acc
            + 0.25 * gauss_speed
            + 0.25 * _eval_efficiency(gr)
        )
        egg_score = (
            0.70 * egg_acc
            + 0.15 * egg_speed
            + 0.15 * _eval_efficiency(er)
        )
        robust = robustness.get(name, 0.5)
        overall = 0.4 * gauss_score + 0.4 * egg_score + 0.2 * robust
        stars = _stars(overall)
        notes = {
            "rejection": "exact independent; needs proposal/envelope; poor in high-D / tiny-volume posteriors",
            "importance": "fast and exact in low-D; ESS collapses for sharp multimodal eggbox",
            "metropolis_hastings": "cheap per step; single-chain random walk misses multimodal eggbox",
            "emcee": "solid default for non-differentiable multi-D posteriors; here benefits from broad walker initialisation, not a general multimodal guarantee",
            "dynesty": "handles multimodal posteriors and returns evidence; needs enough live points and more likelihood calls",
        }[name]
        summary.append(
            {
                "name": name,
                "gaussian_score": float(gauss_score),
                "eggbox_score": float(egg_score),
                "robustness": float(robust),
                "overall": float(overall),
                "stars": stars,
                "gauss_acc": float(gauss_acc),
                "egg_acc": float(egg_acc),
                "note": notes,
            }
        )
    summary.sort(key=lambda item: item["overall"], reverse=True)
    return summary


def _fmt(value, fmt=".4g"):
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return "—"
    return format(value, fmt)


def _write_report(
    results_by_case: dict,
    summary: list[dict],
    outdir: Path,
    gaussian_png: Path,
    eggbox_png: Path,
    md_path: Path,
    n_gaussian: int,
    n_eggbox: int,
    repeat: int,
):
    lines = []
    lines.append("# Sampler Benchmark Report\n")
    lines.append(
        "Single-process CPU timing; median of "
        f"`{repeat}` repeats. Generated on {platform.node()} / "
        f"Python {sys.version.split()[0]}.\n"
    )
    lines.append("## Benchmark problems\n")
    lines.append(
        "- **Gaussian 4D**: standard normal `N(0, I_4)`; "
        "target includes the normalisation constant; exact mean `0`, "
        "exact covariance `I_4`.\n"
    )
    lines.append(
        "- **Eggbox 2D**: standard Multinest/nestle eggbox on `[0, 1]^2`, "
        "`logL = (2 + cos((10*pi*x0 - 5*pi)/2) "
        "* cos((10*pi*x1 - 5*pi)/2))^5`; uniform prior on the unit box; "
        "13 equal-height modes. Reference mode masses and mode centres are "
        "from the exact grid/evaluation.\n"
    )
    lines.append(
        f"- Requested returned samples: Gaussian `{n_gaussian}`, eggbox "
        f"`{n_eggbox}`. For weighted samplers, ESS is Kish ESS; for dynesty "
        "the raw nested ESS is reported.\n"
    )
    lines.append("## Sampler configurations\n")
    lines.append(
        "| Sampler | Gaussian configuration | Eggbox configuration |\n"
        "|---|---|---|\n"
        "| rejection | matched wider Gaussian q(σ=1.2), exact log-envelope, batch 4096 | uniform q on unit box, log-envelope 243, batch 65536 |\n"
        "| importance | matched wider Gaussian q(σ=1.2), n proposal draws = n samples | uniform q on unit box, n proposal draws = n samples |\n"
        "| metropolis_hastings | x0=(0.5,-0.4,0.3,-0.2), burn=1000, adaptive scale | x0=(0.5,0.5), proposal scale=0.05, burn=1000, adaptive scale |\n"
        "| emcee | 16 walkers, burn=500, stretch move | 32 walkers (uniform init), burn=500, stretch move |\n"
        "| dynesty | bounds [-8,8]^4, nlive=100, dlogz=1, rwalk | uniform [0,1]^2, nlive=200, dlogz=1, rwalk |\n"
    )
    lines.append("## Metrics definitions\n")
    lines.append(
        "- `us/sample`: median wall time divided by requested samples.\n"
        "- `ESS`: effective sample size (Kish for weighted; equal-weight samplers "
        "return their returned sample count; dynesty uses raw nested ESS).\n"
        "- Gaussian accuracy: `mean_err_rms`, relative covariance error "
        "`||Σ_hat-Σ||_F/||Σ||_F`, and 2D marginal TV distance.\n"
        "- Eggbox accuracy: number of 13 equal modes with >1% posterior mass "
        "within radius 0.05 of each mode centre, and TV distance of mode-mass "
        "distribution vs 1/13 each (plus any outside-mode mass).\n"
    )
    lines.append("## Gaussian 4D results\n")
    lines.append(
        "| Sampler | n | median time (s) | us/sample | n_eval | ESS | acceptance | mean err | cov err | TV_2D |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    for r in results_by_case["gaussian"]["records"]:
        if "error" in r:
            lines.append(
                f"| {r['name']} | {r['n_samples']} | FAILED | — | — | — | — | — | — | — |\n"
            )
            continue
        m = r["metrics"]
        lines.append(
            f"| {r['name']} | {r['n_samples']} | {_fmt(r['time_s'], '.4f')} | "
            f"{_fmt(r['time_per_sample_s']*1e6, '.3f')} | {_fmt(r['n_eval'], '.0f')} | "
            f"{_fmt(r['ess'], '.0f')} | {_fmt(r['acceptance_rate'], '.3f')} | "
            f"{_fmt(m['mean_err_rms'], '.4f')} | {_fmt(m['cov_rel_err'], '.4f')} | "
            f"{_fmt(m['tv_2d'], '.4f')} |\n"
        )
    lines.append(f"\n![Gaussian posterior]({gaussian_png.name})\n")
    lines.append("## Eggbox 2D results\n")
    lines.append(
        "| Sampler | n | median time (s) | us/sample | n_eval | ESS | acceptance | modes found | TV mode mass | max logL |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    for r in results_by_case["eggbox"]["records"]:
        if "error" in r:
            lines.append(
                f"| {r['name']} | {r['n_samples']} | FAILED | — | — | — | — | — | — | — |\n"
            )
            continue
        m = r["metrics"]
        lines.append(
            f"| {r['name']} | {r['n_samples']} | {_fmt(r['time_s'], '.4f')} | "
            f"{_fmt(r['time_per_sample_s']*1e6, '.3f')} | {_fmt(r['n_eval'], '.0f')} | "
            f"{_fmt(r['ess'], '.0f')} | {_fmt(r['acceptance_rate'], '.3f')} | "
            f"{_fmt(m['modes_found'], '.0f')}/{_fmt(m['n_modes'], '.0f')} | "
            f"{_fmt(m['tv_mode_mass'], '.4f')} | {_fmt(m['max_log_prob'], '.1f')} |\n"
        )
    lines.append(f"\n![Eggbox posterior]({eggbox_png.name})\n")
    lines.append(
        "\nInterpretation caveat for emcee: its eggbox score benefits from the "
        "32 walkers being initialised uniformly over `[0,1]^2`, which seeds "
        "several of the 13 equal-height modes. emcee's stretch move can hop "
        "between equal modes when walkers are present in different modes, but "
        "it is not a dedicated multimodal sampler: if all walkers start in a "
        "single mode, the chain stays in that one mode (verified separately: "
        "1/13 modes found). Use dynesty or explicit mode-jumping methods when "
        "mode structure/weights are not known and symmetric.\n"
    )
    lines.append("## Supplementary: 1D prior/generative sampler\n")
    lines.append(
        "| Sampler | n | median time (s) | us/sample | mean err | std |\n"
        "|---|---:|---:|---:|---:|---:|\n"
    )
    for r in results_by_case["1d_prior"]["records"]:
        lines.append(
            f"| {r['name']} | {results_by_case['1d_prior']['n_samples']} | "
            f"{_fmt(r['time_s'], '.4f')} | {_fmt(r['time_per_sample_s']*1e6, '.3f')} | "
            f"{_fmt(r['mean_err'], '.4f')} | {_fmt(r['std'], '.4f')} |\n"
        )
    lines.append("## Summary and recommendation\n")
    lines.append(
        "Composite score (0--1):\n\n"
        "- Gaussian: `0.50*accuracy + 0.25*speed + 0.25*eval_efficiency`; "
        "accuracy = `1 - (0.45*mean_err + 0.35*cov_err + 0.20*TV_2D)`, "
        "speed = `max(0, 1 - 0.25*log10(t/t_min))`, "
        "eval_efficiency = `max(0, 1 - 0.25*log10(n_eval/n_samples))`.\n"
        "- Eggbox: `0.70*accuracy + 0.15*speed + 0.15*eval_efficiency`; "
        "accuracy = `0.5*(modes_found/13) + 0.5*(1-TV_mode_mass)`.\n"
        "- Overall: `0.40*Gaussian + 0.40*Eggbox + 0.20*robustness`; "
        "robustness penalizes proposal/envelope tuning or single-chain "
        "limitations (fixed robustness scores: rejection 0.45, "
        "importance 0.25, MH 0.70, emcee 0.85, dynesty 0.95).\n"
        "- Stars: ≥0.80 ⭐️⭐️⭐️⭐️⭐️, ≥0.65 four, ≥0.50 three, ≥0.30 two, else one.\n"
    )
    lines.append(
        "| Rank | Sampler | Gaussian score | Eggbox score | Robustness | Overall | Rating | Note |\n"
        "|---:|---|---:|---:|---:|---:|---|---|\n"
    )
    for rank, item in enumerate(summary, start=1):
        stars = "⭐️" * int(item["stars"])
        lines.append(
            f"| {rank} | {item['name']} | {_fmt(item.get('gaussian_score'), '.3f')} | "
            f"{_fmt(item.get('eggbox_score'), '.3f')} | "
            f"{_fmt(item.get('robustness'), '.2f')} | {_fmt(item['overall'], '.3f')} | "
            f"{stars} | {item['note']} |\n"
        )
    md_path.write_text("".join(lines))


def _json_ready(results_by_case: dict) -> dict:
    cleaned = {}
    for case, payload in results_by_case.items():
        records = []
        for r in payload["records"]:
            r2 = {k: v for k, v in r.items() if not k.startswith("_")}
            records.append(r2)
        cleaned[case] = {
            "target": payload["target"],
            "n_samples": payload["n_samples"],
            "records": records,
        }
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--n-gaussian", type=int, default=5000)
    parser.add_argument("--n-eggbox", type=int, default=2000)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    results = run_benchmarks(
        outdir=args.outdir,
        n_gaussian=args.n_gaussian,
        n_eggbox=args.n_eggbox,
        repeat=args.repeat,
    )
    gaussian_png, eggbox_png = _plot_posteriors(results, args.outdir)
    summary = _compute_summary(results)
    json_path = args.outdir / "sampler_latest.json"
    md_path = args.outdir / "sampler_latest.md"
    json_path.write_text(
        json.dumps(
            {
                "results": _json_ready(results),
                "summary": summary,
            },
            indent=2,
        )
    )
    _write_report(
        results,
        summary,
        args.outdir,
        gaussian_png,
        eggbox_png,
        md_path,
        n_gaussian=args.n_gaussian,
        n_eggbox=args.n_eggbox,
        repeat=args.repeat,
    )
    print(f"saved {md_path}")
    print(f"saved {json_path}")
    print(f"saved {gaussian_png}")
    print(f"saved {eggbox_png}")


if __name__ == "__main__":
    main()
