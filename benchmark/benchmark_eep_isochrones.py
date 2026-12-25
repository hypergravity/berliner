#!/usr/bin/env python3
"""Validate versioned EEP conventions and compare synthesized vs published isochrones.

The benchmark loads solar-composition tracks for MIST v1.2, MIST v2.5,
PARSEC v1.2s and PARSEC v2.0, checks the versioned primary-anchor definitions
and line-element metric, synthesizes an isochrone at ``log_age=9`` with the
default PCHIP contour interpolation, and compares it with the corresponding
published isochrone.

Tasks run in parallel with joblib; ``--n-jobs auto`` chooses the number of
currently idle CPUs from the process affinity and the system load average.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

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
from joblib import Parallel, delayed

from berliner.coordinates.eep import (
    compute_metric_distance,
    get_eep_spec,
    validate_primary_events,
)
from berliner.data import mist_tracks_jam_path
from berliner.isochrones import (
    load_mist_tracks,
    load_parsec_tracks,
    synthesize_isochrone,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path("/nfsdata/users/cham/trae/berliner-data")
DEFAULT_MIST_DOCKER_ROOT = Path("/nfsdata/users/cham/trae/MIST/docker")
DEFAULT_OUTDIR = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class ModelSpec:
    """One model/version entry in the benchmark."""

    name: str
    family: str
    version: str
    eep_spec: str
    track_source: Path
    published_source: Path
    published_member: str | None
    published_format: str
    iso_cache_name: str


def _idle_cpu_count() -> int:
    """Estimate currently idle CPUs from affinity and load average."""
    try:
        total = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - non-Linux fallback
        total = os.cpu_count() or 1
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):  # pragma: no cover - fallback
        load = 0.0
    return max(1, int(total - math.ceil(load)))


def _resolve_n_jobs(value: str, n_tasks: int) -> int:
    """Resolve the CLI n_jobs value to a positive worker count."""
    if value == "auto":
        return max(1, min(_idle_cpu_count(), n_tasks))
    n_jobs = int(value)
    if n_jobs <= 0:
        raise ValueError("n_jobs must be 'auto' or a positive integer")
    return min(n_jobs, n_tasks)


def _track_columns(track: Any) -> dict[str, np.ndarray]:
    """Return a track as a plain column mapping for coordinate utilities."""
    return {
        name: np.asarray(track[name], dtype=float) for name in track.colnames
    }


def _check_eep_scheme(
    tracks: Sequence[Any],
    spec_name: str,
) -> dict[str, Any]:
    """Check primary anchors, sequential EEP and metric consistency."""
    spec = get_eep_spec(spec_name)
    sequential = 0
    anchor_pass = 0
    anchor_issue_examples: list[str] = []
    n_segments = 0
    nonmonotonic = 0
    residuals: list[float] = []
    segment_residuals: dict[str, list[float]] = {}
    for track in tracks:
        columns = _track_columns(track)
        eep = columns["eep"]
        n_rows = eep.size
        if np.array_equal(eep, np.arange(1.0, n_rows + 1.0)):
            sequential += 1
        events = {
            name: anchor - 1
            for name, anchor in spec.anchors.items()
            if anchor <= n_rows
        }
        if len(events) >= 2:
            issues = validate_primary_events(columns, events, spec=spec)
            if not issues:
                anchor_pass += 1
            elif len(anchor_issue_examples) < 5:
                anchor_issue_examples.append(
                    f"mass {track.initial_mass:g}: {issues[0]}"
                )
        anchors = sorted(
            (anchor, name)
            for name, anchor in spec.anchors.items()
            if anchor <= eep[-1]
        )
        for (lo_eep, lo_name), (hi_eep, hi_name) in zip(
            anchors[:-1], anchors[1:], strict=True
        ):
            lo = int(np.searchsorted(eep, lo_eep))
            hi = int(np.searchsorted(eep, hi_eep))
            if hi <= lo:
                continue
            segment = {
                name: values[lo : hi + 1] for name, values in columns.items()
            }
            distance = compute_metric_distance(
                segment, spec.metric, spec=spec
            )
            if not np.all(np.isfinite(distance)):
                continue
            steps = np.diff(distance)
            tolerance = 1.0e-12 * np.maximum(np.abs(distance[1:]), 1.0)
            if np.any(steps < -tolerance):
                nonmonotonic += 1
            span = distance[-1] - distance[0]
            if span <= 0.0:
                continue
            n_segments += 1
            metric_coord = (distance - distance[0]) / span
            eep_coord = (segment["eep"] - lo_eep) / (hi_eep - lo_eep)
            residual = float(np.max(np.abs(metric_coord - eep_coord)))
            residuals.append(residual)
            segment_residuals.setdefault(
                f"{lo_name}->{hi_name}", []
            ).append(residual)
    residual_array = np.asarray(residuals, dtype=float)
    segment_medians = {
        name: float(np.median(values))
        for name, values in sorted(segment_residuals.items())
    }
    return {
        "n_tracks": len(tracks),
        "sequential_eep_tracks": sequential,
        "primary_anchor_pass": anchor_pass,
        "primary_anchor_issue_examples": anchor_issue_examples,
        "n_metric_segments": n_segments,
        "nonmonotonic_metric_segments": nonmonotonic,
        "metric_residual_median": (
            float(np.median(residual_array))
            if residual_array.size
            else float("nan")
        ),
        "metric_residual_p95": (
            float(np.percentile(residual_array, 95))
            if residual_array.size
            else float("nan")
        ),
        "metric_residual_max": (
            float(np.max(residual_array))
            if residual_array.size
            else float("nan")
        ),
        "metric_residual_median_by_segment": segment_medians,
    }


def _parse_mist_iso_lines(lines: Sequence[str], log_age: float) -> dict[str, np.ndarray]:
    """Select one MIST theoretical isochrone block from text lines."""
    headers = [
        index
        for index, line in enumerate(lines)
        if line.startswith("# EEP ")
    ]
    best: tuple[float, dict[str, np.ndarray]] | None = None
    for start in headers:
        column_names = lines[start][1:].split()
        rows: list[list[float]] = []
        cursor = start + 1
        while cursor < len(lines) and not lines[cursor].startswith("#"):
            if lines[cursor].strip():
                tokens = lines[cursor].split()
                if len(tokens) == len(column_names):
                    rows.append([float(token) for token in tokens])
            cursor += 1
        if not rows:
            continue
        array = np.asarray(rows, dtype=float)
        if array.shape[1] != len(column_names):
            continue
        block_age = float(np.median(array[:, 1]))
        difference = abs(block_age - log_age)
        if best is None or difference < best[0]:
            columns = {
                name: array[:, index]
                for index, name in enumerate(column_names)
            }
            best = (
                difference,
                {
                    "initial_mass": columns["initial_mass"],
                    "log_teff": columns["log_Teff"],
                    "log_l": columns["log_L"],
                    "log_g": columns["log_g"],
                    "log_age": columns["log10_isochrone_age_yr"],
                },
            )
    if best is None:
        raise ValueError("MIST isochrone text contains no isochrone block")
    return best[1]


def _read_mist_published_iso(
    spec: ModelSpec,
    log_age: float,
    *,
    cache_dir: Path | None,
) -> dict[str, np.ndarray]:
    """Read one MIST published isochrone from cache or tar.xz archive."""
    if cache_dir is not None:
        cached = cache_dir / spec.iso_cache_name
        if cached.is_file():
            with cached.open("r") as handle:
                return _parse_mist_iso_lines(handle.read().splitlines(), log_age)
    assert spec.published_member is not None
    with tarfile.open(spec.published_source, "r|xz") as archive:
        for member in archive:
            if member.name != spec.published_member:
                continue
            handle = archive.extractfile(member)
            if handle is None:
                break
            text = handle.read().decode()
            return _parse_mist_iso_lines(text.splitlines(), log_age)
    raise FileNotFoundError(
        f"member {spec.published_member!r} not found in "
        f"{spec.published_source}"
    )


def _parse_parsec_iso_lines(
    lines: Sequence[str],
    log_age: float,
) -> dict[str, np.ndarray]:
    """Select one PARSEC CMD isochrone block from text lines."""
    headers = [
        index
        for index, line in enumerate(lines)
        if line.startswith("#") and "logAge" in line
    ]
    best: tuple[float, dict[str, np.ndarray]] | None = None
    for start in headers:
        column_names = lines[start].lstrip("#").split()
        rows: list[list[float]] = []
        cursor = start + 1
        while cursor < len(lines) and not lines[cursor].startswith("#"):
            if lines[cursor].strip():
                tokens = lines[cursor].split()
                if len(tokens) == len(column_names):
                    rows.append([float(token) for token in tokens])
            cursor += 1
        if not rows:
            continue
        array = np.asarray(rows, dtype=float)
        columns = {
            name: array[:, index] for index, name in enumerate(column_names)
        }
        block_age = float(np.median(columns["logAge"]))
        difference = abs(block_age - log_age)
        if best is None or difference < best[0]:
            best = (
                difference,
                {
                    "initial_mass": columns["Mini"],
                    "log_teff": columns["logTe"],
                    "log_l": columns["logL"],
                    "log_g": columns["logg"],
                    "log_age": columns["logAge"],
                },
            )
    if best is None:
        raise ValueError("PARSEC CMD isochrone text contains no block")
    return best[1]


def _compare_isochrones(
    synthesized: dict[str, np.ndarray],
    published: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Interpolate published columns onto synthesized masses and compare."""
    synth_mass = np.asarray(synthesized["initial_mass"], dtype=float)
    pub_mass = np.asarray(published["initial_mass"], dtype=float)
    order = np.argsort(pub_mass)
    pub_mass = pub_mass[order]
    lower = max(float(synth_mass.min()), float(pub_mass.min()))
    upper = min(float(synth_mass.max()), float(pub_mass.max()))
    mask = (synth_mass >= lower) & (synth_mass <= upper)
    if int(np.count_nonzero(mask)) < 2:
        raise ValueError("synthesized and published isochrones do not overlap")
    mass = synth_mass[mask]
    metrics: dict[str, dict[str, float]] = {}
    for key in ("log_teff", "log_l", "log_g"):
        reference = np.interp(
            mass,
            pub_mass,
            np.asarray(published[key], dtype=float)[order],
        )
        delta = np.asarray(synthesized[key], dtype=float)[mask] - reference
        metrics[key] = {
            "median_abs": float(np.median(np.abs(delta))),
            "rms": float(np.sqrt(np.mean(delta * delta))),
            "p95_abs": float(np.percentile(np.abs(delta), 95)),
            "max_abs": float(np.max(np.abs(delta))),
        }
    return {
        "n_points": int(mass.size),
        "mass_range": [lower, upper],
        "metrics": metrics,
    }


def _run_model(
    spec: ModelSpec,
    log_age: float,
    interpolation: str,
    cache_dir: Path | None,
) -> dict[str, Any]:
    """Run EEP checks, synthesis and published comparison for one model."""
    started = time.perf_counter()
    if spec.family == "mist":
        tracks = load_mist_tracks(spec.track_source)
    else:
        tracks = load_parsec_tracks(spec.track_source)
    load_time = time.perf_counter() - started

    validation = _check_eep_scheme(tracks, spec.eep_spec)
    synth_started = time.perf_counter()
    synthesized = synthesize_isochrone(
        tracks,
        log_age=log_age,
        columns=["eep", "log_l", "log_teff", "log_g", "age"],
        interpolation=interpolation,
        eep_range=(1.0, 808.0),
    )
    synth_time = time.perf_counter() - synth_started

    if spec.published_format == "mist_iso":
        published = _read_mist_published_iso(
            spec, log_age, cache_dir=cache_dir
        )
    else:
        lines = spec.published_source.read_text().splitlines()
        published = _parse_parsec_iso_lines(lines, log_age)

    comparison = _compare_isochrones(synthesized, published)
    return {
        "name": spec.name,
        "family": spec.family,
        "version": spec.version,
        "eep_spec": spec.eep_spec,
        "interpolation": interpolation,
        "track_source": str(spec.track_source),
        "published_source": str(spec.published_source),
        "validation": validation,
        "synthesis": {
            "n_points": int(synthesized["initial_mass"].size),
            "mass_range": [
                float(np.min(synthesized["initial_mass"])),
                float(np.max(synthesized["initial_mass"])),
            ],
            "runtime_s": synth_time,
        },
        "published": {
            "n_points": int(published["initial_mass"].size),
            "mass_range": [
                float(np.min(published["initial_mass"])),
                float(np.max(published["initial_mass"])),
            ],
            "log_age": float(np.median(published["log_age"])),
        },
        "comparison": comparison,
        "load_time_s": load_time,
        "total_time_s": time.perf_counter() - started,
        "curves": {
            "synthesized": {
                key: np.asarray(synthesized[key], dtype=float)
                for key in ("initial_mass", "log_teff", "log_l", "log_g")
            },
            "published": {
                key: np.asarray(published[key], dtype=float)
                for key in ("initial_mass", "log_teff", "log_l", "log_g")
            },
        },
    }


def _make_figure(results: Sequence[dict[str, Any]], path: Path) -> None:
    """Plot published vs synthesized isochrones for every model."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0), sharex=True, sharey=True)
    colors = {
        "MIST v1.2": "#1f77b4",
        "MIST v2.5": "#d62728",
        "PARSEC v1.2s": "#2ca02c",
        "PARSEC v2.0": "#ff7f0e",
    }
    for ax, result in zip(axes.ravel(), results, strict=True):
        curves = result["curves"]
        published = curves["published"]
        synthesized = curves["synthesized"]
        ax.plot(
            published["log_teff"],
            published["log_l"],
            color="0.15",
            linewidth=2.0,
            label="published",
        )
        ax.plot(
            synthesized["log_teff"],
            synthesized["log_l"],
            color=colors.get(result["name"], "#7f7f7f"),
            linestyle="--",
            linewidth=1.6,
            label="synthesized (PCHIP)",
        )
        metrics = result["comparison"]["metrics"]
        ax.set_title(
            f"{result['name']}  "
            f"(RMS: logTeff={metrics['log_teff']['rms']:.4f}, "
            f"logL={metrics['log_l']['rms']:.4f})",
            fontsize=10,
        )
        ax.invert_xaxis()
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[1, 0].set_xlabel("log Teff [K]")
    axes[1, 1].set_xlabel("log Teff [K]")
    axes[0, 0].set_ylabel("log L / Lsun")
    axes[1, 0].set_ylabel("log L / Lsun")
    fig.suptitle("Synthesized vs published isochrones, log age = 9, solar", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _write_markdown(
    results: Sequence[dict[str, Any]],
    path: Path,
    *,
    log_age: float,
    interpolation: str,
    n_jobs: int,
) -> None:
    """Write the Markdown benchmark report."""
    lines = [
        "# EEP convention and isochrone benchmark",
        "",
        f"- log age: `{log_age:g}`",
        f"- contour interpolation: `{interpolation}`",
        f"- joblib n_jobs: `{n_jobs}`",
        "",
        "## EEP scheme validation",
        "",
        "| Model | Tracks | Sequential EEP | Primary anchors pass | "
        "Metric segments | Non-monotonic | Metric residual median | p95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        check = result["validation"]
        lines.append(
            f"| {result['name']} | {check['n_tracks']} | "
            f"{check['sequential_eep_tracks']}/{check['n_tracks']} | "
            f"{check['primary_anchor_pass']}/{check['n_tracks']} | "
            f"{check['n_metric_segments']} | "
            f"{check['nonmonotonic_metric_segments']} | "
            f"{check['metric_residual_median']:.4f} | "
            f"{check['metric_residual_p95']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Metric residuals are the maximum absolute difference between the "
            "normalized cumulative line-element distance and the normalized EEP "
            "coordinate inside each primary-anchor segment.  They are not "
            "strictly zero because the metric is evaluated on the finite "
            "EEP-sampled tracks rather than on the original continuous history.",
            "",
            "## Published isochrone comparison",
            "",
            "| Model | Synth points | Common mass range [Msun] | "
            "median |ΔlogTeff| | RMS logTeff | median |ΔlogL| | RMS logL | "
            "median |Δlogg| | RMS logg |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for result in results:
        comparison = result["comparison"]
        metrics = comparison["metrics"]
        lower, upper = comparison["mass_range"]
        lines.append(
            f"| {result['name']} | {result['synthesis']['n_points']} | "
            f"{lower:.3f}–{upper:.3f} | "
            f"{metrics['log_teff']['median_abs']:.4f} | "
            f"{metrics['log_teff']['rms']:.4f} | "
            f"{metrics['log_l']['median_abs']:.4f} | "
            f"{metrics['log_l']['rms']:.4f} | "
            f"{metrics['log_g']['median_abs']:.4f} | "
            f"{metrics['log_g']['rms']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Figure: `eep_isochrone_validation.png`.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def _default_models(
    data_root: Path,
    mist_docker_root: Path,
) -> list[ModelSpec]:
    """Return the default four-model solar benchmark configuration."""
    return [
        ModelSpec(
            name="MIST v1.2",
            family="mist",
            version="1.2",
            eep_spec="mist_v1.2",
            track_source=mist_tracks_jam_path(
                "1.2", "feh_p0.00_afe_p0.0_vvcrit0.0", root=data_root
            ),
            published_source=(
                data_root
                / "raw"
                / "mist"
                / "v1.2"
                / "isochrones"
                / "theoretical"
                / "MIST_v1.2_vvcrit0.0_full_isos.txz"
            ),
            published_member=(
                "MIST_v1.2_vvcrit0.0_full_isos/"
                "MIST_v1.2_feh_p0.00_afe_p0.0_vvcrit0.0_full.iso"
            ),
            published_format="mist_iso",
            iso_cache_name="v1.2_solar.iso",
        ),
        ModelSpec(
            name="MIST v2.5",
            family="mist",
            version="2.5",
            eep_spec="mist_v2.5",
            track_source=mist_tracks_jam_path(
                "2.5", "feh_p000_afe_p0_vvcrit0.0", root=data_root
            ),
            published_source=(
                data_root
                / "raw"
                / "mist"
                / "v2.5"
                / "isochrones"
                / "theoretical"
                / "MIST_v2.5_vvcrit0.0_full_isos.txz"
            ),
            published_member="feh_p000_afe_p0_vvcrit0.0_full.iso",
            published_format="mist_iso",
            iso_cache_name="v2.5_solar.iso",
        ),
        ModelSpec(
            name="PARSEC v1.2s",
            family="parsec",
            version="1.2s",
            eep_spec="parsec_v1.2s",
            track_source=(
                mist_docker_root
                / "parsec_eep_v1.2s"
                / "Z0.014_Y0.273"
                / "VAR_ROT0.00_SH_Z0.014_Y0.273.fits"
            ),
            published_source=(
                data_root
                / "raw"
                / "parsec"
                / "v1.2s"
                / "isochrones"
                / "PARSECv1.2s_Z0.014_logAge8.00-10.00.dat"
            ),
            published_member=None,
            published_format="parsec_cmd",
            iso_cache_name="",
        ),
        ModelSpec(
            name="PARSEC v2.0",
            family="parsec",
            version="2.0",
            eep_spec="parsec_v2.0",
            track_source=(
                mist_docker_root
                / "parsec_eep_v2.0"
                / "Z0.014_Y0.273"
                / "VAR_ROT0.00_SH_Z0.014_Y0.273.fits"
            ),
            published_source=(
                data_root
                / "raw"
                / "parsec"
                / "v2.0"
                / "isochrones"
                / "PARSECv2.0_rot0.00_Z0.014_logAge8.00-10.00.dat"
            ),
            published_member=None,
            published_format="parsec_cmd",
            iso_cache_name="",
        ),
    ]


def _write_json(
    results: Sequence[dict[str, Any]],
    path: Path,
    *,
    log_age: float,
    interpolation: str,
    n_jobs: int,
) -> None:
    """Serialize results without the plotting curves."""
    payload = {
        "log_age": log_age,
        "interpolation": interpolation,
        "n_jobs": n_jobs,
        "python": platform.python_version(),
        "models": [
            {key: value for key, value in result.items() if key != "curves"}
            for result in results
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--mist-docker-root", type=Path, default=DEFAULT_MIST_DOCKER_ROOT
    )
    parser.add_argument(
        "--iso-cache-dir",
        type=Path,
        default=None,
        help="optional directory with pre-extracted MIST <version>_solar.iso",
    )
    parser.add_argument("--log-age", type=float, default=9.0)
    parser.add_argument(
        "--interpolation", choices=("pchip", "linear"), default="pchip"
    )
    parser.add_argument("--n-jobs", default="auto")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--figure-out", type=Path, default=None)
    args = parser.parse_args(argv)

    models = _default_models(args.data_root, args.mist_docker_root)
    n_jobs = _resolve_n_jobs(args.n_jobs, len(models))
    print(
        f"running {len(models)} models with n_jobs={n_jobs} "
        f"(idle CPUs estimated at {_idle_cpu_count()})",
        flush=True,
    )
    started = time.perf_counter()
    results = Parallel(n_jobs=n_jobs)(
        delayed(_run_model)(
            model,
            args.log_age,
            args.interpolation,
            args.iso_cache_dir,
        )
        for model in models
    )
    elapsed = time.perf_counter() - started

    for result in results:
        validation = result["validation"]
        metrics = result["comparison"]["metrics"]
        print(
            f"{result['name']}: "
            f"anchors={validation['primary_anchor_pass']}/"
            f"{validation['n_tracks']}, "
            f"metric_median={validation['metric_residual_median']:.4f}, "
            f"RMS(logTeff,logL,logg)="
            f"{metrics['log_teff']['rms']:.4f},"
            f"{metrics['log_l']['rms']:.4f},"
            f"{metrics['log_g']['rms']:.4f}",
            flush=True,
        )
    print(f"elapsed: {elapsed:.2f} s", flush=True)

    outdir = args.json_out.parent if args.json_out else DEFAULT_OUTDIR
    json_out = args.json_out or outdir / "eep_isochrone_latest.json"
    md_out = args.md_out or outdir / "eep_isochrone_latest.md"
    figure_out = args.figure_out or outdir / "eep_isochrone_validation.png"
    _write_json(
        results,
        json_out,
        log_age=args.log_age,
        interpolation=args.interpolation,
        n_jobs=n_jobs,
    )
    _write_markdown(
        results,
        md_out,
        log_age=args.log_age,
        interpolation=args.interpolation,
        n_jobs=n_jobs,
    )
    _make_figure(results, figure_out)
    print(f"wrote {json_out}", flush=True)
    print(f"wrote {md_out}", flush=True)
    print(f"wrote {figure_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
