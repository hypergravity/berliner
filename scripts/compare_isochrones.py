#!/usr/bin/env python3
"""Compare isochrones synthesized from MIST/PARSEC EEP tracks.

Defaults correspond to the local solar-metallicity grids:
- MIST v1.2: [Fe/H]=0, [a/Fe]=0, v/vcrit=0
- MIST v2.5: [Fe/H]=0, [a/Fe]=0, v/vcrit=0
- PARSEC v1.2s: Z=0.014, Y=0.273 (non-rotating)
- PARSEC v2.0: Z=0.014, Y=0.273 (ROT=0.00)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from berliner.isochrones import (
    load_mist_track_set,
    load_parsec_track_set_fits,
    synthesize_isochrone,
)

ROOT = Path("/nfsdata/users/cham/trae/MIST")
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = {
    "MIST v1.2": (
        "mist",
        ROOT / "docker/downloads/MISTv1.2/MIST_v1.2_feh_p0.00_afe_p0.0_vvcrit0.0_EEPS.txz",
        "MIST v1.2  ([Fe/H]=0, [a/Fe]=0, v/vcrit=0)",
    ),
    "MIST v2.5": (
        "mist",
        ROOT / "eep_age_jacobian/MIST_v2.5_feh_p000_afe_p0_vvcrit0.0_EEPS.txz",
        "MIST v2.5  ([Fe/H]=0, [a/Fe]=0, v/vcrit=0)",
    ),
    "PARSEC v1.2s": (
        "parsec",
        ROOT
        / "docker/parsec_eep_v1.2s/Z0.014_Y0.273/VAR_ROT0.00_SH_Z0.014_Y0.273.fits",
        "PARSEC v1.2s  (Z=0.014, Y=0.273, non-rotating)",
    ),
    "PARSEC v2.0": (
        "parsec",
        ROOT
        / "docker/parsec_eep_v2.0/Z0.014_Y0.273/VAR_ROT0.00_SH_Z0.014_Y0.273.fits",
        "PARSEC v2.0  (Z=0.014, Y=0.273, ROT=0.00)",
    ),
}


def build_isochrone(kind: str, path: Path, *, log_age: float, eep_max: float):
    track_set = (
        load_mist_track_set(path)
        if kind == "mist"
        else load_parsec_track_set_fits(path)
    )
    iso = synthesize_isochrone(
        track_set,
        log_age=log_age,
        columns=["eep", "log_l", "log_teff", "log_g", "log_r", "mass"],
        eep_range=(1.0, eep_max),
    )
    return track_set, iso


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-age", type=float, default=9.0)
    parser.add_argument("--eep-max", type=float, default=808.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT
        / "benchmark/results/isochrone_logage9_feh0_4models.png",
    )
    args = parser.parse_args()

    colors = {
        "MIST v1.2": "#1f77b4",
        "MIST v2.5": "#d62728",
        "PARSEC v1.2s": "#2ca02c",
        "PARSEC v2.0": "#ff7f0e",
    }
    linestyles = {
        "MIST v1.2": "-",
        "MIST v2.5": "--",
        "PARSEC v1.2s": "-",
        "PARSEC v2.0": "--",
    }

    isochrones = {}
    for name, (kind, path, label) in DEFAULT_SOURCES.items():
        track_set, iso = build_isochrone(
            kind, path, log_age=args.log_age, eep_max=args.eep_max
        )
        isochrones[name] = (iso, label)
        print(
            f"{name:14s}: n_tracks={len(track_set):3d}, "
            f"n_points={len(iso['initial_mass']):3d}, "
            f"M=[{iso['initial_mass'].min():.2f}, {iso['initial_mass'].max():.2f}], "
            f"logL=[{iso['log_l'].min():.2f}, {iso['log_l'].max():.2f}], "
            f"logTeff=[{iso['log_teff'].min():.3f}, {iso['log_teff'].max():.3f}]"
        )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharex=True)
    for name, (iso, label) in isochrones.items():
        style = {
            "color": colors[name],
            "linestyle": linestyles[name],
            "linewidth": 1.8,
            "label": label,
        }
        axes[0].plot(iso["log_teff"], iso["log_l"], **style)
        axes[1].plot(iso["log_teff"], iso["log_g"], **style)

    axes[0].set_xlim(3.95, 3.42)
    axes[0].set_ylim(-3.4, 2.5)
    axes[0].set_xlabel("log Teff [K]")
    axes[0].set_ylabel("log L / Lsun")
    axes[0].set_title(f"HR diagram, logAge = {args.log_age:g}")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7, loc="upper left")

    axes[1].set_xlim(3.95, 3.42)
    axes[1].set_ylim(2.0, 5.0)
    axes[1].set_xlabel("log Teff [K]")
    axes[1].set_ylabel("log g [cgs]")
    axes[1].set_title(f"Kiel diagram, logAge = {args.log_age:g}")
    axes[1].grid(alpha=0.25)

    fig.suptitle(
        f"EEP-based isochrone comparison (EEP <= {args.eep_max:g}) — "
        f"logAge = {args.log_age:g}",
        fontsize=11,
    )
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
