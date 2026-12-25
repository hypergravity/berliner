"""Load MIST/PARSEC EEP tracks into a common canonical track representation."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from berliner.adapters.mist import read_mist_eep_track

from .types import Track, TrackSet

R_SUN_CM = 6.957e10
M_SUN_G = 1.98847e33
G_CGS = 6.67430e-8

_MIST_COLUMN_MAP = {
    "age": "star_age",
    "mass": "star_mass",
    "log_l": "log_L",
    "log_teff": "log_Teff",
    "log_g": "log_g",
    "log_r": "log_R",
    "log_tc": "log_center_T",
    "log_rhoc": "log_center_Rho",
    "center_h1": "center_h1",
    "center_he4": "center_he4",
    "he_core_mass": "he_core_mass",
    "c_core_mass": "c_core_mass",
    "o_core_mass": "o_core_mass",
    "log_lh": "log_LH",
    "log_lhe": "log_LHe",
    "phase": "phase",
}

_PARSEC_COLUMN_ALIASES = {
    "eep": ("EEP",),
    "age": ("AGE",),
    "mass": ("MASS",),
    "log_l": ("LOG_L",),
    "log_teff": ("LOG_TE",),
    "log_tc": ("LOG_TC",),
    "log_rhoc": ("LOG_RHC",),
    "center_h1": ("XH1_CEN", "H_CEN"),
    "center_he4": ("XHE4_CEN", "HE_CEN"),
    "he_core_mass": ("M_CORE_HE",),
    "c_core_mass": ("M_CORE_C",),
}


def _canonicalize_mist_columns(
    raw: Mapping[str, np.ndarray],
    extra_columns: Iterable[str] = (),
) -> dict[str, np.ndarray]:
    columns: dict[str, np.ndarray] = {}
    n_rows = len(next(iter(raw.values())))
    columns["eep"] = np.arange(1, n_rows + 1, dtype=float)
    for canonical, raw_name in _MIST_COLUMN_MAP.items():
        if raw_name in raw:
            columns[canonical] = np.asarray(raw[raw_name], dtype=float)
    for name in extra_columns:
        if name in raw and name not in columns:
            columns[name] = np.asarray(raw[name], dtype=float)
    return columns


def _canonicalize_parsec_columns(
    raw: Mapping[str, np.ndarray],
    extra_columns: Iterable[str] = (),
) -> dict[str, np.ndarray]:
    columns: dict[str, np.ndarray] = {}
    for canonical, aliases in _PARSEC_COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in raw:
                columns[canonical] = np.asarray(raw[alias], dtype=float)
                break

    radius_cm = None
    if "RSTAR" in raw:
        radius_cm = np.asarray(raw["RSTAR"], dtype=float)
    elif "LOG_R" in raw:
        radius_cm = np.power(10.0, np.asarray(raw["LOG_R"], dtype=float))

    if radius_cm is not None:
        columns["log_r"] = np.log10(radius_cm / R_SUN_CM)
        if "mass" in columns:
            columns["log_g"] = np.log10(
                G_CGS * M_SUN_G * columns["mass"] / (radius_cm * radius_cm)
            )
    if "LOG_G" in raw:
        columns["log_g"] = np.asarray(raw["LOG_G"], dtype=float)

    for name in extra_columns:
        if name in raw and name not in columns:
            columns[name] = np.asarray(raw[name], dtype=float)
    return columns


def _mist_composition_meta(
    compositions: Sequence[Mapping[str, float]],
) -> dict[str, float]:
    """Return shared MIST composition metadata when all tracks agree."""
    unique = {
        tuple(sorted(comp.items()))
        for comp in compositions
        if comp
    }
    if len(unique) != 1:
        return {}
    return dict(next(iter(unique)))


def load_mist_track_set(
    source: str | Path | io.IOBase,
    *,
    validate: bool = False,
    extra_columns: Iterable[str] = (),
) -> TrackSet:
    """Load MIST ``.track.eep`` files from a tar, directory or single file."""
    extra_columns = tuple(extra_columns)
    tracks: list[Track] = []
    compositions: list[dict[str, float]] = []
    version = None

    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            members = sorted(path.glob("*.track.eep"))
            for member in members:
                parsed = read_mist_eep_track(member, validate=validate)
                version = parsed.spec.version if version is None else version
                compositions.append(dict(parsed.composition))
                columns = _canonicalize_mist_columns(
                    parsed.columns, extra_columns=extra_columns
                )
                tracks.append(
                    Track(
                        initial_mass=parsed.initial_mass,
                        columns=columns,
                        meta={"source": str(member), "spec": parsed.spec.name},
                    )
                )
        elif path.suffix == ".eep":
            parsed = read_mist_eep_track(path, validate=validate)
            version = parsed.spec.version
            compositions.append(dict(parsed.composition))
            tracks.append(
                Track(
                    initial_mass=parsed.initial_mass,
                    columns=_canonicalize_mist_columns(
                        parsed.columns, extra_columns=extra_columns
                    ),
                    meta={"source": str(path), "spec": parsed.spec.name},
                )
            )
        else:
            with tarfile.open(path, "r:*") as tf:
                for member in tf:
                    if not member.name.endswith(".track.eep"):
                        continue
                    handle = tf.extractfile(member)
                    if handle is None:
                        continue
                    parsed = read_mist_eep_track(handle, validate=validate)
                    version = parsed.spec.version if version is None else version
                    compositions.append(dict(parsed.composition))
                    tracks.append(
                        Track(
                            initial_mass=parsed.initial_mass,
                            columns=_canonicalize_mist_columns(
                                parsed.columns, extra_columns=extra_columns
                            ),
                            meta={"source": member.name, "spec": parsed.spec.name},
                        )
                    )
    else:
        parsed = read_mist_eep_track(source, validate=validate)
        version = parsed.spec.version
        compositions.append(dict(parsed.composition))
        tracks.append(
            Track(
                initial_mass=parsed.initial_mass,
                columns=_canonicalize_mist_columns(
                    parsed.columns, extra_columns=extra_columns
                ),
                meta={"spec": parsed.spec.name},
            )
        )

    if not tracks:
        raise ValueError(f"no MIST .track.eep tracks found in {source}")
    tracks.sort(key=lambda track: track.initial_mass)
    meta: dict[str, object] = {
        "model": "MIST",
        "version": version,
        "source": str(source),
    }
    meta.update(_mist_composition_meta(compositions))
    return TrackSet(tracks=tuple(tracks), meta=meta)


def load_parsec_track_set_fits(
    source: str | Path,
    *,
    extra_columns: Iterable[str] = (),
) -> TrackSet:
    """Load flattened PARSEC EEP-track FITS produced by the PARSEC adapter."""
    from astropy.io import fits

    extra_columns = tuple(extra_columns)
    with fits.open(source) as hdul:
        hdu = hdul[1] if len(hdul) > 1 and hdul[1].data is not None else hdul[0]
        data = hdu.data
        header = hdu.header
        names = list(data.names)
        if "INITIAL_MASS" not in names:
            raise ValueError("PARSEC EEP FITS must contain INITIAL_MASS")
            return TrackSet(tracks=(), meta={})
        initial_mass = np.asarray(data["INITIAL_MASS"], dtype=float)
        raw_names = [name for name in names if name != "INITIAL_MASS"]
        raw_arrays = {
            name: np.asarray(data[name], dtype=float) for name in raw_names
        }
        masses = np.unique(initial_mass)
        tracks: list[Track] = []
        for mass in masses:
            mask = initial_mass == mass
            raw = {name: values[mask] for name, values in raw_arrays.items()}
            columns = _canonicalize_parsec_columns(
                raw, extra_columns=extra_columns
            )
            tracks.append(
                Track(
                    initial_mass=float(mass),
                    columns=columns,
                    meta={"source": str(source)},
                )
            )
        meta = {
            "model": header.get("MODEL", "PARSEC"),
            "Z": header.get("Z"),
            "Y": header.get("Y"),
            "ROT": header.get("ROT"),
            "z": header.get("Z"),
            "y": header.get("Y"),
            "rotation": header.get("ROT"),
            "EEDEF": header.get("EEDEF"),
            "EEMETRIC": header.get("EEMETRIC"),
            "source": str(source),
        }

    tracks.sort(key=lambda track: track.initial_mass)
    return TrackSet(tracks=tuple(tracks), meta=meta)
