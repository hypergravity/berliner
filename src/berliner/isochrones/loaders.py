"""Load MIST/PARSEC EEP tracks into a common canonical track representation."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from berliner.adapters.mist import (
    MistTrack,
    parse_mist_eep_header,
    read_mist_eep_track,
)
from berliner.coordinates.eep import get_mist_spec

from .types import Track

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

MIST_TRACK_JAM_SCHEMA = "berliner.tracks.mist.v1"
_MIST_CANONICAL_COLUMNS = ("eep", *_MIST_COLUMN_MAP)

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
    "c_over_o": ("C_OVER_O", "C/O"),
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


def _mist_track_meta(parsed: MistTrack, *, source: str) -> dict[str, object]:
    """Build metadata for one MIST track from its parsed header."""
    meta: dict[str, object] = {
        "model": "MIST",
        "version": parsed.spec.version,
        "spec": parsed.spec.name,
        "source": source,
    }
    meta.update(dict(parsed.composition))
    return meta


@contextmanager
def _open_tar_stream(path: Path) -> Iterator[tarfile.TarFile]:
    """Open a tar archive as a stream using ``xz`` when available."""
    if path.suffix.lower() in {".xz", ".txz"}:
        try:
            proc = subprocess.Popen(
                ["xz", "-dc", str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            proc = None
        if proc is not None and proc.stdout is not None:
            archive = tarfile.open(fileobj=proc.stdout, mode="r|")
            try:
                yield archive
            finally:
                archive.close()
                proc.stdout.close()
                proc.wait()
            return
    with tarfile.open(path, "r:*") as archive:
        yield archive


def _read_jam_track_stream(
    handle: io.BufferedIOBase,
) -> tuple[float, dict[str, np.ndarray], dict[str, object]]:
    """Read one MIST track stream into canonical columns and header info."""
    header_lines: list[str] = []
    header: dict[str, object] | None = None
    while True:
        raw_line = handle.readline()
        if not raw_line:
            raise ValueError("MIST track stream ended before column header")
        line = raw_line.decode()
        header_lines.append(line)
        if "star_age" in line and "star_mass" in line:
            header = parse_mist_eep_header(header_lines)
            break
    if header is None:
        raise ValueError("MIST track header is missing")

    column_names = [str(name) for name in header["column_names"]]
    raw_index = {name: index for index, name in enumerate(column_names)}
    selected = [
        (canonical, raw_index[raw_name])
        for canonical, raw_name in _MIST_COLUMN_MAP.items()
        if raw_name in raw_index
    ]
    if not selected:
        raise ValueError("MIST track has no canonical columns")
    values = np.loadtxt(
        io.BytesIO(handle.read()),
        usecols=[index for _, index in selected],
        ndmin=2,
    )
    if values.size == 0:
        raise ValueError("MIST track has no data rows")
    n_rows = int(values.shape[0])
    columns: dict[str, np.ndarray] = {
        "eep": np.arange(1, n_rows + 1, dtype=float)
    }
    for position, (canonical, _) in enumerate(selected):
        columns[canonical] = np.asarray(values[:, position], dtype=float)

    raw_meta = header["meta"]
    meta: dict[str, object] = raw_meta if isinstance(raw_meta, dict) else {}
    n_pts_header = meta.get("n_pts")
    if n_pts_header is not None and int(n_pts_header) != n_rows:
        raise ValueError(
            f"MIST track row count {n_rows} does not match header "
            f"N_pts {n_pts_header}"
        )
    initial_mass_value = meta.get("initial_mass")
    if initial_mass_value is None and "mass" in columns:
        initial_mass_value = columns["mass"][0]
    if initial_mass_value is None:
        raise ValueError("MIST track has no initial mass")
    raw_composition = header["composition"]
    composition = (
        dict(raw_composition) if isinstance(raw_composition, dict) else {}
    )
    info: dict[str, object] = {
        "version": str(header["version"]),
        "composition": composition,
    }
    return float(initial_mass_value), columns, info


def save_mist_tracks_jam(
    source: str | Path,
    out_path: str | Path,
) -> Path:
    """Pack one MIST EEP composition into a jam ``.npz`` track file.

    The official EEP resampling is kept unchanged; only the canonical
    columns, per-track row counts and metadata are serialized so that jam
    loading avoids re-parsing text archives.

    Parameters
    ----------
    source : str | Path
        MIST track archive (``.txz``/``.tar``), directory, or single
        ``.track.eep`` file.
    out_path : str | Path
        Output jam ``.npz`` path.

    Returns
    -------
    Path
        Path to the written jam file.

    Raises
    ------
    ValueError
        If the source has no tracks, mixes versions/compositions, has
        duplicate masses, or contains inconsistent track headers.
    """
    source_path = Path(source)
    records: list[tuple[float, dict[str, np.ndarray], dict[str, object]]] = []
    if source_path.is_dir():
        for member in sorted(source_path.glob("*.track.eep")):
            with member.open("rb") as handle:
                records.append(_read_jam_track_stream(handle))
    elif source_path.suffix == ".eep":
        with source_path.open("rb") as handle:
            records.append(_read_jam_track_stream(handle))
    else:
        with _open_tar_stream(source_path) as archive:
            for member in archive:
                if not member.name.endswith(".track.eep"):
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                records.append(_read_jam_track_stream(handle))

    if not records:
        raise ValueError(f"no MIST .track.eep tracks found in {source}")
    versions = {str(info["version"]) for _, _, info in records}
    if len(versions) != 1:
        raise ValueError(f"MIST source mixes versions: {sorted(versions)}")
    version = next(iter(versions))
    compositions = {
        tuple(
            sorted(
                (str(key), float(value))
                for key, value in dict(info["composition"]).items()
            )
        )
        for _, _, info in records
    }
    if len(compositions) != 1:
        raise ValueError("MIST source mixes compositions")
    composition = dict(next(iter(compositions)))
    spec = get_mist_spec(version)

    records.sort(key=lambda item: item[0])
    masses = [mass for mass, _, _ in records]
    if len(set(masses)) != len(masses):
        raise ValueError("MIST source has duplicate initial masses")

    present = set()
    for _, columns, _ in records:
        present.update(columns)
    column_names = [
        name for name in _MIST_CANONICAL_COLUMNS if name in present
    ]
    column_names.extend(
        sorted(name for name in present if name not in column_names)
    )
    max_npts = max(len(columns["eep"]) for _, columns, _ in records)
    stacked = np.full(
        (len(records), max_npts, len(column_names)),
        np.nan,
        dtype=np.float64,
    )
    n_pts = np.empty(len(records), dtype=np.int32)
    initial_mass = np.empty(len(records), dtype=np.float64)
    for index, (mass, columns, _) in enumerate(records):
        n_rows = len(columns["eep"])
        n_pts[index] = n_rows
        initial_mass[index] = mass
        for position, name in enumerate(column_names):
            if name in columns:
                stacked[index, :n_rows, position] = columns[name]

    meta = {
        "model": "MIST",
        "version": spec.version,
        "spec": spec.name,
        "eep_status": "native",
        "eep_origin": "native_mist_header_anchors",
        **composition,
        "schema": MIST_TRACK_JAM_SCHEMA,
    }
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                schema_version=np.array(MIST_TRACK_JAM_SCHEMA),
                initial_mass=initial_mass,
                n_pts=n_pts,
                columns=stacked,
                column_names=np.array(column_names),
                meta_json=np.array(json.dumps(meta, sort_keys=True)),
            )
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output


def _load_mist_tracks_jam(
    path: Path,
    *,
    extra_columns: tuple[str, ...] = (),
) -> tuple[Track, ...]:
    """Load one jam MIST track ``.npz`` file into canonical tracks."""
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "schema_version",
            "initial_mass",
            "n_pts",
            "columns",
            "column_names",
            "meta_json",
        }
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(
                f"jam MIST track file is missing fields: {sorted(missing)}"
            )
        schema = str(archive["schema_version"])
        if schema != MIST_TRACK_JAM_SCHEMA:
            raise ValueError(
                f"unsupported jam MIST track schema {schema!r}"
            )
        initial_mass = np.asarray(archive["initial_mass"], dtype=float)
        n_pts = np.asarray(archive["n_pts"], dtype=np.int64)
        stacked = np.asarray(archive["columns"], dtype=float)
        column_names = [str(name) for name in archive["column_names"]]
        meta = json.loads(str(archive["meta_json"]))

    if not isinstance(meta, dict):
        raise ValueError("jam MIST track metadata must decode to an object")
    if "afe" in meta and "alpha_feh" not in meta:
        # Legacy jam v1 files stored the native [alpha/Fe] key as ``afe``.
        meta["alpha_feh"] = meta.pop("afe")
    if stacked.ndim != 3 or stacked.shape[0] != initial_mass.size:
        raise ValueError("jam MIST track columns have inconsistent shape")
    if stacked.shape[2] != len(column_names):
        raise ValueError("jam MIST track column names have inconsistent shape")
    if n_pts.shape != initial_mass.shape:
        raise ValueError("jam MIST track n_pts has inconsistent shape")

    missing_extra = [
        name for name in extra_columns if name not in column_names
    ]
    if missing_extra:
        raise ValueError(
            f"jam MIST track file does not contain extra columns "
            f"{missing_extra}"
        )
    output_names = [
        name for name in _MIST_CANONICAL_COLUMNS if name in column_names
    ]
    for name in extra_columns:
        if name not in output_names:
            output_names.append(name)
    index_by_name = {
        name: index for index, name in enumerate(column_names)
    }
    tracks: list[Track] = []
    for index, mass in enumerate(initial_mass):
        n_rows = int(n_pts[index])
        if n_rows < 0 or n_rows > stacked.shape[1]:
            raise ValueError(
                f"invalid n_pts {n_rows} for jam MIST track {index}"
            )
        columns = {
            name: np.asarray(
                stacked[index, :n_rows, index_by_name[name]], dtype=float
            )
            for name in output_names
        }
        track_meta = dict(meta)
        track_meta["source"] = str(path)
        tracks.append(
            Track(
                initial_mass=float(mass),
                columns=columns,
                meta=track_meta,
            )
        )
    tracks.sort(key=lambda track: track.initial_mass)
    return tuple(tracks)


def load_mist_tracks(
    source: str | Path | io.IOBase,
    *,
    validate: bool = False,
    extra_columns: Iterable[str] = (),
) -> tuple[Track, ...]:
    """Load MIST ``.track.eep`` files from a tar, directory or single file.

    Parameters
    ----------
    source : str | Path | io.IOBase
        MIST track archive, directory, ``.track.eep`` file, or stream.
    validate : bool, optional
        Whether to run physical anchor validation on each track.
    extra_columns : Iterable[str], optional
        Additional raw column names to keep when present.

    Returns
    -------
    tuple[Track, ...]
        Canonical tracks sorted by initial mass.  Each track's ``meta``
        contains model/version/spec/source and parsed composition keys
        (``y``, ``z``, ``feh``, ``alpha_feh``, ``vvcrit``) when available.
    """
    extra_columns = tuple(extra_columns)
    tracks: list[Track] = []

    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            members = sorted(path.glob("*.track.eep"))
            for member in members:
                parsed = read_mist_eep_track(member, validate=validate)
                columns = _canonicalize_mist_columns(
                    parsed.columns, extra_columns=extra_columns
                )
                tracks.append(
                    Track(
                        initial_mass=parsed.initial_mass,
                        columns=columns,
                        meta=_mist_track_meta(parsed, source=str(member)),
                    )
                )
        elif path.suffix == ".npz":
            return _load_mist_tracks_jam(
                path, extra_columns=extra_columns
            )
        elif path.suffix == ".eep":
            parsed = read_mist_eep_track(path, validate=validate)
            tracks.append(
                Track(
                    initial_mass=parsed.initial_mass,
                    columns=_canonicalize_mist_columns(
                        parsed.columns, extra_columns=extra_columns
                    ),
                    meta=_mist_track_meta(parsed, source=str(path)),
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
                    tracks.append(
                        Track(
                            initial_mass=parsed.initial_mass,
                            columns=_canonicalize_mist_columns(
                                parsed.columns, extra_columns=extra_columns
                            ),
                            meta=_mist_track_meta(
                                parsed, source=f"{path}:{member.name}"
                            ),
                        )
                    )
    else:
        parsed = read_mist_eep_track(source, validate=validate)
        tracks.append(
            Track(
                initial_mass=parsed.initial_mass,
                columns=_canonicalize_mist_columns(
                    parsed.columns, extra_columns=extra_columns
                ),
                meta=_mist_track_meta(parsed, source="<stream>"),
            )
        )

    if not tracks:
        raise ValueError(f"no MIST .track.eep tracks found in {source}")
    tracks.sort(key=lambda track: track.initial_mass)
    return tuple(tracks)


def load_parsec_tracks(
    source: str | Path,
    *,
    extra_columns: Iterable[str] = (),
) -> tuple[Track, ...]:
    """Load flattened PARSEC EEP-track FITS produced by the PARSEC adapter.

    Parameters
    ----------
    source : str | Path
        PARSEC EEP-track FITS file.
    extra_columns : Iterable[str], optional
        Additional raw column names to keep when present.

    Returns
    -------
    tuple[Track, ...]
        Canonical tracks sorted by initial mass.  Each track's ``meta``
        contains model, ``z``, ``y``, ``rotation``, EEP spec labels, source,
        and FITS provenance.
    """
    from astropy.io import fits

    extra_columns = tuple(extra_columns)
    with fits.open(source) as hdul:
        hdu = hdul[1] if len(hdul) > 1 and hdul[1].data is not None else hdul[0]
        data = hdu.data
        header = hdu.header
        names = list(data.names)
        if "INITIAL_MASS" not in names:
            raise ValueError("PARSEC EEP FITS must contain INITIAL_MASS")
        initial_mass = np.asarray(data["INITIAL_MASS"], dtype=float)
        raw_names = [name for name in names if name != "INITIAL_MASS"]
        raw_arrays = {
            name: np.asarray(data[name], dtype=float) for name in raw_names
        }
        masses = np.unique(initial_mass)
        meta: dict[str, object] = {
            "model": header.get("MODEL", "PARSEC"),
            "z": header.get("Z"),
            "y": header.get("Y"),
            "rotation": header.get("ROT"),
            "EEDEF": header.get("EEDEF"),
            "EEMETRIC": header.get("EEMETRIC"),
            "source": str(source),
        }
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
                    meta=dict(meta),
                )
            )

    tracks.sort(key=lambda track: track.initial_mass)
    return tuple(tracks)
