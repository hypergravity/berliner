"""MIST v1.2/v2.5 EEP track reader and header-anchor helpers."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from berliner.coordinates.eep import (
    EEPSpec,
    events_from_header_anchors,
    get_mist_spec,
    parse_mist_header_anchors,
    validate_primary_events,
)


@dataclass(frozen=True)
class MistTrack:
    """One MIST ``.track.eep`` file with parsed header metadata."""

    spec: EEPSpec
    columns: dict[str, np.ndarray]
    header_anchors: tuple[int, ...]
    events: dict[str, int]
    initial_mass: float
    n_pts: int
    phase_flag: str
    track_type: str
    issues: tuple[str, ...] = ()
    composition: dict[str, float] = field(default_factory=dict)


def _read_lines(source: str | Path | io.TextIOBase | io.BytesIO) -> list[str]:
    if isinstance(source, (str, Path)):
        return Path(source).read_text().splitlines()
    raw = source.read()
    if isinstance(raw, bytes):
        raw = raw.decode()
    return raw.splitlines()


def _parse_mist_header(lines: list[str]) -> dict[str, object]:
    version = None
    anchors: list[int] = []
    meta = {}
    composition: dict[str, float] = {}
    column_names: list[str] | None = None
    column_line = None

    for i, line in enumerate(lines[:30]):
        if "MIST version number" in line:
            version = line.split("=", 1)[1].strip()
        elif line.startswith("# EEPs:"):
            anchors = parse_mist_header_anchors(line)
        elif line.startswith("#") and "Yinit" in line and "Zinit" in line:
            if i + 1 < len(lines):
                tokens = lines[i + 1].lstrip("#").split()
                if len(tokens) >= 5:
                    try:
                        composition = {
                            "y": float(tokens[0]),
                            "z": float(tokens[1]),
                            "feh": float(tokens[2]),
                            "alpha_feh": float(tokens[3]),
                            "vvcrit": float(tokens[4]),
                        }
                    except ValueError:
                        composition = {}
        elif line.startswith("#") and "initial_mass" in line:
            if i + 1 < len(lines):
                tokens = lines[i + 1].lstrip("#").split()
                if len(tokens) >= 6:
                    meta = {
                        "initial_mass": float(tokens[0]),
                        "n_pts": int(tokens[1]),
                        "n_eep": int(tokens[2]),
                        "phase_flag": tokens[4],
                        "track_type": tokens[5],
                    }
        if (
            line.startswith("#")
            and "star_age" in line
            and "star_mass" in line
        ):
            column_names = line.lstrip("#").split()
            column_line = i
            break

    if version is None:
        raise ValueError("MIST track header has no version line")
    if not anchors:
        raise ValueError("MIST track header has no '# EEPs:' line")
    if column_names is None or column_line is None:
        raise ValueError("MIST track header has no column-name line")
    return {
        "version": version.lstrip("v"),
        "anchors": anchors,
        "meta": meta,
        "composition": composition,
        "column_names": column_names,
        "column_line": column_line,
    }


def parse_mist_eep_header(lines: Sequence[str]) -> dict[str, object]:
    """Parse MIST ``.track.eep`` header metadata from text lines.

    Parameters
    ----------
    lines : Sequence[str]
        Header lines of a MIST EEP track file.

    Returns
    -------
    dict[str, object]
        Parsed version, anchors, composition, column names, and metadata.
    """
    return _parse_mist_header(list(lines))


def read_mist_eep_track(
    source: str | Path | io.TextIOBase | io.BytesIO,
    *,
    validate: bool = True,
) -> MistTrack:
    """Read a MIST ``.track.eep`` file and parse its EEP header anchors."""
    lines = _read_lines(source)
    header = _parse_mist_header(lines)
    version = str(header["version"])
    try:
        spec = get_mist_spec(version)
    except KeyError as exc:
        raise ValueError(f"unsupported MIST version {version!r}") from exc

    columns_names = list(header["column_names"])
    data = np.loadtxt(lines[int(header["column_line"]) + 1 :])
    data = np.atleast_2d(data)
    if data.shape[1] != len(columns_names):
        raise ValueError(
            f"MIST track has {data.shape[1]} columns but header has "
            f"{len(columns_names)}"
        )
    columns = {name: data[:, i] for i, name in enumerate(columns_names)}

    anchor_indices = [int(a) for a in header["anchors"]]
    events = events_from_header_anchors(anchor_indices)
    issues = (
        tuple(validate_primary_events(columns, events, spec=spec))
        if validate
        else ()
    )
    meta = dict(header["meta"])
    initial_mass = float(meta.get("initial_mass", columns["star_mass"][0]))
    n_pts = int(meta.get("n_pts", data.shape[0]))
    return MistTrack(
        spec=spec,
        columns=columns,
        header_anchors=tuple(anchor_indices),
        events=events,
        initial_mass=initial_mass,
        n_pts=n_pts,
        phase_flag=str(meta.get("phase_flag", "")),
        track_type=str(meta.get("track_type", "")),
        issues=issues,
        composition=dict(header["composition"]),
    )


def validate_mist_track(track: MistTrack) -> list[str]:
    """Re-run physical anchor validation for a parsed MIST track."""
    return validate_primary_events(track.columns, track.events, spec=track.spec)
