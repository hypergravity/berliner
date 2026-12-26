"""PARSEC v1.2s/v2.0 native track readers.

This module only parses the native PARSEC TAB/HB/DAT files and archive
layouts.  EEP resampling, TAB/HB stitching and repair live in
:mod:`berliner.repair.parsec`.
"""

from __future__ import annotations

import io
import re
import tarfile
import zipfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from berliner.coordinates.eep import (
    G_CM3_G_S2_MSUN,
    PARSEC_V12S_R16_NATIVE_SPEC,
    PARSEC_V12S_R16_SPEC,
    PARSEC_V12S_SPEC,
    PARSEC_V20_SPEC,
    EEPSpec,
)

ParsecColumns = dict[str, np.ndarray]

_PARSEC_V20_NAME_RE = re.compile(
    r"^(?P<prefix>Z(?P<z>[0-9.]+)Y(?P<y>[0-9.]+)O_IN(?P<rot>[0-9.]+)OUT.*)"
    r"_M(?P<mass>[0-9.]+)\.TAB(?P<hb>\.HB)?$"
)
_PARSEC_V12S_NAME_RE = re.compile(
    r"^(?P<prefix>Z(?P<z>[0-9.]+)Y(?P<y>[0-9.]+)OUT.*?)"
    r"_M(?P<mass>[0-9.]+)(?P<hb>\.HB)?\.DAT$"
)
_PARSEC_R16_NAME_RE = re.compile(
    r"^(?P<prefix>match_Z(?P<z>[0-9.]+)Y(?P<y>[0-9.]+)OUT"
    r"[A-Za-z0-9.]+_F7)_M(?P<mass>[0-9.]+)(?P<hb>\.HB)?\.dat$"
)
_ROTATION_DIR_RE = re.compile(r"VAR_ROT([0-9.]+)_SH")


@dataclass(frozen=True)
class ParsecFileInfo:
    """Metadata parsed from one native PARSEC track filename."""

    name: str
    metallicity: float
    helium: float
    rotation: float
    initial_mass: float
    family: str
    is_hb: bool
    format_version: str = "v2.0"

    @property
    def key(self) -> float:
        """Initial mass used as the track key."""
        return self.initial_mass


def _is_ignored_member(name: str) -> bool:
    """Return whether an archive entry is a macOS metadata artifact."""
    path = Path(name)
    return (
        "__MACOSX" in path.parts
        or path.name.startswith("._")
        or path.name == ".DS_Store"
    )


def parse_parsec_filename(name: str) -> ParsecFileInfo | None:
    """Parse one PARSEC TAB/HB/DAT filename.

    Parameters
    ----------
    name : str
        File name or path.

    Returns
    -------
    ParsecFileInfo | None
        Parsed metadata, or ``None`` for merge-only or unrelated files.
    """
    base = Path(name).name
    # PARSEC v1.2s distributes ADD files used only to merge sections; ignore.
    if "ADD" in base:
        return None
    match = _PARSEC_V20_NAME_RE.match(base)
    if match is not None:
        return ParsecFileInfo(
            name=base,
            metallicity=float(match.group("z")),
            helium=float(match.group("y")),
            rotation=float(match.group("rot")),
            initial_mass=float(match.group("mass")),
            family=match.group("prefix"),
            is_hb=match.group("hb") is not None,
            format_version="v2.0",
        )
    match = _PARSEC_V12S_NAME_RE.match(base)
    if match is not None:
        return ParsecFileInfo(
            name=base,
            metallicity=float(match.group("z")),
            helium=float(match.group("y")),
            rotation=0.0,
            initial_mass=float(match.group("mass")),
            family=match.group("prefix"),
            is_hb=match.group("hb") is not None,
            format_version="v1.2s",
        )
    match = _PARSEC_R16_NAME_RE.match(base)
    if match is not None:
        return ParsecFileInfo(
            name=base,
            metallicity=float(match.group("z")),
            helium=float(match.group("y")),
            rotation=0.0,
            initial_mass=float(match.group("mass")),
            family=match.group("prefix"),
            is_hb=match.group("hb") is not None,
            format_version="rosenfield2016",
        )
    return None


def parsec_spec_from_version(version: str) -> EEPSpec:
    """Return the versioned PARSEC EEP specification for a format version.

    Parameters
    ----------
    version : str
        PARSEC format version (``"v1.2s"``, ``"v2.0"``, or
        ``"rosenfield2016"``).

    Returns
    -------
    EEPSpec
        Matching versioned EEP convention.  The released Rosenfield et al.
        (2016) MATCH rows map to the native-row ``parsec_v1.2s_r16`` spec;
        berliner's recalibrated grid uses ``parsec_v1.2s_r16_bln``.

    Raises
    ------
    ValueError
        If the version is unknown.
    """
    key = version.lower()
    if key in ("rosenfield2016", "v1.2s_r16", "1.2s_r16"):
        return PARSEC_V12S_R16_NATIVE_SPEC
    if key == "v2.0":
        return PARSEC_V20_SPEC
    if key == "v1.2s":
        return PARSEC_V12S_SPEC
    raise ValueError(f"unknown PARSEC format version {version!r}")


def _header_tokens(line: str) -> list[str]:
    """Split a table header line, tolerating a leading ``#`` marker."""
    tokens = line.split()
    if tokens and tokens[0].startswith("#"):
        tokens[0] = tokens[0].lstrip("#")
        if not tokens[0]:
            tokens = tokens[1:]
    return tokens


def read_parsec_columns(
    source: str | Path | io.TextIOBase | io.BytesIO,
) -> ParsecColumns:
    """Read a PARSEC TAB/HB/DAT file into a column mapping.

    Parameters
    ----------
    source : str | Path | io.TextIOBase | io.BytesIO
        File path or text/binary stream.

    Returns
    -------
    dict[str, np.ndarray]
        Column arrays keyed by the native PARSEC header names.

    Raises
    ------
    ValueError
        If the data column count does not match the header.
    """
    if isinstance(source, (str, Path)):
        with open(source, "r") as handle:
            header = _header_tokens(handle.readline())
            data = np.loadtxt(handle)
    else:
        raw = source.read()
        if isinstance(raw, bytes):
            raw = raw.decode()
        text = io.StringIO(raw)
        header = _header_tokens(text.readline())
        data = np.loadtxt(text)

    data = np.atleast_2d(data)
    if data.shape[1] != len(header):
        raise ValueError(
            f"PARSEC table has {data.shape[1]} columns but header "
            f"has {len(header)}"
        )
    return {name: data[:, i] for i, name in enumerate(header)}


def convert_rosenfield2016_columns(
    raw: Mapping[str, np.ndarray],
) -> ParsecColumns:
    """Convert Rosenfield et al. (2016) MATCH columns to PARSEC columns.

    Parameters
    ----------
    raw : Mapping[str, np.ndarray]
        Native columns ``logAge``, ``Mass``, ``logTe``, ``Mbol``, ``logg`` and
        ``C/O``.

    Returns
    -------
    dict[str, np.ndarray]
        Physical columns ``MASS``, ``AGE``, ``LOG_L``, ``LOG_TE``, ``LOG_G``,
        ``LOG_R`` (radius in cm) and ``C_OVER_O``.

    Raises
    ------
    ValueError
        If a required native column is missing.
    """
    required = ("logAge", "Mass", "logTe", "Mbol", "logg", "C/O")
    missing = [name for name in required if name not in raw]
    if missing:
        raise ValueError(
            f"Rosenfield2016 track is missing columns {missing}"
        )
    mass = np.asarray(raw["Mass"], dtype=float)
    log_age = np.asarray(raw["logAge"], dtype=float)
    mbol = np.asarray(raw["Mbol"], dtype=float)
    log_l = (4.77 - mbol) / 2.5
    log_teff = np.asarray(raw["logTe"], dtype=float)
    log_g = np.asarray(raw["logg"], dtype=float)
    radius_cm = np.sqrt(
        G_CM3_G_S2_MSUN * mass / np.power(10.0, log_g)
    )
    return {
        "MASS": mass,
        "AGE": np.power(10.0, log_age),
        "LOG_L": log_l,
        "LOG_TE": log_teff,
        "LOG_G": log_g,
        "LOG_R": np.log10(radius_cm),
        "C_OVER_O": np.asarray(raw["C/O"], dtype=float),
    }


def read_parsec_table_file(path: Path) -> ParsecColumns:
    """Read one PARSEC table file from disk.

    Parameters
    ----------
    path : Path
        Native PARSEC text file.

    Returns
    -------
    dict[str, np.ndarray]
        Column arrays keyed by native column name.
    """
    with path.open("r") as handle:
        return read_parsec_columns(handle)


def _read_zip_columns(
    archive: zipfile.ZipFile,
) -> tuple[dict[str, ParsecColumns], dict[str, ParsecColumns]]:
    """Read all PARSEC TAB/HB members from an open rotation zip archive."""
    tabs: dict[str, ParsecColumns] = {}
    hbs: dict[str, ParsecColumns] = {}
    for name in sorted(archive.namelist()):
        if _is_ignored_member(name):
            continue
        base = Path(name).name
        info = parse_parsec_filename(base)
        if info is None:
            continue
        with archive.open(name) as handle:
            columns = read_parsec_columns(io.BytesIO(handle.read()))
        target = hbs if info.is_hb else tabs
        target[base] = columns
    return tabs, hbs


def _is_tar_source(path: Path) -> bool:
    """Return whether a path names a gzip/bzip/xz tar archive."""
    name = path.name.lower()
    return name.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz"))


def _read_tar_columns(
    archive: tarfile.TarFile,
    *,
    include_tabs: bool,
    include_hb: bool,
) -> tuple[dict[str, ParsecColumns], dict[str, ParsecColumns]]:
    """Read PARSEC TAB/HB members from an open tar archive."""
    tabs: dict[str, ParsecColumns] = {}
    hbs: dict[str, ParsecColumns] = {}
    for member in sorted(archive.getmembers(), key=lambda item: item.name):
        if not member.isfile() or _is_ignored_member(member.name):
            continue
        base = Path(member.name).name
        info = parse_parsec_filename(base)
        if info is None:
            continue
        if info.is_hb and not include_hb:
            continue
        if not info.is_hb and not include_tabs:
            continue
        handle = archive.extractfile(member)
        if handle is None:
            continue
        columns = read_parsec_columns(io.BytesIO(handle.read()))
        target = hbs if info.is_hb else tabs
        target[base] = columns
    return tabs, hbs


def _load_parsec_columns(
    source: str | Path,
    *,
    include_tabs: bool,
    include_hb: bool,
) -> tuple[dict[str, ParsecColumns], dict[str, ParsecColumns]]:
    """Load selected track kinds from a single-rotation PARSEC source."""
    path = Path(source)
    if path.is_dir():
        tabs: dict[str, ParsecColumns] = {}
        hbs: dict[str, ParsecColumns] = {}
        for child in sorted(path.iterdir()):
            if not child.is_file() or _is_ignored_member(child.name):
                continue
            info = parse_parsec_filename(child.name)
            if info is None:
                continue
            if info.is_hb and not include_hb:
                continue
            if not info.is_hb and not include_tabs:
                continue
            columns = read_parsec_table_file(child)
            target = hbs if info.is_hb else tabs
            target[child.name] = columns
        return tabs, hbs

    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            if not (include_tabs and include_hb):
                tabs = {}
                hbs = {}
                for name in sorted(archive.namelist()):
                    if _is_ignored_member(name):
                        continue
                    base = Path(name).name
                    info = parse_parsec_filename(base)
                    if info is None:
                        continue
                    if info.is_hb and not include_hb:
                        continue
                    if not info.is_hb and not include_tabs:
                        continue
                    with archive.open(name) as handle:
                        columns = read_parsec_columns(
                            io.BytesIO(handle.read())
                        )
                    target = hbs if info.is_hb else tabs
                    target[base] = columns
                return tabs, hbs
            return _read_zip_columns(archive)

    if _is_tar_source(path):
        with tarfile.open(path, "r:*") as archive:
            return _read_tar_columns(
                archive,
                include_tabs=include_tabs,
                include_hb=include_hb,
            )

    raise FileNotFoundError(f"unsupported PARSEC source: {source}")


def load_parsec_rotation_grid(
    source: str | Path,
) -> tuple[dict[str, ParsecColumns], dict[str, ParsecColumns]]:
    """Load TAB and HB columns from a rotation directory, zip or tar.

    Parameters
    ----------
    source : str | Path
        Directory, zip archive or tar archive containing a single rotation
        grid.

    Returns
    -------
    tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]
        ``(tab_tracks, hb_tracks)`` keyed by base filename.

    Raises
    ------
    FileNotFoundError
        If the source is neither a directory nor an archive.
    """
    return _load_parsec_columns(
        source,
        include_tabs=True,
        include_hb=True,
    )


def load_parsec_hb_tracks(source: str | Path) -> dict[str, ParsecColumns]:
    """Load only HB-track columns from a PARSEC rotation source.

    Parameters
    ----------
    source : str | Path
        PARSEC directory, zip archive or tar archive.

    Returns
    -------
    dict[str, dict[str, np.ndarray]]
        HB columns keyed by base filename.  TAB files are not parsed, which
        avoids loading large grids when only HB anchors are needed.
    """
    _, hbs = _load_parsec_columns(
        source,
        include_tabs=False,
        include_hb=True,
    )
    return hbs


def _collect_rotation_names(
    names: Iterable[str],
    grouped: dict[float, list[str]],
) -> None:
    """Collect native track names into rotation groups."""
    for name in names:
        if _is_ignored_member(name):
            continue
        base = Path(name).name
        info = parse_parsec_filename(base)
        if info is not None:
            grouped.setdefault(info.rotation, []).append(base)


def _rotation_from_tables(
    tabs: dict[str, ParsecColumns],
    hbs: dict[str, ParsecColumns],
) -> float:
    """Infer the rotation value from loaded PARSEC table names."""
    for mapping in (tabs, hbs):
        for name in mapping:
            info = parse_parsec_filename(name)
            if info is not None:
                return info.rotation
    raise ValueError("no recognizable PARSEC tracks in rotation source")


def list_parsec_rotation_files(
    source: str | Path,
) -> dict[float, tuple[str, ...]]:
    """List native track filenames grouped by rotation without parsing data.

    Supports a single rotation directory/zip, an extracted multi-rotation
    directory, and the official nested ``ALL_ROT_Z...zip`` archives.

    Parameters
    ----------
    source : str | Path
        PARSEC track source.

    Returns
    -------
    dict[float, tuple[str, ...]]
        Sorted native track filenames for each rotation value.

    Raises
    ------
    FileNotFoundError
        If the source does not exist or has an unsupported layout.
    """
    path = Path(source)
    grouped: dict[float, list[str]] = {}

    if path.is_dir():
        rotation_children = _rotation_children(path)
        if rotation_children:
            for child in rotation_children:
                for rotation, names in list_parsec_rotation_files(child).items():
                    grouped.setdefault(rotation, []).extend(names)
        else:
            for child in sorted(path.iterdir()):
                if child.is_file():
                    _collect_rotation_names([child.name], grouped)
    elif path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            inner = [
                name
                for name in names
                if name.lower().endswith(".zip")
                and not _is_ignored_member(name)
            ]
            if inner:
                for inner_name in sorted(inner):
                    data = archive.read(inner_name)
                    with zipfile.ZipFile(io.BytesIO(data)) as nested:
                        _collect_rotation_names(nested.namelist(), grouped)
            else:
                _collect_rotation_names(names, grouped)
    elif _is_tar_source(path):
        with tarfile.open(path, "r:*") as archive:
            names = [
                member.name
                for member in archive.getmembers()
                if member.isfile() and not _is_ignored_member(member.name)
            ]
        _collect_rotation_names(names, grouped)
    else:
        raise FileNotFoundError(f"unsupported PARSEC source: {source}")

    return {
        rotation: tuple(sorted(set(names)))
        for rotation, names in sorted(grouped.items())
    }


def _child_rotation(path: Path) -> float:
    """Return the rotation value encoded in a rotation child path."""
    match = _ROTATION_DIR_RE.search(path.name)
    if match is None:
        return float("inf")
    return float(match.group(1))


def _member_rotation(name: str) -> float:
    """Return the rotation value encoded in an outer zip member name."""
    match = _ROTATION_DIR_RE.search(Path(name).name)
    if match is None:
        return float("inf")
    return float(match.group(1))


def _rotation_children(path: Path) -> list[Path]:
    """Return rotation child paths sorted by rotation, preferring directories."""
    by_rotation: dict[float, Path] = {}
    for child in path.iterdir():
        if not _ROTATION_DIR_RE.search(child.name):
            continue
        if not (child.is_dir() or child.suffix == ".zip"):
            continue
        rotation = _child_rotation(child)
        existing = by_rotation.get(rotation)
        if existing is None or (child.is_dir() and not existing.is_dir()):
            by_rotation[rotation] = child
    return [by_rotation[rotation] for rotation in sorted(by_rotation)]


def _rotation_selected(
    rotation: float,
    rotations: Sequence[float] | None,
) -> bool:
    """Return whether a rotation should be yielded."""
    if rotations is None:
        return True
    return any(abs(rotation - float(value)) < 1.0e-6 for value in rotations)


def iter_parsec_rotation_grids(
    source: str | Path,
    *,
    rotations: Sequence[float] | None = None,
) -> Iterator[
    tuple[
        float,
        dict[str, ParsecColumns],
        dict[str, ParsecColumns],
    ]
]:
    """Iterate over rotation grids in a PARSEC source.

    Yields one rotation at a time so large nested archives are not loaded into
    memory simultaneously.

    Parameters
    ----------
    source : str | Path
        Single rotation directory/zip, extracted multi-rotation directory, or
        official nested ``ALL_ROT_Z...zip`` archive.
    rotations : Sequence[float] | None, optional
        Optional subset of rotation values to load.

    Yields
    ------
    tuple[float, dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]
        ``(rotation, tab_tracks, hb_tracks)``.

    Raises
    ------
    FileNotFoundError
        If the source does not exist or has an unsupported layout.
    """
    path = Path(source)
    if path.is_dir():
        rotation_children = _rotation_children(path)
        if rotation_children:
            for child in rotation_children:
                rotation = _child_rotation(child)
                if not _rotation_selected(rotation, rotations):
                    continue
                tabs, hbs = load_parsec_rotation_grid(child)
                yield _rotation_from_tables(tabs, hbs), tabs, hbs
            return
        tabs, hbs = load_parsec_rotation_grid(path)
        rotation = _rotation_from_tables(tabs, hbs)
        if _rotation_selected(rotation, rotations):
            yield rotation, tabs, hbs
        return

    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            inner = [
                name
                for name in names
                if name.lower().endswith(".zip")
                and not _is_ignored_member(name)
            ]
            if inner:
                for inner_name in sorted(inner, key=_member_rotation):
                    rotation = _member_rotation(inner_name)
                    if not _rotation_selected(rotation, rotations):
                        continue
                    data = archive.read(inner_name)
                    with zipfile.ZipFile(io.BytesIO(data)) as nested:
                        tabs, hbs = _read_zip_columns(nested)
                    if not tabs and not hbs:
                        continue
                    yield _rotation_from_tables(tabs, hbs), tabs, hbs
                return
            tabs, hbs = _read_zip_columns(archive)
            rotation = _rotation_from_tables(tabs, hbs)
            if _rotation_selected(rotation, rotations):
                yield rotation, tabs, hbs
            return

    if _is_tar_source(path):
        tabs, hbs = load_parsec_rotation_grid(path)
        rotation = _rotation_from_tables(tabs, hbs)
        if _rotation_selected(rotation, rotations):
            yield rotation, tabs, hbs
        return

    raise FileNotFoundError(f"unsupported PARSEC source: {source}")
