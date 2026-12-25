"""MIST bolometric-correction tables as jam multi-dimensional grids.

The MIST project distributes bolometric corrections as text tables for two
generations:

- v1.2: one file per ``[Fe/H]`` with ``Teff`` (linear), ``logg``, ``Av``,
  ``Rv`` and filter magnitudes; no ``[alpha/Fe]`` axis.
- v2.5: one file per ``([Fe/H], [alpha/Fe])`` pair with ``lgTef``, ``logg``,
  ``Fe_H``, ``a_Fe``, ``Av``, ``Rv`` and filter magnitudes.

This module converts either layout into one compressed jam ``.npz`` grid
with explicit axes ``log_teff, log_g, feh, alpha_feh, av, rv`` and a trailing
filter axis, and loads it as a ``MISTBCInterpolator``. Legacy jam files that
stored the alpha axis as ``afe`` are still accepted on load.
"""

from __future__ import annotations

import os
import tarfile
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from berliner.data import data_root, mist_bc_jam_path
from berliner.interpolation import RegularGridInterpolator

NDArrayFloat = npt.NDArray[np.floating]

MIST_BC_SCHEMA_VERSION = 1
MIST_BC_VERSIONS = ("1.2", "2.5")
SUPPORTED_VERSIONS = frozenset(MIST_BC_VERSIONS)


@dataclass(frozen=True)
class _MistHeader:
    """Column layout discovered in a MIST BC text file."""

    format_version: str
    filter_names: tuple[str, ...]


@dataclass(frozen=True)
class _MistParsedFile:
    """Parsed contents of one MIST BC text file."""

    header: _MistHeader
    log_teff_axis: NDArrayFloat
    log_g_axis: NDArrayFloat
    av_axis: NDArrayFloat
    rv_axis: NDArrayFloat
    feh: float
    afe: float
    values: np.ndarray


def _normalize_version(version: str) -> str:
    """Strip an optional leading ``v`` from a MIST version label."""
    return str(version).strip().lstrip("vV")


def _scan_mist_header(path: Path) -> tuple[_MistHeader, list[float]]:
    """Read a MIST BC file header and its first data row."""
    header_lines: list[str] = []
    first_row: list[float] | None = None
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            stripped = raw.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                header_lines.append(stripped)
                continue
            first_row = [float(token) for token in stripped.split()]
            break
    if first_row is None:
        raise ValueError(f"no data rows in MIST BC file: {path}")

    n_filters: int | None = None
    for idx, line in enumerate(header_lines):
        clean = line.lstrip("#").strip()
        if "filters" not in clean or "num Av" not in clean:
            continue
        for next_line in header_lines[idx + 1 :]:
            tokens = next_line.lstrip("#").strip().split()
            if tokens and tokens[0].isdigit():
                n_filters = int(tokens[0])
                break
        if n_filters is not None:
            break
    if n_filters is None or n_filters <= 0:
        raise ValueError(f"cannot find MIST BC metadata header in {path}")

    columns: list[str] | None = None
    format_version: str | None = None
    for line in header_lines:
        tokens = line.lstrip("#").strip().split()
        if not tokens:
            continue
        if tokens[0] == "lgTef" and any(token in ("logg", "Rv") for token in tokens):
            columns = tokens
            format_version = "2.5"
            break
        if tokens[0] == "Teff" and any(
            token in ("logg", "log[Fe/H]", "Rv") for token in tokens
        ):
            columns = tokens
            format_version = "1.2"
            break
    if columns is None or format_version is None:
        raise ValueError(f"cannot find MIST BC column header in {path}")
    if len(columns) < n_filters:
        raise ValueError(f"filter header shorter than metadata count in {path}")
    filter_names = tuple(columns[-n_filters:])
    n_param = 6 if format_version == "2.5" else 5
    if len(first_row) != n_param + len(filter_names):
        raise ValueError(
            f"column count mismatch in {path}: expected "
            f"{n_param + len(filter_names)}, got {len(first_row)}"
        )
    header = _MistHeader(
        format_version=format_version,
        filter_names=filter_names,
    )
    return header, first_row


def _constant_value(column: np.ndarray, name: str, path: Path) -> float:
    """Return the constant value of a metadata column."""
    value = float(column[0])
    if np.ptp(column) > 1.0e-6 * max(1.0, abs(value)):
        raise ValueError(f"non-constant {name} column in {path}")
    return value


def _parse_mist_bc_file(path: Path) -> _MistParsedFile:
    """Parse one MIST BC text file onto its local rectilinear grid."""
    header, _ = _scan_mist_header(path)
    data = np.loadtxt(path, comments="#", ndmin=2)
    n_param = 6 if header.format_version == "2.5" else 5
    n_filters = len(header.filter_names)
    if data.shape[1] != n_param + n_filters:
        raise ValueError(
            f"column count mismatch in {path}: expected "
            f"{n_param + n_filters}, got {data.shape[1]}"
        )
    if header.format_version == "2.5":
        log_teff = data[:, 0]
        log_g = data[:, 1]
        feh_col = data[:, 2]
        afe_col = data[:, 3]
        av_col = data[:, 4]
        rv_col = data[:, 5]
    else:
        teff = data[:, 0]
        if np.any(~np.isfinite(teff)) or np.any(teff <= 0.0):
            raise ValueError(f"invalid Teff in {path}")
        log_teff = np.log10(teff)
        log_g = data[:, 1]
        feh_col = data[:, 2]
        afe_col = np.zeros_like(feh_col)
        av_col = data[:, 3]
        rv_col = data[:, 4]

    feh = _constant_value(feh_col, "Fe_H", path)
    afe = _constant_value(afe_col, "a_Fe", path)
    bc = data[:, n_param:]

    log_teff_axis, t_idx = np.unique(log_teff, return_inverse=True)
    log_g_axis, g_idx = np.unique(log_g, return_inverse=True)
    av_axis, av_idx = np.unique(av_col, return_inverse=True)
    rv_axis, rv_idx = np.unique(rv_col, return_inverse=True)
    n_t = log_teff_axis.size
    n_g = log_g_axis.size
    n_av = av_axis.size
    n_rv = rv_axis.size
    if n_t * n_g * n_av * n_rv != data.shape[0]:
        raise ValueError(f"MIST BC table does not form a full grid: {path}")
    flat_idx = ((t_idx * n_g + g_idx) * n_av + av_idx) * n_rv + rv_idx
    if np.unique(flat_idx).size != data.shape[0]:
        raise ValueError(f"duplicate MIST BC grid points in {path}")
    values = np.empty((n_t, n_g, n_av, n_rv, n_filters), dtype=np.float32)
    values.reshape(-1, n_filters)[flat_idx] = bc.astype(np.float32)
    return _MistParsedFile(
        header=header,
        log_teff_axis=log_teff_axis,
        log_g_axis=log_g_axis,
        av_axis=av_axis,
        rv_axis=rv_axis,
        feh=feh,
        afe=afe,
        values=values,
    )


def _find_pair_index(nodes: np.ndarray, value: float, name: str) -> int:
    """Locate ``value`` on ``nodes`` and require an exact match."""
    idx = int(np.argmin(np.abs(nodes - value)))
    if not np.isclose(nodes[idx], value, rtol=0.0, atol=1.0e-6):
        raise ValueError(f"{name}={value} not found on grid {nodes}")
    return idx


def _list_mist_data_files(work_dir: Path) -> list[Path]:
    """Return candidate MIST data files under ``work_dir``."""
    files = sorted(
        path
        for path in work_dir.rglob("*")
        if path.is_file()
        and not path.name.startswith(".")
        and not path.name.lower().startswith("readme")
    )
    if not files:
        raise ValueError(f"no MIST BC files found under {work_dir}")
    return files


def save_mist_bc_jam(
    source: str | Path,
    output_path: str | Path,
    *,
    version: str | None = None,
    filter_set: str | None = None,
) -> Path:
    """Convert a MIST BC archive/directory into one jam ``.npz`` grid.

    Parameters
    ----------
    source : str | Path
        Either a ``.txz`` archive or an extracted directory with MIST BC text
        files.
    output_path : str | Path
        Destination ``.npz`` path; parent directories are created.
    version : str | None, optional
        MIST version (``"1.2"`` or ``"2.5"``).  If omitted it is inferred from
        ``source`` path components or the file column layout.
    filter_set : str | None, optional
        Filter system name.  If omitted it is inferred from an archive name.

    Returns
    -------
    Path
        The written jam file path.
    """
    source_path = Path(source)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if source_path.is_dir():
        work_dir = source_path
    elif source_path.is_file():
        temp_dir = tempfile.TemporaryDirectory(
            prefix=".mist_bc_", dir=str(out_path.parent)
        )
        with tarfile.open(source_path, mode="r:xz") as archive:
            try:
                archive.extractall(path=temp_dir.name, filter="data")
            except TypeError:  # pragma: no cover - Python < 3.12
                archive.extractall(path=temp_dir.name)
        work_dir = Path(temp_dir.name)
    else:
        raise FileNotFoundError(f"MIST BC source not found: {source_path}")

    try:
        if filter_set is None:
            name = source_path.name
            for suffix in (".txz", ".tar.xz"):
                if name.endswith(suffix):
                    name = name[: -len(suffix)]
                    break
            else:
                raise ValueError("filter_set is required when source is a directory")
            filter_set = name

        files = _list_mist_data_files(work_dir)
        entries: list[tuple[Path, _MistHeader, float, float]] = []
        feh_values: set[float] = set()
        afe_values: set[float] = set()
        ref_header: _MistHeader | None = None
        for path in files:
            header, first_row = _scan_mist_header(path)
            if header.format_version == "2.5":
                feh = float(first_row[2])
                afe = float(first_row[3])
            else:
                feh = float(first_row[2])
                afe = 0.0
            if ref_header is None:
                ref_header = header
            else:
                if (
                    header.format_version != ref_header.format_version
                    or header.filter_names != ref_header.filter_names
                ):
                    raise ValueError(f"inconsistent MIST BC format in {path}")
            feh_values.add(feh)
            afe_values.add(afe)
            entries.append((path, header, feh, afe))
        if ref_header is None:
            raise ValueError("no MIST BC files parsed")
        if version is None:
            inferred = None
            for part in source_path.parts:
                normalized = part.lstrip("vV")
                if normalized in SUPPORTED_VERSIONS:
                    inferred = normalized
                    break
            version_label = inferred or ref_header.format_version
        else:
            version_label = _normalize_version(version)
        if (
            version_label in SUPPORTED_VERSIONS
            and version_label != ref_header.format_version
        ):
            raise ValueError(
                f"version={version_label} does not match file layout "
                f"{ref_header.format_version}"
            )

        feh_nodes = np.array(sorted(feh_values), dtype=np.float64)
        if ref_header.format_version == "2.5":
            afe_nodes = np.array(sorted(afe_values), dtype=np.float64)
        else:
            afe_nodes = np.array([0.0], dtype=np.float64)
        expected_files = feh_nodes.size * afe_nodes.size
        if len(entries) != expected_files:
            raise ValueError(
                f"expected {expected_files} MIST BC files for "
                f"{feh_nodes.size} FeH x {afe_nodes.size} aFe, got {len(entries)}"
            )

        values: np.ndarray | None = None
        ref_axes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        filled = np.zeros((feh_nodes.size, afe_nodes.size), dtype=bool)
        n_filters = len(ref_header.filter_names)
        for path, header, feh, afe in entries:
            parsed = _parse_mist_bc_file(path)
            if values is None:
                ref_axes = (
                    parsed.log_teff_axis,
                    parsed.log_g_axis,
                    parsed.av_axis,
                    parsed.rv_axis,
                )
                values = np.empty(
                    (
                        ref_axes[0].size,
                        ref_axes[1].size,
                        feh_nodes.size,
                        afe_nodes.size,
                        ref_axes[2].size,
                        ref_axes[3].size,
                        n_filters,
                    ),
                    dtype=np.float32,
                )
            else:
                assert ref_axes is not None
                for got, expected in zip(
                    (
                        parsed.log_teff_axis,
                        parsed.log_g_axis,
                        parsed.av_axis,
                        parsed.rv_axis,
                    ),
                    ref_axes,
                ):
                    if got.size != expected.size or not np.allclose(got, expected):
                        raise ValueError(f"inconsistent grid axes in {path}")
            fi = _find_pair_index(feh_nodes, parsed.feh, "FeH")
            ai = _find_pair_index(afe_nodes, parsed.afe, "aFe")
            if filled[fi, ai]:
                raise ValueError(f"duplicate FeH/aFe table: {path}")
            values[:, :, fi, ai, :, :, :] = parsed.values
            filled[fi, ai] = True
        if values is None or ref_axes is None:
            raise ValueError("no MIST BC tables loaded")
        if not np.all(filled):
            raise ValueError("incomplete MIST BC FeH/aFe grid")

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out_path.name}.", suffix=".npz", dir=out_path.parent
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            np.savez_compressed(
                tmp_path,
                schema_version=np.int64(MIST_BC_SCHEMA_VERSION),
                source=np.array("mist"),
                version=np.array(version_label),
                filter_set=np.array(filter_set),
                filter_names=np.array(ref_header.filter_names),
                log_teff=ref_axes[0].astype(np.float64),
                log_g=ref_axes[1].astype(np.float64),
                feh=feh_nodes,
                alpha_feh=afe_nodes,
                av=ref_axes[2].astype(np.float64),
                rv=ref_axes[3].astype(np.float64),
                values=values,
            )
            os.replace(tmp_path, out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return out_path
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


@dataclass(frozen=True)
class MISTBCInterpolator:
    """Multilinear interpolator for a jam MIST BC grid.

    Parameters
    ----------
    version : str
        MIST BC version, ``"1.2"`` or ``"2.5"``.
    filter_names : tuple[str, ...]
        Filter names along the trailing output dimension.
    log_teff, log_g, feh, alpha_feh, av, rv : NDArrayFloat
        Explicit grid axes of the jam product (singleton axes are allowed).
    interpolator : RegularGridInterpolator
        Interpolator over the non-singleton axes.
    axis_names : tuple[str, ...]
        Names of the non-singleton axes, in interpolator order.
    bounds_error : bool, optional
        Whether out-of-grid queries raise instead of returning ``fill_value``.
    """

    version: str
    filter_names: tuple[str, ...]
    log_teff: NDArrayFloat
    log_g: NDArrayFloat
    feh: NDArrayFloat
    alpha_feh: NDArrayFloat
    av: NDArrayFloat
    rv: NDArrayFloat
    _interpolator: RegularGridInterpolator = field(repr=False, compare=False)
    _axis_names: tuple[str, ...] = field(repr=False, compare=False)
    bounds_error: bool = False

    @property
    def n_filters(self) -> int:
        """Number of filters in the trailing output dimension."""
        return len(self.filter_names)

    def __call__(
        self,
        log_teff: npt.ArrayLike,
        log_g: npt.ArrayLike,
        feh: npt.ArrayLike,
        av: npt.ArrayLike = 0.0,
        *,
        alpha_feh: npt.ArrayLike = 0.0,
        rv: npt.ArrayLike = 3.1,
    ) -> NDArrayFloat:
        return self.bc(
            log_teff,
            log_g,
            feh,
            av,
            alpha_feh=alpha_feh,
            rv=rv,
        )

    def bc(
        self,
        log_teff: npt.ArrayLike,
        log_g: npt.ArrayLike,
        feh: npt.ArrayLike,
        av: npt.ArrayLike = 0.0,
        *,
        alpha_feh: npt.ArrayLike = 0.0,
        rv: npt.ArrayLike = 3.1,
    ) -> NDArrayFloat:
        """Evaluate MIST bolometric corrections.

        Parameters
        ----------
        log_teff : npt.ArrayLike
            Logarithmic effective temperature ``log10(Teff / K)``.
        log_g : npt.ArrayLike
            Logarithmic surface gravity ``log10(g / (cm s^-2))``.
        feh : npt.ArrayLike
            Metallicity ``[Fe/H]``.
        av : npt.ArrayLike, optional
            V-band extinction in magnitudes.
        alpha_feh : npt.ArrayLike, optional
            Alpha-element enhancement ``[alpha/Fe]``.  Must be zero for
            v1.2 tables, which have no alpha axis.
        rv : npt.ArrayLike, optional
            Total-to-selective extinction ratio.  Currently only ``3.1`` is
            tabulated.

        Returns
        -------
        npt.NDArray[np.floating]
            Bolometric corrections with shape
            ``broadcast_shape + (n_filters,)``.
        """
        log_teff_arr = np.asarray(log_teff, dtype=float)
        log_g_arr = np.asarray(log_g, dtype=float)
        feh_arr = np.asarray(feh, dtype=float)
        av_arr = np.asarray(av, dtype=float)
        alpha_arr = np.asarray(alpha_feh, dtype=float)
        rv_arr = np.asarray(rv, dtype=float)

        shape = np.broadcast_shapes(
            log_teff_arr.shape,
            log_g_arr.shape,
            feh_arr.shape,
            av_arr.shape,
            alpha_arr.shape,
            rv_arr.shape,
        )
        log_teff_b = np.broadcast_to(log_teff_arr, shape).astype(float, copy=False)
        log_g_b = np.broadcast_to(log_g_arr, shape).astype(float, copy=False)
        feh_b = np.broadcast_to(feh_arr, shape).astype(float, copy=False)
        av_b = np.broadcast_to(av_arr, shape).astype(float, copy=False)
        alpha_b = np.broadcast_to(alpha_arr, shape).astype(float, copy=False)
        rv_b = np.broadcast_to(rv_arr, shape).astype(float, copy=False)

        if np.any(~np.isfinite(log_teff_b)):
            raise ValueError("log_teff must be finite")
        if np.any(~np.isfinite(log_g_b)):
            raise ValueError("log_g must be finite")
        if np.any(~np.isfinite(feh_b)):
            raise ValueError("feh must be finite")
        if np.any(~np.isfinite(av_b)):
            raise ValueError("av must be finite")
        if np.any(~np.isfinite(alpha_b)):
            raise ValueError("alpha_feh must be finite")
        if np.any(~np.isfinite(rv_b)):
            raise ValueError("rv must be finite")

        if self.alpha_feh.size == 1 and np.any(
            ~np.isclose(alpha_b, self.alpha_feh[0], rtol=0.0, atol=1.0e-8)
        ):
            raise ValueError(
                f"MIST v{self.version} tables have no alpha axis; "
                f"only alpha_feh={self.alpha_feh[0]:g} is supported"
            )
        if self.rv.size == 1 and np.any(
            ~np.isclose(rv_b, self.rv[0], rtol=0.0, atol=1.0e-8)
        ):
            raise ValueError(
                f"only Rv={self.rv[0]:g} is tabulated for this MIST BC table"
            )

        values = {
            "log_teff": log_teff_b,
            "log_g": log_g_b,
            "feh": feh_b,
            "alpha_feh": alpha_b,
            "av": av_b,
            "rv": rv_b,
        }
        points = np.column_stack(
            [np.ravel(values[name]) for name in self._axis_names]
        )
        out = self._interpolator(points)
        return out.reshape(shape + (self.n_filters,))


def load_mist_bc(
    version: str,
    filter_set: str,
    *,
    path: str | Path | None = None,
    root: str | Path | None = None,
    filters: Sequence[str] | None = None,
    bounds_error: bool = False,
    fill_value: float = np.nan,
    auto_build: bool = False,
) -> MISTBCInterpolator:
    """Load a jam MIST BC grid.

    Parameters
    ----------
    version : str
        MIST BC version, ``"1.2"`` or ``"2.5"`` (leading ``"v"`` accepted).
    filter_set : str
        MIST filter system name.
    path : str | Path | None, optional
        Explicit path to a jam ``.npz`` file.  When omitted the path is
        resolved from ``berliner.data.mist_bc_jam_path``.
    root : str | Path | None, optional
        Explicit data root used when ``path`` is omitted.
    filters : Sequence[str] | None, optional
        Optional subset/order of filters to keep.
    bounds_error, fill_value : optional
        Out-of-grid interpolation behaviour.
    auto_build : bool, optional
        If ``True`` and the jam file is missing, try to build it from
        ``<data_root>/raw/mist/v<version>/bc/<filter_set>.txz`` (or an
        extracted directory).

    Returns
    -------
    MISTBCInterpolator
        Interpolator over the requested jam MIST BC grid.
    """
    version_label = _normalize_version(version)
    file_path = (
        Path(path)
        if path is not None
        else mist_bc_jam_path(version_label, filter_set, root=root)
    )
    if not file_path.is_file():
        if auto_build:
            raw_base = data_root(root) / "raw" / "mist" / f"v{version_label}" / "bc"
            candidates = [
                raw_base / f"{filter_set}.txz",
                raw_base / filter_set,
            ]
            source = next((c for c in candidates if c.exists()), None)
            if source is not None:
                save_mist_bc_jam(
                    source,
                    file_path,
                    version=version_label,
                    filter_set=filter_set,
                )
        if not file_path.is_file():
            raise FileNotFoundError(
                f"MIST BC jam file not found: {file_path}. "
                "Run save_mist_bc_jam(...) or set auto_build=True."
            )

    with np.load(file_path, allow_pickle=False) as data:
        schema = int(np.asarray(data["schema_version"]).item())
        if schema != MIST_BC_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported MIST BC schema {schema}; "
                f"expected {MIST_BC_SCHEMA_VERSION}"
            )
        if str(np.asarray(data["source"]).item()) != "mist":
            raise ValueError("not a MIST BC jam file")
        stored_version = str(np.asarray(data["version"]).item())
        if stored_version != version_label:
            raise ValueError(
                f"file contains MIST v{stored_version}, requested v{version_label}"
            )
        filter_names = tuple(str(v) for v in np.asarray(data["filter_names"]).tolist())
        log_teff = np.asarray(data["log_teff"], dtype=float)
        log_g = np.asarray(data["log_g"], dtype=float)
        feh = np.asarray(data["feh"], dtype=float)
        alpha_key = "alpha_feh" if "alpha_feh" in data else "afe"
        alpha_feh = np.asarray(data[alpha_key], dtype=float)
        av = np.asarray(data["av"], dtype=float)
        rv = np.asarray(data["rv"], dtype=float)
        values = np.asarray(data["values"])

    if filters is not None:
        selected = tuple(str(name) for name in filters)
        index_by_name = {name: idx for idx, name in enumerate(filter_names)}
        missing = [name for name in selected if name not in index_by_name]
        if missing:
            raise ValueError(f"unknown MIST BC filters: {missing}")
        values = values[..., [index_by_name[name] for name in selected]]
        filter_names = selected

    axes_all = (
        ("log_teff", log_teff),
        ("log_g", log_g),
        ("feh", feh),
        ("alpha_feh", alpha_feh),
        ("av", av),
        ("rv", rv),
    )
    axis_names: list[str] = []
    axes: list[np.ndarray] = []
    index: list[int | slice] = [slice(None)] * (len(axes_all) + 1)
    for dim, (name, axis) in enumerate(axes_all):
        if axis.size > 1:
            axis_names.append(name)
            axes.append(axis)
        else:
            index[dim] = 0
    values_squeezed = values[tuple(index)]
    interpolator = RegularGridInterpolator(
        tuple(axes),
        values_squeezed,
        bounds_error=bounds_error,
        fill_value=fill_value,
    )
    return MISTBCInterpolator(
        version=version_label,
        filter_names=filter_names,
        log_teff=log_teff,
        log_g=log_g,
        feh=feh,
        alpha_feh=alpha_feh,
        av=av,
        rv=rv,
        _interpolator=interpolator,
        _axis_names=tuple(axis_names),
        bounds_error=bounds_error,
    )
