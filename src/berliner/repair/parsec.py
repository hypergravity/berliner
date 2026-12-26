"""Explicit, traceable repair of PARSEC evolutionary tracks.

The repair pipeline:

1. inspects the native PARSEC grid coverage (rotations, masses, HB files);
2. stitches TAB and non-rotating HB segments for low-mass tracks using
   ``M_TRGB`` and the shared ZAHB grid;
3. resamples the stitched tracks onto the versioned PARSEC EEP convention;
4. returns structured reports and provenance without mutating input arrays.
"""

from __future__ import annotations

import json
import math
import os
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from berliner.adapters.parsec import (
    convert_rosenfield2016_columns,
    iter_parsec_rotation_grids,
    list_parsec_rotation_files,
    load_parsec_hb_tracks,
    load_parsec_rotation_grid,
    parse_parsec_filename,
    parsec_spec_from_version,
)
from berliner.coordinates.eep import (
    G_CM3_G_S2_MSUN,
    HB_GLOBAL_EEP_OFFSET,
    PARSEC_V12S_R16_NATIVE_SPEC,
    PARSEC_V12S_R16_SPEC,
    PARSEC_V12S_SPEC,
    PARSEC_V20_SPEC,
    STRICT_ORDER,
    EEPMetricConfig,
    EEPSpec,
    detect_hb_events,
    detect_primary_events,
    resample_to_eep,
)

from .report import RepairIssue, RepairReport

if TYPE_CHECKING:
    from berliner.isochrones import Track

NDArrayFloat = npt.NDArray[np.float64]
PARSEC_GRID_NPZ_SCHEMA = "berliner.tracks.parsec.grid.v1"
PARSEC_R16_FORMAT_VERSION = "rosenfield2016"
HB_MASS_CLAMP_TOLERANCE = 0.1
# R16 MATCH EEP track layout (row counts and primary boundary rows).
_R16_VLMS_ROWS = 600
_R16_HB_ROWS = 600
_R16_HB_END_CHEB_ROW = 500
_R16_LOW_MASS_ROWS = 1100
_R16_MASSIVE_ROWS = 1730
_R16_AGB_ROWS = 1930
_R16_ZAMS_SEARCH_ROWS = 400
_R16_MS_TMIN_ROW = 400
_R16_TAMS_ROW = 600
_R16_RGBTIP_ROW = 1100
_R16_HE_BEG_ROW = 1130
_R16_END_CHEB_ROW = 1630
_R16_TPAGB_BEG_ROW = 1730
_PARSEC_JAM_COLUMNS = (
    "eep",
    "age",
    "mass",
    "log_l",
    "log_teff",
    "log_tc",
    "log_rhoc",
    "center_h1",
    "center_he4",
    "he_core_mass",
    "c_core_mass",
    "log_r",
    "log_g",
    "c_over_o",
)
_CORE_REPAIR_COLUMNS = frozenset(
    {
        "eep",
        "MASS",
        "AGE",
        "LOG_L",
        "LOG_TE",
        "LOG_TC",
        "LOG_RHC",
        "RSTAR",
        "LOG_R",
        "QHEL",
        "QCAROX",
        "XH1_CEN",
        "XHE4_CEN",
        "H_CEN",
        "HE_CEN",
        "M_CORE_HE",
        "M_CORE_C",
    }
)

_OFFICIAL_ISO_RE = re.compile(
    r"^PARSECv(?P<version>[0-9.]+s?)"
    r"(?:_[A-Za-z0-9]+)*_"
    r"(?:rot(?P<rot>[0-9.]+)_)?Z(?P<z>[0-9.]+)_logAge.*\.dat$"
)


class ParsecRepairError(ValueError):
    """Error raised when a PARSEC track cannot be repaired."""


@dataclass(frozen=True)
class ParsecRotationCoverage:
    """Native track coverage for one PARSEC rotation."""

    rotation: float
    tab_masses: tuple[float, ...]
    hb_masses: tuple[float, ...]

    @property
    def n_tracks(self) -> int:
        """Number of native TAB tracks."""
        return len(self.tab_masses)

    @property
    def n_hb_tracks(self) -> int:
        """Number of native HB tracks."""
        return len(self.hb_masses)

    @property
    def initial_mass_range(self) -> tuple[float, float] | None:
        """Minimum and maximum native TAB initial masses."""
        if not self.tab_masses:
            return None
        return (self.tab_masses[0], self.tab_masses[-1])

    @property
    def has_hb(self) -> bool:
        """Whether native HB files are present for this rotation."""
        return bool(self.hb_masses)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return {
            "rotation": self.rotation,
            "n_tracks": self.n_tracks,
            "n_hb_tracks": self.n_hb_tracks,
            "initial_mass_min": (
                self.initial_mass_range[0]
                if self.initial_mass_range is not None
                else None
            ),
            "initial_mass_max": (
                self.initial_mass_range[1]
                if self.initial_mass_range is not None
                else None
            ),
            "tab_masses": list(self.tab_masses),
            "hb_masses": list(self.hb_masses),
            "has_hb": self.has_hb,
        }


@dataclass(frozen=True)
class ParsecGridCoverage:
    """Native coverage of one PARSEC metallicity grid."""

    source: str
    format_version: str | None
    metallicity: float | None
    helium: float | None
    rotations: tuple[ParsecRotationCoverage, ...]

    @property
    def rotation_values(self) -> tuple[float, ...]:
        """Rotation values present in the grid."""
        return tuple(item.rotation for item in self.rotations)

    @property
    def initial_mass_range(self) -> tuple[float, float] | None:
        """Minimum and maximum native initial masses over all rotations."""
        ranges = [
            item.initial_mass_range
            for item in self.rotations
            if item.initial_mass_range is not None
        ]
        if not ranges:
            return None
        return (min(item[0] for item in ranges), max(item[1] for item in ranges))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        mass_range = self.initial_mass_range
        return {
            "source": self.source,
            "format_version": self.format_version,
            "metallicity": self.metallicity,
            "helium": self.helium,
            "initial_mass_min": mass_range[0] if mass_range else None,
            "initial_mass_max": mass_range[1] if mass_range else None,
            "rotations": [item.to_dict() for item in self.rotations],
        }


@dataclass(frozen=True)
class ParsecTrackRepair:
    """Repair result for one PARSEC track."""

    columns: dict[str, np.ndarray]
    route: Literal["direct", "stitched_hb", "direct_truncated"]
    issues: tuple[RepairIssue, ...] = ()
    m_trgb: float | None = None
    hb_interp_mass: float | None = None
    hb_age_offset: float | None = None

    def details(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the repair route."""
        eep = np.asarray(self.columns["eep"], dtype=float)
        return {
            "route": self.route,
            "n_eep": int(eep.size),
            "eep_min": float(eep[0]),
            "eep_max": float(eep[-1]),
            "m_trgb": self.m_trgb,
            "hb_interp_mass": self.hb_interp_mass,
            "hb_age_offset": self.hb_age_offset,
        }


@dataclass(frozen=True)
class ParsecRotationRepairResult:
    """Repaired tracks and provenance for one PARSEC rotation."""

    rotation: float
    tracks: tuple[tuple[float, dict[str, np.ndarray]], ...]
    vlms_tracks: tuple[tuple[float, dict[str, np.ndarray]], ...]
    details: dict[str, Any]
    fits_path: Path | None = None
    vlms_fits_path: Path | None = None
    hb_tracks: tuple[tuple[float, dict[str, np.ndarray]], ...] = ()


@dataclass(frozen=True)
class ParsecRepairResult:
    """Complete repair result for one PARSEC metallicity grid."""

    coverage: ParsecGridCoverage
    rotations: tuple[ParsecRotationRepairResult, ...]
    report: RepairReport
    validation: dict[str, Any] | None = None

    def rotation(self, value: float) -> ParsecRotationRepairResult:
        """Return the repaired rotation matching ``value``.

        Parameters
        ----------
        value : float
            Rotation value.

        Returns
        -------
        ParsecRotationRepairResult
            Matching rotation result.

        Raises
        ------
        KeyError
            If the rotation is not present.
        """
        for item in self.rotations:
            if math.isclose(item.rotation, float(value), abs_tol=1.0e-6):
                return item
        raise KeyError(f"rotation {value!r} not found")


def inspect_parsec_grid(source: str | Path) -> ParsecGridCoverage:
    """Inspect native PARSEC grid coverage without loading track arrays.

    Parameters
    ----------
    source : str | Path
        Single rotation directory/zip, extracted multi-rotation directory, or
        official nested ``ALL_ROT_Z...zip`` archive.

    Returns
    -------
    ParsecGridCoverage
        Coverage of rotations and initial masses.

    Raises
    ------
    ValueError
        If no PARSEC tracks are found or metadata are inconsistent.
    """
    files = list_parsec_rotation_files(source)
    if not files:
        raise ValueError(f"no recognizable PARSEC tracks found in {source}")
    rotations: list[ParsecRotationCoverage] = []
    versions: set[str] = set()
    metallicities: set[float] = set()
    heliums: set[float] = set()
    for rotation, names in sorted(files.items()):
        infos = [
            info
            for name in names
            if (info := parse_parsec_filename(name)) is not None
        ]
        if not infos:
            continue
        versions.update(info.format_version for info in infos)
        metallicities.update(info.metallicity for info in infos)
        heliums.update(info.helium for info in infos)
        tab_masses = tuple(
            sorted({info.initial_mass for info in infos if not info.is_hb})
        )
        hb_masses = tuple(
            sorted({info.initial_mass for info in infos if info.is_hb})
        )
        rotations.append(
            ParsecRotationCoverage(
                rotation=float(rotation),
                tab_masses=tab_masses,
                hb_masses=hb_masses,
            )
        )
    if not rotations:
        raise ValueError(f"no recognized PARSEC filenames in {source}")
    if len(versions) != 1:
        raise ValueError(f"PARSEC source mixes format versions: {versions}")
    if len(metallicities) != 1 or len(heliums) != 1:
        raise ValueError(
            "PARSEC source mixes metallicities or helium contents: "
            f"Z={sorted(metallicities)}, Y={sorted(heliums)}"
        )
    return ParsecGridCoverage(
        source=str(source),
        format_version=next(iter(versions)),
        metallicity=next(iter(metallicities)),
        helium=next(iter(heliums)),
        rotations=tuple(rotations),
    )


class ParsecHBGrid:
    """Non-rotating PARSEC HB grid resampled onto HB-local EEPs.

    Parameters
    ----------
    hb_tracks : Mapping[str, Mapping[str, np.ndarray]]
        Native PARSEC HB tracks keyed by filename.
    spec : EEPSpec, optional
        Versioned PARSEC EEP specification.
    """

    def __init__(
        self,
        hb_tracks: Mapping[str, Mapping[str, np.ndarray]],
        *,
        spec: EEPSpec | None = None,
        extra_templates: Mapping[
            float, Mapping[str, np.ndarray]
        ] | None = None,
    ) -> None:
        if not hb_tracks:
            raise ValueError("no PARSEC HB tracks supplied")
        if spec is None:
            spec = PARSEC_V20_SPEC
        hb_anchors = spec.hb_local_anchors
        if hb_anchors is None:
            raise ValueError(f"EEP spec {spec.name!r} has no HB anchors")

        prepared: list[tuple[float, dict[str, np.ndarray]]] = []
        for name, columns in hb_tracks.items():
            info = parse_parsec_filename(name)
            if info is None:
                continue
            n_rows = len(next(iter(columns.values())))
            if n_rows < 30:
                continue
            if spec.metric.tc_scale != 0.0 and "LOG_TC" not in columns:
                continue
            events = detect_hb_events(columns, spec=spec)
            if events["TACHeB"] < 0:
                continue
            if events["TPAGB"] < 0:
                events["TPAGB"] = n_rows - 1
            resampled = resample_to_eep(
                columns,
                events,
                anchor_index=hb_anchors,
                metric=spec.metric,
                spec=spec,
            )
            mass_key = "MASS" if "MASS" in columns else "star_mass"
            zahb_mass = float(np.asarray(columns[mass_key])[0])
            prepared.append((zahb_mass, resampled))

        if len(prepared) < 2:
            raise ValueError("need at least two valid HB tracks")

        prepared.sort(key=lambda item: item[0])
        base_max = prepared[-1][0]
        base_columns = tuple(prepared[0][1].keys())
        if extra_templates:
            for mass, columns in sorted(extra_templates.items()):
                if float(mass) <= base_max + 5.0e-3:
                    continue
                missing = [key for key in base_columns if key not in columns]
                if missing:
                    raise ValueError(
                        "extra PARSEC HB template is missing columns "
                        f"{missing}"
                    )
                prepared.append(
                    (
                        float(mass),
                        {key: np.asarray(columns[key], dtype=float) for key in base_columns},
                    )
                )
            prepared.sort(key=lambda item: item[0])
        self._initialize_from_prepared(prepared, spec)

    def _initialize_from_prepared(
        self,
        prepared: list[tuple[float, dict[str, np.ndarray]]],
        spec: EEPSpec,
    ) -> None:
        """Initialize array storage from sorted prepared HB tracks."""
        masses = np.array([item[0] for item in prepared], dtype=float)
        if np.any(np.diff(masses) <= 0.0):
            raise ValueError("PARSEC HB ZAHB masses must be strictly increasing")
        self.spec = spec
        self.mass = masses
        self.columns = tuple(prepared[0][1].keys())
        self.n_eep = len(prepared[0][1]["eep"])
        self.eep_local = np.asarray(prepared[0][1]["eep"], dtype=float)
        self.grid: dict[str, np.ndarray] = {}
        for key in self.columns:
            self.grid[key] = np.stack(
                [np.asarray(item[1][key], dtype=float) for item in prepared],
                axis=0,
            )

    @classmethod
    def from_resampled(
        cls,
        tracks: Mapping[float, Mapping[str, np.ndarray]],
        *,
        spec: EEPSpec,
    ) -> ParsecHBGrid:
        """Build an HB grid from tracks already resampled in HB-local EEPs.

        Parameters
        ----------
        tracks : Mapping[float, Mapping[str, np.ndarray]]
            HB-local EEP tracks keyed by ZAHB mass.
        spec : EEPSpec
            Versioned PARSEC EEP specification.

        Returns
        -------
        ParsecHBGrid
            Grid ready for clamping and interpolation.

        Raises
        ------
        ValueError
            If fewer than two tracks are supplied, the spec has no HB anchors,
            or masses are not strictly increasing.
        """
        if spec.hb_local_anchors is None:
            raise ValueError(f"EEP spec {spec.name!r} has no HB anchors")
        if len(tracks) < 2:
            raise ValueError("need at least two valid HB tracks")
        prepared = sorted(
            (
                (
                    float(mass),
                    {
                        key: np.asarray(value, dtype=float)
                        for key, value in columns.items()
                    },
                )
                for mass, columns in tracks.items()
            ),
            key=lambda item: item[0],
        )
        grid = cls.__new__(cls)
        grid._initialize_from_prepared(prepared, spec)
        return grid

    def clamp_mass(
        self,
        mass: float,
        *,
        report: RepairReport | None = None,
        rotation: float | None = None,
        initial_mass: float | None = None,
    ) -> float:
        """Validate and clamp an ``M_TRGB`` mass against the HB grid range.

        Parameters
        ----------
        mass : float
            Mass at the RGB tip.
        report : RepairReport | None, optional
            Report to receive a clamping warning.
        rotation : float | None, optional
            Rotation context for the report.
        initial_mass : float | None, optional
            Initial mass context for the report.

        Returns
        -------
        float
            Clamped mass inside the HB ZAHB range.

        Raises
        ------
        ParsecRepairError
            If ``mass`` is more than ``HB_MASS_CLAMP_TOLERANCE`` Msun outside
            the HB grid.
        """
        mass = float(mass)
        if not math.isfinite(mass) or mass <= 0.0:
            raise ParsecRepairError(f"invalid M_TRGB={mass!r}")
        lo = float(self.mass[0])
        hi = float(self.mass[-1])
        tolerance = HB_MASS_CLAMP_TOLERANCE
        if mass < lo - tolerance or mass > hi + tolerance:
            raise ParsecRepairError(
                f"M_TRGB={mass:.6f} outside HB ZAHB mass range "
                f"[{lo:.6f}, {hi:.6f}]"
            )
        clamped = mass
        if mass < lo:
            clamped = lo
        elif mass > hi:
            clamped = hi
        if clamped != mass:
            message = (
                f"M_TRGB={mass:.6f} clamped to HB ZAHB boundary "
                f"{clamped:.6f}"
            )
            if report is not None:
                report.add_issue(
                    "warning",
                    "HB_MASS_CLAMPED",
                    message,
                    m_trgb=mass,
                    clamped_mass=clamped,
                    hb_mass_min=lo,
                    hb_mass_max=hi,
                    rotation=rotation,
                    initial_mass=initial_mass,
                )
            else:
                warnings.warn(message, stacklevel=2)
        return clamped

    def interpolate_at_mass(
        self,
        mass: float,
        *,
        report: RepairReport | None = None,
        rotation: float | None = None,
        initial_mass: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Interpolate the HB EEP grid at a ZAHB mass.

        Parameters
        ----------
        mass : float
            ZAHB mass in solar masses.
        report : RepairReport | None, optional
            Report for clamping warnings.
        rotation : float | None, optional
            Rotation context.
        initial_mass : float | None, optional
            Initial mass context.

        Returns
        -------
        dict[str, np.ndarray]
            Interpolated HB track columns.
        """
        clamped = self.clamp_mass(
            mass,
            report=report,
            rotation=rotation,
            initial_mass=initial_mass,
        )
        output: dict[str, np.ndarray] = {}
        for key in self.columns:
            values = np.empty(self.n_eep, dtype=float)
            for index in range(self.n_eep):
                values[index] = float(
                    np.interp(clamped, self.mass, self.grid[key][:, index])
                )
            output[key] = values
        return output


def _has_standard_columns(
    columns: Mapping[str, np.ndarray],
    spec: EEPSpec,
) -> bool:
    """Return whether a PARSEC track has columns required by the EEP spec."""
    if spec.family == "parsec" and spec.version == "2.0":
        return "LOG_TC" in columns and "LOG_RHC" in columns
    required = ("MASS", "AGE", "LOG_L", "LOG_TE", "LOG_R")
    if spec.version == "1.2s":
        required += ("H_CEN", "HE_CEN", "M_CORE_HE", "M_CORE_C")
    return all(key in columns for key in required)


def _spec_column(
    columns: Mapping[str, np.ndarray],
    spec: EEPSpec,
    key: str,
) -> np.ndarray | None:
    """Return a column using aliases declared by an EEP specification."""
    for alias in spec.columns.get(key, ()):
        if alias in columns:
            return np.asarray(columns[alias], dtype=float)
    if key in columns:
        return np.asarray(columns[key], dtype=float)
    return None


def _extract_direct_hb_template(
    columns: Mapping[str, np.ndarray],
    spec: EEPSpec,
) -> tuple[float, dict[str, np.ndarray]] | None:
    """Extract an HB-local template from a non-rotating direct TAB track."""
    if spec.hb_local_anchors is None:
        return None
    if not _has_standard_columns(columns, spec):
        return None
    events = detect_primary_events(columns, spec=spec)
    zacheb = events["ZACHeB"]
    tacheb = events["TACHeB"]
    tpagb = events["TPAGB"]
    if zacheb < 0 or tacheb < 0 or tpagb < 0:
        return None
    if not (zacheb <= tacheb <= tpagb):
        return None
    mass_key = "MASS" if "MASS" in columns else "star_mass"
    mass = float(np.asarray(columns[mass_key], dtype=float)[zacheb])
    if not math.isfinite(mass) or mass <= 0.0:
        return None
    try:
        resampled = resample_to_eep(
            columns,
            {"ZACHeB": zacheb, "TACHeB": tacheb, "TPAGB": tpagb},
            anchor_index=spec.hb_local_anchors,
            metric=spec.metric,
            spec=spec,
        )
    except ValueError:
        return None
    return mass, resampled


def _build_direct_hb_templates(
    tabs: Mapping[str, Mapping[str, np.ndarray]],
    spec: EEPSpec,
) -> dict[float, dict[str, np.ndarray]]:
    """Build extra high-mass HB templates from non-rotating TAB tracks."""
    if spec.version != "2.0" or spec.hb_local_anchors is None:
        return {}
    templates: dict[float, dict[str, np.ndarray]] = {}
    for columns in tabs.values():
        extracted = _extract_direct_hb_template(columns, spec)
        if extracted is None:
            continue
        mass, resampled = extracted
        if mass not in templates:
            templates[mass] = resampled
    return templates


def _eep_resample_tab_until(
    columns: Mapping[str, np.ndarray],
    events: Mapping[str, int],
    stop_event: str,
    metric: EEPMetricConfig,
    spec: EEPSpec,
) -> dict[str, np.ndarray]:
    """Resample a TAB track up to one primary event."""
    stop_index = STRICT_ORDER.index(stop_event)
    allowed = set(STRICT_ORDER[: stop_index + 1])
    subset = {name: idx for name, idx in events.items() if name in allowed}
    return resample_to_eep(
        columns,
        subset,
        anchor_index=spec.anchors,
        metric=metric,
        spec=spec,
    )


def _with_log_g(
    columns: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Return PARSEC columns with ``LOG_G`` derived from mass and radius.

    Native PARSEC tracks (v1.2s/v2.0) do not print surface gravity; the
    canonical berliner product derives it as
    ``log10(G * M / R^2)`` using ``RSTAR`` or ``10**LOG_R``.  Rosenfield et al.
    (2016) MATCH files already store ``LOG_G`` and are left unchanged.
    """
    result = {
        key: np.asarray(value, dtype=float) for key, value in columns.items()
    }
    if "LOG_G" in result:
        return result
    if "MASS" not in result:
        return result
    radius = None
    if "RSTAR" in result:
        radius = result["RSTAR"]
    elif "LOG_R" in result:
        radius = np.power(10.0, result["LOG_R"])
    if radius is None:
        return result
    result["LOG_G"] = np.log10(
        G_CM3_G_S2_MSUN * result["MASS"] / (radius * radius)
    )
    return result


def _log_g_mismatch(columns: Mapping[str, np.ndarray]) -> float | None:
    """Return the maximum discrepancy between ``LOG_G`` and M/R if derivable."""
    if "LOG_G" not in columns or "MASS" not in columns:
        return None
    radius = None
    if "RSTAR" in columns:
        radius = np.asarray(columns["RSTAR"], dtype=float)
    elif "LOG_R" in columns:
        radius = np.power(10.0, np.asarray(columns["LOG_R"], dtype=float))
    if radius is None:
        return None
    mass = np.asarray(columns["MASS"], dtype=float)
    expected = np.log10(G_CM3_G_S2_MSUN * mass / (radius * radius))
    delta = np.abs(np.asarray(columns["LOG_G"], dtype=float) - expected)
    finite = delta[np.isfinite(delta)]
    if finite.size == 0:
        return None
    return float(np.max(finite))


def _validate_repaired_columns(
    columns: Mapping[str, np.ndarray],
    *,
    rotation: float | None = None,
    initial_mass: float | None = None,
) -> list[RepairIssue]:
    """Check structural integrity of a repaired PARSEC track."""
    issues: list[RepairIssue] = []
    mismatch = _log_g_mismatch(columns)
    if mismatch is not None and mismatch > 1.0e-3:
        issues.append(
            RepairIssue(
                "warning",
                "LOG_G_MISMATCH",
                "LOG_G does not match G*M/R^2 from MASS and radius",
                {
                    "rotation": rotation,
                    "initial_mass": initial_mass,
                    "max_abs_delta": mismatch,
                },
            )
        )
    eep = np.asarray(columns["eep"], dtype=float)
    if eep.ndim != 1 or eep.size < 2:
        issues.append(
            RepairIssue(
                "error",
                "INVALID_EEP",
                "repaired track has invalid EEP array",
                {"rotation": rotation, "initial_mass": initial_mass},
            )
        )
        return issues
    if np.any(np.diff(eep) <= 0.0):
        issues.append(
            RepairIssue(
                "error",
                "EEP_NOT_INCREASING",
                "repaired EEP coordinates are not strictly increasing",
                {"rotation": rotation, "initial_mass": initial_mass},
            )
        )
    for key, values in columns.items():
        arr = np.asarray(values, dtype=float)
        if np.all(np.isfinite(arr)):
            continue
        severity: Literal["warning", "error"] = (
            "error" if key in _CORE_REPAIR_COLUMNS else "warning"
        )
        issues.append(
            RepairIssue(
                severity,
                (
                    "NONFINITE_CORE_COLUMNS"
                    if severity == "error"
                    else "NONFINITE_AUX_COLUMNS"
                ),
                f"repaired track column {key!r} contains non-finite values",
                {"rotation": rotation, "initial_mass": initial_mass},
            )
        )
    for key, direction, code in (
        ("AGE", "increasing", "AGE_NONMONOTONIC"),
        ("MASS", "decreasing", "MASS_NONMONOTONIC"),
    ):
        if key not in columns:
            continue
        arr = np.asarray(columns[key], dtype=float)
        if arr.size < 2:
            continue
        steps = np.diff(arr)
        if direction == "increasing":
            bad = any(
                step < -1.0e-6 * max(abs(value), 1.0)
                for step, value in zip(steps, arr[1:])
            )
        else:
            bad = any(step > 1.0e-4 for step in steps)
        if bad:
            issues.append(
                RepairIssue(
                    "warning",
                    code,
                    f"repaired track column {key!r} is not monotonic {direction}",
                    {"rotation": rotation, "initial_mass": initial_mass},
                )
            )
    return issues


def repair_parsec_track(
    tab_cols: Mapping[str, np.ndarray],
    hb_grid: ParsecHBGrid | None,
    *,
    spec: EEPSpec,
    metric: EEPMetricConfig | None = None,
    initial_mass: float | None = None,
    rotation: float | None = None,
) -> ParsecTrackRepair:
    """Repair and EEP-resample one PARSEC TAB track.

    Parameters
    ----------
    tab_cols : Mapping[str, np.ndarray]
        Native PARSEC TAB columns.
    hb_grid : ParsecHBGrid | None
        Shared non-rotating HB grid used for low-mass tracks.
    spec : EEPSpec
        Versioned PARSEC EEP specification.
    metric : EEPMetricConfig | None, optional
        EEP metric; defaults to ``spec.metric``.
    initial_mass : float | None, optional
        Initial mass for report context.
    rotation : float | None, optional
        Rotation for report context.

    Returns
    -------
    ParsecTrackRepair
        Repaired columns, route and issues.

    Raises
    ------
    ParsecRepairError
        If primary events cannot be detected or required HB data are missing.
    """
    metric = metric or spec.metric
    events = detect_primary_events(tab_cols, spec=spec)
    if events["ZAMS"] < 0 or events["TAMS"] < 0 or events["RGBTip"] < 0:
        raise ParsecRepairError(
            "failed to detect ZAMS/TAMS/RGBTip on PARSEC track"
        )

    issues: list[RepairIssue] = []
    n_rows = len(next(iter(tab_cols.values())))
    rgb_idx = events["RGBTip"]
    center_he4 = _spec_column(tab_cols, spec, "center_he4")
    post_rgb_he_depleted = False
    if center_he4 is not None and rgb_idx + 1 < center_he4.size:
        post_rgb_he_depleted = bool(
            np.nanmin(center_he4[rgb_idx:])
            < float(center_he4[rgb_idx]) - 0.05
        )
    has_he_burning = events["TACHeB"] >= 0 or post_rgb_he_depleted
    direct_truncated = events["TACHeB"] < 0 and post_rgb_he_depleted
    m_trgb: float | None = None
    hb_interp_mass: float | None = None
    hb_age_offset: float | None = None

    if not has_he_burning:
        if hb_grid is None:
            raise ParsecRepairError("low-mass PARSEC track requires an HB grid")
        tab_eep = _eep_resample_tab_until(
            tab_cols,
            events,
            "RGBTip",
            metric,
            spec,
        )
        rgb_idx = events["RGBTip"]
        mass_key = "MASS" if "MASS" in tab_cols else "star_mass"
        m_trgb = float(np.asarray(tab_cols[mass_key], dtype=float)[rgb_idx])
        hb_report = RepairReport(operation="parsec_hb_interpolation")
        hb_interp_mass = hb_grid.clamp_mass(
            m_trgb,
            report=hb_report,
            rotation=rotation,
            initial_mass=initial_mass,
        )
        hb_cols = hb_grid.interpolate_at_mass(hb_interp_mass)
        issues.extend(hb_report.issues)

        tab_age_end = float(np.asarray(tab_eep["AGE"], dtype=float)[-1])
        hb_age = np.asarray(hb_cols["AGE"], dtype=float)
        if hb_age.size == 0:
            raise ParsecRepairError("interpolated HB track has no rows")
        hb_age_offset = tab_age_end - float(hb_age[0])
        hb_cols = dict(hb_cols)
        hb_cols["AGE"] = hb_age + hb_age_offset

        eep_rgbtip = int(spec.anchors["RGBTip"])
        eep_zacheb = int(spec.anchors["ZACHeB"])
        if eep_zacheb <= eep_rgbtip + 1:
            raise ParsecRepairError(
                "PARSEC EEP spec has invalid RGBTip/ZACHeB anchors"
            )
        bridge_eep = np.arange(
            eep_rgbtip + 1,
            eep_zacheb,
            dtype=float,
        )
        result: dict[str, np.ndarray] = {}
        for key, tab_values in tab_eep.items():
            if key == "eep":
                continue
            if key not in hb_cols:
                raise ParsecRepairError(
                    f"interpolated HB track is missing column {key!r}"
                )
            tab_array = np.asarray(tab_values, dtype=float)
            hb_array = np.asarray(hb_cols[key], dtype=float)
            bridge = np.interp(
                bridge_eep,
                [eep_rgbtip, eep_zacheb],
                [tab_array[-1], hb_array[0]],
            )
            result[key] = np.concatenate((tab_array, bridge, hb_array))

        offset = (
            spec.hb_global_offset
            if spec.hb_global_offset is not None
            else HB_GLOBAL_EEP_OFFSET
        )
        hb_eep = np.asarray(hb_grid.eep_local, dtype=float) + offset
        result["eep"] = np.concatenate(
            (
                np.asarray(tab_eep["eep"], dtype=float),
                bridge_eep,
                hb_eep,
            )
        )
        route: Literal["direct", "stitched_hb", "direct_truncated"] = (
            "stitched_hb"
        )
    else:
        direct_events = dict(events)
        if direct_truncated:
            if direct_events["ZACHeB"] < 0:
                direct_events["ZACHeB"] = rgb_idx
            direct_events["TACHeB"] = n_rows - 1
            route = "direct_truncated"
            issues.append(
                RepairIssue(
                    "warning",
                    "TRACK_TRUNCATED_BEFORE_TPAGB",
                    "core helium-burning track ends before TPAGB; "
                    "resampled through the last available row",
                    {
                        "rotation": rotation,
                        "initial_mass": initial_mass,
                        "n_rows": n_rows,
                    },
                )
            )
        else:
            if direct_events["TPAGB"] < 0:
                direct_events["TPAGB"] = n_rows - 1
            route = "direct"
        result = resample_to_eep(
            tab_cols,
            direct_events,
            anchor_index=spec.anchors,
            metric=metric,
            spec=spec,
        )

    result = _with_log_g(result)
    issues.extend(
        _validate_repaired_columns(
            result,
            rotation=rotation,
            initial_mass=initial_mass,
        )
    )
    return ParsecTrackRepair(
        columns=result,
        route=route,
        issues=tuple(issues),
        m_trgb=m_trgb,
        hb_interp_mass=hb_interp_mass,
        hb_age_offset=hb_age_offset,
    )


def write_eep_tracks_fits(
    path: str | Path,
    tracks: Sequence[tuple[float, Mapping[str, np.ndarray]]],
    metadata: Mapping[str, object],
) -> Path:
    """Write flattened repaired EEP tracks to a FITS binary table.

    Parameters
    ----------
    path : str | Path
        Output FITS path.
    tracks : Sequence[tuple[float, Mapping[str, np.ndarray]]]
        ``(initial_mass, columns)`` pairs sharing one EEP length.
    metadata : Mapping[str, object]
        FITS header metadata.

    Returns
    -------
    Path
        Written FITS path.

    Raises
    ------
    ValueError
        If tracks are empty or have inconsistent EEP lengths.
    """
    from astropy.io import fits

    if not tracks:
        raise ValueError("no tracks to write")
    ordered = sorted(tracks, key=lambda item: item[0])
    lengths = [len(track["eep"]) for _, track in ordered]
    n_eep = max(lengths)
    if any(length != n_eep for length in lengths):
        # PARSEC grids can have tracks that stop before TPAGB; FITS rows are
        # still grouped by INITIAL_MASS, so ragged EEP lengths are allowed.
        pass
    n_mass = len(ordered)
    initial_mass = np.concatenate(
        [
            np.full(length, float(mass), dtype=float)
            for (mass, _), length in zip(ordered, lengths)
        ]
    )
    eep = np.concatenate(
        [np.asarray(track["eep"], dtype=np.int32) for _, track in ordered]
    )
    keys = [key for key in ordered[0][1] if key != "eep"]
    columns = [
        fits.Column(name="INITIAL_MASS", format="D", array=initial_mass),
        fits.Column(name="EEP", format="J", array=eep),
    ]
    for key in keys:
        values = np.concatenate(
            [
                np.asarray(track[key], dtype=float).reshape(-1)
                for _, track in ordered
            ]
        )
        columns.append(fits.Column(name=key, format="D", array=values))
    hdu = fits.BinTableHDU.from_columns(columns, name="EEP_TRACKS")
    hdu.header["N_MASS"] = int(n_mass)
    hdu.header["N_EEP"] = int(n_eep)
    for key, value in metadata.items():
        hdu.header[str(key)] = value
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(output, overwrite=True)
    return output


def write_raw_tracks_fits(
    path: str | Path,
    tracks: Sequence[tuple[float, Mapping[str, np.ndarray]]],
    metadata: Mapping[str, object],
) -> Path | None:
    """Write raw PARSEC tracks (for example VLMS) to a FITS table.

    Parameters
    ----------
    path : str | Path
        Output FITS path.
    tracks : Sequence[tuple[float, Mapping[str, np.ndarray]]]
        ``(initial_mass, columns)`` pairs with potentially different lengths.
    metadata : Mapping[str, object]
        FITS header metadata.

    Returns
    -------
    Path | None
        Written path, or ``None`` when there are no raw tracks.
    """
    from astropy.io import fits

    if not tracks:
        return None
    ordered = sorted(tracks, key=lambda item: item[0])
    keys = list(ordered[0][1].keys())
    lengths = [len(track[keys[0]]) for _, track in ordered]
    initial_mass = np.concatenate(
        [
            np.full(length, float(mass), dtype=float)
            for (mass, _), length in zip(ordered, lengths)
        ]
    )
    columns = [
        fits.Column(name="INITIAL_MASS", format="D", array=initial_mass)
    ]
    for key in keys:
        values = np.concatenate(
            [
                np.asarray(track[key], dtype=float).reshape(-1)
                for _, track in ordered
            ]
        )
        columns.append(fits.Column(name=key, format="D", array=values))
    hdu = fits.BinTableHDU.from_columns(columns, name="RAW_TRACKS")
    hdu.header["N_MASS"] = int(len(ordered))
    for key, value in metadata.items():
        hdu.header[str(key)] = value
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(output, overwrite=True)
    return output


def _metric_label(metric: EEPMetricConfig) -> str:
    """Return a compact header label for an EEP metric configuration."""
    return (
        f"Teff{metric.teff_scale:g}_logL{metric.logl_scale:g}_"
        f"age{metric.age_scale:g}_Tc{metric.tc_scale:g}_"
        f"Rhoc{metric.rhoc_scale:g}"
    )


def parse_parsec_cmd_isochrone(
    path: str | Path,
    *,
    log_age: float,
) -> dict[str, np.ndarray]:
    """Parse one age block from an official PARSEC CMD isochrone file.

    Parameters
    ----------
    path : str | Path
        Official PARSEC CMD text output.
    log_age : float
        Target ``log10(age / yr)`` block.

    Returns
    -------
    dict[str, np.ndarray]
        Columns ``initial_mass``, ``log_teff``, ``log_l``, ``log_g``,
        ``log_age`` and, when present in the CMD output, ``label``.

    Raises
    ------
    ValueError
        If no isochrone block is found.
    """
    lines = Path(path).read_text().splitlines()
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
            name: array[:, index]
            for index, name in enumerate(column_names)
        }
        block_age = float(np.median(columns["logAge"]))
        difference = abs(block_age - log_age)
        if best is None or difference < best[0]:
            selected = {
                "initial_mass": columns["Mini"],
                "log_teff": columns["logTe"],
                "log_l": columns["logL"],
                "log_g": columns["logg"],
                "log_age": columns["logAge"],
            }
            if "label" in columns:
                selected["label"] = columns["label"]
            best = (difference, selected)
    if best is None:
        raise ValueError(f"PARSEC isochrone text has no block: {path}")
    return best[1]


def compare_parsec_isochrone(
    synthesized: Mapping[str, np.ndarray],
    published: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Compare synthesized and published isochrones on the common mass range.

    Parameters
    ----------
    synthesized : Mapping[str, np.ndarray]
        Synthesized isochrone columns.
    published : Mapping[str, np.ndarray]
        Published isochrone columns.

    Returns
    -------
    dict[str, object]
        Point count, common mass range and residual metrics.

    Raises
    ------
    ValueError
        If the two isochrones do not overlap.
    """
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


def _find_official_isochrone(
    directory: Path,
    *,
    rotation: float,
    metallicity: float,
) -> Path | None:
    """Find an official PARSEC CMD isochrone matching rotation and Z."""
    candidates: list[Path] = []
    for path in sorted(directory.glob("*.dat")):
        match = _OFFICIAL_ISO_RE.match(path.name)
        if match is None:
            continue
        file_rotation = (
            float(match.group("rot")) if match.group("rot") is not None else 0.0
        )
        if not math.isclose(file_rotation, float(rotation), abs_tol=1.0e-6):
            continue
        if not math.isclose(
            float(match.group("z")),
            float(metallicity),
            abs_tol=1.0e-8,
        ):
            continue
        candidates.append(path)
    if not candidates:
        return None
    return candidates[0]


def _tracks_for_synthesis(
    rotation_result: ParsecRotationRepairResult,
    *,
    spec: EEPSpec,
    metallicity: float,
    helium: float,
) -> tuple[Track, ...]:
    """Build canonical in-memory tracks for validation only."""
    from berliner.isochrones import Track

    tracks: list[Track] = []
    for mass, columns in rotation_result.tracks:
        mass_col = np.asarray(columns["MASS"], dtype=float)
        canonical = {
            "eep": np.asarray(columns["eep"], dtype=float),
            "age": np.asarray(columns["AGE"], dtype=float),
            "mass": mass_col,
            "log_l": np.asarray(columns["LOG_L"], dtype=float),
            "log_teff": np.asarray(columns["LOG_TE"], dtype=float),
        }
        if "LOG_G" in columns:
            canonical["log_g"] = np.asarray(columns["LOG_G"], dtype=float)
        else:
            if "RSTAR" in columns:
                radius_cm = np.asarray(columns["RSTAR"], dtype=float)
            elif "LOG_R" in columns:
                radius_cm = np.power(
                    10.0,
                    np.asarray(columns["LOG_R"], dtype=float),
                )
            else:
                raise ValueError(
                    f"track {mass:g} has no RSTAR/LOG_R column for log_g"
                )
            canonical["log_g"] = np.log10(
                G_CM3_G_S2_MSUN * mass_col / (radius_cm * radius_cm)
            )
        tracks.append(
            Track(
                initial_mass=float(mass),
                columns=canonical,
                meta={
                    "model": f"PARSECv{spec.version}",
                    "version": spec.version,
                    "z": metallicity,
                    "y": helium,
                    "rotation": rotation_result.rotation,
                    "EEDEF": spec.name,
                    "source": "berliner.repair.parsec",
                },
            )
        )
    return tuple(tracks)


def _validate_repair_result(
    rotation_results: Sequence[ParsecRotationRepairResult],
    *,
    official_iso_dir: Path,
    metallicity: float,
    helium: float,
    spec: EEPSpec,
    log_age: float,
    interpolation: Literal["linear", "pchip"],
    report: RepairReport,
) -> dict[str, Any]:
    """Compare repaired rotations with official PARSEC isochrones."""
    from berliner.isochrones import synthesize_isochrone

    validation: dict[str, Any] = {}
    for rotation_result in rotation_results:
        official = _find_official_isochrone(
            official_iso_dir,
            rotation=rotation_result.rotation,
            metallicity=metallicity,
        )
        if official is None:
            severity: Literal["info", "warning"] = (
                "warning"
                if math.isclose(
                    rotation_result.rotation,
                    0.0,
                    abs_tol=1.0e-6,
                )
                else "info"
            )
            report.add_issue(
                severity,
                "OFFICIAL_ISOCHRONE_UNAVAILABLE",
                f"no official PARSEC isochrone for rotation "
                f"{rotation_result.rotation:.2f}",
                rotation=rotation_result.rotation,
                metallicity=metallicity,
            )
            continue
        tracks = _tracks_for_synthesis(
            rotation_result,
            spec=spec,
            metallicity=metallicity,
            helium=helium,
        )
        synthesized = synthesize_isochrone(
            tracks,
            log_age=log_age,
            columns=["eep", "log_l", "log_teff", "log_g", "age"],
            interpolation=interpolation,
            eep_range=(1.0, float(spec.anchors["TPAGB"])),
        )
        published = parse_parsec_cmd_isochrone(official, log_age=log_age)
        comparison = compare_parsec_isochrone(synthesized, published)
        validation[f"{rotation_result.rotation:.2f}"] = {
            "official_isochrone": str(official),
            "log_age": float(log_age),
            "interpolation": interpolation,
            **comparison,
        }
    return validation


def repair_parsec_grid(
    source: str | Path,
    *,
    out_dir: str | Path | None = None,
    spec: EEPSpec | None = None,
    metric: EEPMetricConfig | None = None,
    rotations: Sequence[float] | None = None,
    write: bool = True,
    official_iso_dir: str | Path | None = None,
    log_age: float = 9.0,
    interpolation: Literal["linear", "pchip"] = "linear",
) -> ParsecRepairResult:
    """Repair a PARSEC metallicity grid and optionally validate it.

    Parameters
    ----------
    source : str | Path
        PARSEC track source (single rotation, extracted grid, or nested zip).
    out_dir : str | Path | None, optional
        Output directory for repaired FITS files and ``repair_report.json``.
    spec : EEPSpec | None, optional
        EEP specification; inferred from the source when omitted.
    metric : EEPMetricConfig | None, optional
        Optional metric override.
    rotations : Sequence[float] | None, optional
        Subset of rotations to repair; all rotations by default.
    write : bool, optional
        Whether to write repaired FITS products when ``out_dir`` is given.
    official_iso_dir : str | Path | None, optional
        Directory of official PARSEC CMD isochrones for acceptance tests.
    log_age : float, optional
        Isochrone age for official validation.
    interpolation : {"linear", "pchip"}, optional
        Isochrone contour interpolation default.

    Returns
    -------
    ParsecRepairResult
        Coverage, repaired rotations, report and optional validation metrics.

    Raises
    ------
    ValueError
        If the source cannot be inspected or no rotations are repaired.
    """
    source_path = Path(source)
    coverage = inspect_parsec_grid(source_path)
    if spec is None:
        if coverage.format_version is None:
            raise ValueError("cannot infer PARSEC format version")
        spec = parsec_spec_from_version(coverage.format_version)
    if spec.family != "parsec":
        raise ValueError(f"EEP spec {spec.name!r} is not a PARSEC spec")
    if metric is not None:
        spec = replace(spec, metric=metric)
    selected = (
        None
        if rotations is None
        else tuple(float(value) for value in rotations)
    )
    is_multi = len(coverage.rotations) > 1
    if is_multi and selected is not None and not any(
        math.isclose(value, 0.0, abs_tol=1.0e-6) for value in selected
    ):
        raise ValueError(
            "rotations of a multi-rotation PARSEC grid must include 0.00 "
            "(non-rotating HB source)"
        )
    report = RepairReport(
        operation="repair_parsec_grid",
        model="PARSEC",
        version=spec.version,
        source=source_path,
        metadata={
            "eep_spec": spec.name,
            "eep_status": "canonical",
            "eep_origin": "berliner_derived",
            "metric": _metric_label(spec.metric),
            "coverage": coverage.to_dict(),
            "rotations": {},
            "official_isochrone_dir": (
                str(Path(official_iso_dir)) if official_iso_dir else None
            ),
        },
    )
    if coverage.metallicity is None or coverage.helium is None:
        raise ValueError("PARSEC grid has no unique Z/Y metadata")

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None and write:
        out_path.mkdir(parents=True, exist_ok=True)

    shared_hb_grid: ParsecHBGrid | None = None
    rotation_results: list[ParsecRotationRepairResult] = []

    for rotation, tabs, hbs in iter_parsec_rotation_grids(
        source_path,
        rotations=selected,
    ):
        own_hb = None
        if hbs:
            extra_hb = _build_direct_hb_templates(tabs, spec)
            own_hb = ParsecHBGrid(
                hbs,
                spec=spec,
                extra_templates=extra_hb,
            )
        if is_multi and math.isclose(rotation, 0.0, abs_tol=1.0e-6):
            shared_hb_grid = own_hb
        hb_grid = (
            shared_hb_grid
            if is_multi and shared_hb_grid is not None
            else own_hb
        )
        if not tabs:
            report.add_issue(
                "error",
                "NO_TAB_TRACKS",
                f"rotation {rotation:.2f} has no TAB tracks",
                rotation=rotation,
            )
            continue

        eep_tracks: list[tuple[float, dict[str, np.ndarray]]] = []
        raw_tracks: list[tuple[float, dict[str, np.ndarray]]] = []
        track_details: list[dict[str, Any]] = []
        for name, columns in sorted(
            tabs.items(),
            key=lambda item: parse_parsec_filename(item[0]).initial_mass,
        ):
            info = parse_parsec_filename(name)
            if info is None:
                continue
            if not _has_standard_columns(columns, spec):
                raw_tracks.append((info.initial_mass, dict(columns)))
                continue
            try:
                repaired = repair_parsec_track(
                    columns,
                    hb_grid,
                    spec=spec,
                    metric=spec.metric,
                    initial_mass=info.initial_mass,
                    rotation=rotation,
                )
            except ParsecRepairError as exc:
                if "failed to detect" in str(exc):
                    raw_tracks.append((info.initial_mass, dict(columns)))
                    continue
                raise
            eep_tracks.append((info.initial_mass, repaired.columns))
            report.extend_issues(repaired.issues)
            track_details.append(
                {
                    "initial_mass": info.initial_mass,
                    **repaired.details(),
                }
            )

        if not eep_tracks:
            report.add_issue(
                "error",
                "NO_REPAIRED_TRACKS",
                f"rotation {rotation:.2f} has no repairable tracks",
                rotation=rotation,
            )
            continue

        fits_path: Path | None = None
        vlms_fits_path: Path | None = None
        if out_path is not None and write:
            stem = (
                f"VAR_ROT{rotation:.2f}_SH_Z{coverage.metallicity:g}_"
                f"Y{coverage.helium:g}"
            )
            metadata = {
                "MODEL": f"PARSECv{spec.version}",
                "Z": float(coverage.metallicity),
                "Y": float(coverage.helium),
                "ROT": float(rotation),
                "EEDEF": spec.name,
                "EEMETRIC": _metric_label(spec.metric),
                "HBSRC": "ROT0.00" if is_multi else "LOCAL",
                "NTRACKS": len(eep_tracks),
                "MASSMIN": eep_tracks[0][0],
                "MASSMAX": eep_tracks[-1][0],
            }
            fits_path = write_eep_tracks_fits(
                out_path / f"{stem}.fits",
                eep_tracks,
                metadata,
            )
            if raw_tracks:
                vlms_stem = (
                    f"VLMS_ROT{rotation:.2f}_SH_Z{coverage.metallicity:g}_"
                    f"Y{coverage.helium:g}"
                )
                vlms_fits_path = write_raw_tracks_fits(
                    out_path / f"{vlms_stem}.fits",
                    raw_tracks,
                    {
                        "MODEL": f"PARSECv{spec.version}",
                        "Z": float(coverage.metallicity),
                        "Y": float(coverage.helium),
                        "ROT": float(rotation),
                        "NOTE": "PARSEC tracks without standard EEP columns",
                    },
                )

        route_counts: dict[str, int] = {}
        for item in track_details:
            route_name = str(item["route"])
            route_counts[route_name] = route_counts.get(route_name, 0) + 1
        eep_min = min(float(cols["eep"][0]) for _, cols in eep_tracks)
        eep_max = max(float(cols["eep"][-1]) for _, cols in eep_tracks)
        details = {
            "rotation": rotation,
            "n_eep_tracks": len(eep_tracks),
            "n_vlms_tracks": len(raw_tracks),
            "eep_initial_mass_range": [
                float(eep_tracks[0][0]),
                float(eep_tracks[-1][0]),
            ],
            "vlms_initial_mass_range": (
                [float(raw_tracks[0][0]), float(raw_tracks[-1][0])]
                if raw_tracks
                else None
            ),
            "route_counts": route_counts,
            "eep_min": eep_min,
            "eep_max": eep_max,
            "fits": str(fits_path) if fits_path is not None else None,
            "vlms_fits": (
                str(vlms_fits_path) if vlms_fits_path is not None else None
            ),
            "tracks": track_details,
        }
        rotation_results.append(
            ParsecRotationRepairResult(
                rotation=float(rotation),
                tracks=tuple(eep_tracks),
                vlms_tracks=tuple(raw_tracks),
                details=details,
                fits_path=fits_path,
                vlms_fits_path=vlms_fits_path,
            )
        )
        report.metadata["rotations"][f"{rotation:.2f}"] = {
            key: value
            for key, value in details.items()
            if key != "tracks"
        }

    if not rotation_results:
        raise ValueError(f"no PARSEC rotations repaired from {source}")

    validation: dict[str, Any] | None = None
    if official_iso_dir is not None:
        validation = _validate_repair_result(
            rotation_results,
            official_iso_dir=Path(official_iso_dir),
            metallicity=float(coverage.metallicity),
            helium=float(coverage.helium),
            spec=spec,
            log_age=log_age,
            interpolation=interpolation,
            report=report,
        )
        report.metadata["validation"] = validation

    if out_path is not None and write:
        report.write_json(out_path / "repair_report.json")
    return ParsecRepairResult(
        coverage=coverage,
        rotations=tuple(rotation_results),
        report=report,
        validation=validation,
    )


def _v12s_hb_tpagb_log_ages(source: str | Path) -> dict[float, float]:
    """Return PARSEC v1.2s HB TPAGB onset log-ages keyed by ZAHB mass.

    Parameters
    ----------
    source : str | Path
        PARSEC v1.2s track archive or directory containing HB tracks.

    Returns
    -------
    dict[float, float]
        ``log10(age / yr)`` at the detected TPAGB anchor for each ZAHB mass.

    Raises
    ------
    ParsecRepairError
        If no HB tracks or no TPAGB anchors can be found.
    """
    hb_tracks = load_parsec_hb_tracks(source)
    if not hb_tracks:
        raise ParsecRepairError(
            f"no PARSEC v1.2s HB tracks found in {source}"
        )
    ages: dict[float, float] = {}
    for name, columns in sorted(hb_tracks.items()):
        info = parse_parsec_filename(name)
        if info is None or not info.is_hb:
            continue
        events = detect_hb_events(columns, spec=PARSEC_V12S_SPEC)
        index = events["TPAGB"]
        if index < 0:
            index = len(columns["AGE"]) - 1
        age = float(np.asarray(columns["AGE"], dtype=float)[index])
        if not math.isfinite(age) or age <= 0.0:
            continue
        ages[info.initial_mass] = math.log10(age)
    if not ages:
        raise ParsecRepairError(
            f"PARSEC v1.2s HB tracks have no TPAGB events: {source}"
        )
    return ages


def _build_r16_hb_grid(
    hb_tracks: Mapping[str, Mapping[str, np.ndarray]],
    tpagb_log_ages: Mapping[float, float],
    *,
    spec: EEPSpec,
) -> ParsecHBGrid:
    """Resample Rosenfield2016 HB tracks and build a shared ZAHB grid."""
    if spec.hb_local_anchors is None:
        raise ParsecRepairError(f"EEP spec {spec.name!r} has no HB anchors")
    resampled: dict[float, dict[str, np.ndarray]] = {}
    for name, raw in sorted(hb_tracks.items()):
        info = parse_parsec_filename(name)
        if info is None or not info.is_hb:
            continue
        columns = convert_rosenfield2016_columns(raw)
        n_rows = len(columns["AGE"])
        if n_rows != _R16_HB_ROWS:
            raise ParsecRepairError(
                f"R16 HB track {name!r} has {n_rows} rows; "
                f"expected {_R16_HB_ROWS}"
            )
        target_log_age = tpagb_log_ages.get(info.initial_mass)
        if target_log_age is None:
            raise ParsecRepairError(
                "missing PARSEC v1.2s HB TPAGB age for R16 HB track "
                f"M={info.initial_mass:g}"
            )
        log_age = np.log10(np.clip(columns["AGE"], 1.0, None))
        row = float(np.interp(target_log_age, log_age, np.arange(n_rows)))
        tpagb_row = int(
            np.clip(
                round(row),
                _R16_HB_END_CHEB_ROW + 1,
                n_rows - 1,
            )
        )
        events = {
            "ZACHeB": 0,
            "TACHeB": _R16_HB_END_CHEB_ROW,
            "TPAGB": tpagb_row,
        }
        resampled[info.initial_mass] = resample_to_eep(
            columns,
            events,
            anchor_index=spec.hb_local_anchors,
            metric=spec.metric,
            spec=spec,
        )
    if len(resampled) < 2:
        raise ParsecRepairError("need at least two R16 HB tracks")
    return ParsecHBGrid.from_resampled(resampled, spec=spec)


def _r16_zams_row(columns: Mapping[str, np.ndarray]) -> int:
    """Return the ZAMS row from the maximum surface gravity in the MS block."""
    log_g = np.asarray(columns["LOG_G"], dtype=float)
    window = log_g[: min(_R16_ZAMS_SEARCH_ROWS, log_g.size)]
    return int(np.argmax(window))


def _r16_stitch_low_mass(
    columns: Mapping[str, np.ndarray],
    hb_grid: ParsecHBGrid | None,
    *,
    spec: EEPSpec,
    initial_mass: float,
    rotation: float,
) -> ParsecTrackRepair:
    """Stitch a low-mass R16 TAB track with the shared ZAHB HB grid."""
    if hb_grid is None:
        raise ParsecRepairError("low-mass R16 track requires an HB grid")
    n_rows = len(columns["AGE"])
    events = {
        "PreMS": 0,
        "ZAMS": _r16_zams_row(columns),
        "IAMS": _R16_MS_TMIN_ROW,
        "TAMS": _R16_TAMS_ROW,
        "RGBTip": n_rows - 1,
    }
    tab_eep = _eep_resample_tab_until(
        columns, events, "RGBTip", spec.metric, spec
    )
    rgb_idx = events["RGBTip"]
    m_trgb = float(np.asarray(columns["MASS"], dtype=float)[rgb_idx])
    hb_report = RepairReport(operation="parsec_r16_hb_interpolation")
    hb_interp_mass = hb_grid.clamp_mass(
        m_trgb,
        report=hb_report,
        rotation=rotation,
        initial_mass=initial_mass,
    )
    hb_cols = hb_grid.interpolate_at_mass(hb_interp_mass)
    issues = list(hb_report.issues)

    tab_age_end = float(np.asarray(tab_eep["AGE"], dtype=float)[-1])
    hb_age = np.asarray(hb_cols["AGE"], dtype=float)
    if hb_age.size == 0:
        raise ParsecRepairError("interpolated R16 HB track has no rows")
    hb_age_offset = tab_age_end - float(hb_age[0])
    hb_cols = dict(hb_cols)
    hb_cols["AGE"] = hb_age + hb_age_offset

    eep_rgbtip = int(spec.anchors["RGBTip"])
    eep_zacheb = int(spec.anchors["ZACHeB"])
    bridge_eep = np.arange(eep_rgbtip + 1, eep_zacheb, dtype=float)
    result: dict[str, np.ndarray] = {}
    for key, tab_values in tab_eep.items():
        if key == "eep":
            continue
        if key not in hb_cols:
            raise ParsecRepairError(
                f"interpolated R16 HB track is missing column {key!r}"
            )
        tab_array = np.asarray(tab_values, dtype=float)
        hb_array = np.asarray(hb_cols[key], dtype=float)
        bridge = np.interp(
            bridge_eep,
            [eep_rgbtip, eep_zacheb],
            [tab_array[-1], hb_array[0]],
        )
        result[key] = np.concatenate((tab_array, bridge, hb_array))
    offset = (
        spec.hb_global_offset
        if spec.hb_global_offset is not None
        else HB_GLOBAL_EEP_OFFSET
    )
    result["eep"] = np.concatenate(
        (
            np.asarray(tab_eep["eep"], dtype=float),
            bridge_eep,
            np.asarray(hb_grid.eep_local, dtype=float) + offset,
        )
    )
    result = _with_log_g(result)
    issues.extend(
        _validate_repaired_columns(
            result,
            rotation=rotation,
            initial_mass=initial_mass,
        )
    )
    return ParsecTrackRepair(
        columns=result,
        route="stitched_hb",
        issues=tuple(issues),
        m_trgb=m_trgb,
        hb_interp_mass=hb_interp_mass,
        hb_age_offset=hb_age_offset,
    )


def _repair_r16_track(
    columns: Mapping[str, np.ndarray],
    hb_grid: ParsecHBGrid | None,
    *,
    spec: EEPSpec,
    initial_mass: float,
    rotation: float,
) -> ParsecTrackRepair:
    """Recalibrate one R16 track onto the versioned EEP anchors."""
    n_rows = len(columns["AGE"])
    if n_rows == _R16_LOW_MASS_ROWS:
        return _r16_stitch_low_mass(
            columns,
            hb_grid,
            spec=spec,
            initial_mass=initial_mass,
            rotation=rotation,
        )
    common_events = {
        "PreMS": 0,
        "ZAMS": _r16_zams_row(columns),
        "IAMS": _R16_MS_TMIN_ROW,
        "TAMS": _R16_TAMS_ROW,
        "RGBTip": _R16_RGBTIP_ROW,
        "ZACHeB": _R16_HE_BEG_ROW,
        "TACHeB": _R16_END_CHEB_ROW,
    }
    if n_rows == _R16_MASSIVE_ROWS:
        events = {**common_events, "TPAGB": n_rows - 1}
    elif n_rows == _R16_AGB_ROWS:
        events = {
            **common_events,
            "TPAGB": _R16_TPAGB_BEG_ROW,
            "PostAGB": n_rows - 1,
        }
    else:
        raise ParsecRepairError(
            f"unsupported R16 track length {n_rows} for "
            f"M={initial_mass:g}"
        )
    result = _with_log_g(
        resample_to_eep(
            columns,
            events,
            anchor_index=spec.anchors,
            metric=spec.metric,
            spec=spec,
        )
    )
    issues = _validate_repaired_columns(
        result,
        rotation=rotation,
        initial_mass=initial_mass,
    )
    return ParsecTrackRepair(
        columns=result,
        route="direct",
        issues=tuple(issues),
    )


def _isochrone_tip(columns: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Return the maximum-luminosity state of an isochrone."""
    log_l = np.asarray(columns["log_l"], dtype=float)
    index = int(np.nanargmax(log_l))
    tip = {"log_l": float(log_l[index])}
    for key in ("initial_mass", "log_teff", "log_g"):
        if key in columns:
            tip[key] = float(np.asarray(columns[key], dtype=float)[index])
    return tip


def _validate_r16_result(
    rotation_result: ParsecRotationRepairResult,
    *,
    official_iso_dir: Path,
    metallicity: float,
    helium: float,
    spec: EEPSpec,
    log_age: float,
    interpolation: Literal["linear", "pchip"],
    report: RepairReport,
) -> dict[str, Any]:
    """Compare R16 repaired tracks with a CMD COLIBRI PR16 isochrone."""
    from berliner.isochrones import synthesize_isochrone

    official = _find_official_isochrone(
        official_iso_dir,
        rotation=rotation_result.rotation,
        metallicity=metallicity,
    )
    if official is None:
        report.add_issue(
            "warning",
            "OFFICIAL_ISOCHRONE_UNAVAILABLE",
            f"no official PARSEC isochrone for rotation "
            f"{rotation_result.rotation:.2f}",
            rotation=rotation_result.rotation,
            metallicity=metallicity,
        )
        return {}
    tracks = _tracks_for_synthesis(
        rotation_result,
        spec=spec,
        metallicity=metallicity,
        helium=helium,
    )
    published = parse_parsec_cmd_isochrone(official, log_age=log_age)
    log_l_pub = np.asarray(published["log_l"], dtype=float)
    valid = np.isfinite(log_l_pub) & (log_l_pub > -5.0)
    labels = (
        np.asarray(published["label"], dtype=float)
        if "label" in published
        else None
    )
    if labels is not None:
        valid &= labels != 9.0
    published_valid = {
        key: np.asarray(values, dtype=float)[valid]
        for key, values in published.items()
    }
    valid_labels = labels[valid] if labels is not None else None
    eep_tpagb = float(spec.anchors["TPAGB"])
    eep_end = float(spec.anchors.get("PostAGB", eep_tpagb))

    synthesized = synthesize_isochrone(
        tracks,
        log_age=log_age,
        columns=["eep", "log_l", "log_teff", "log_g", "age"],
        interpolation=interpolation,
        eep_range=(1.0, eep_tpagb),
    )
    if valid_labels is not None:
        main_mask = valid_labels != 8.0
        published_main = {
            key: values[main_mask]
            for key, values in published_valid.items()
        }
    else:
        published_main = published_valid
    comparison = compare_parsec_isochrone(synthesized, published_main)
    entry: dict[str, Any] = {
        "official_isochrone": str(official),
        "log_age": float(log_age),
        "interpolation": interpolation,
        "eep_range": [1.0, eep_tpagb],
        **comparison,
    }
    if eep_end > eep_tpagb:
        synthesized_full = synthesize_isochrone(
            tracks,
            log_age=log_age,
            columns=["eep", "log_l", "log_teff", "log_g", "age"],
            interpolation=interpolation,
            eep_range=(1.0, eep_end),
        )
        try:
            full_comparison: dict[str, Any] | None = (
                compare_parsec_isochrone(
                    synthesized_full, published_valid
                )
            )
        except ValueError as exc:
            full_comparison = {"error": str(exc)}
        synth_tip = _isochrone_tip(synthesized_full)
        published_tip = _isochrone_tip(published_valid)
        tip_delta = {
            key: synth_tip[key] - published_tip[key]
            for key in synth_tip
            if key in published_tip
        }
        entry["tpagb"] = {
            "eep_range": [1.0, eep_end],
            "n_points": int(np.size(synthesized_full["initial_mass"])),
            "mass_range": [
                float(np.min(synthesized_full["initial_mass"])),
                float(np.max(synthesized_full["initial_mass"])),
            ],
            "published_tpagb_rows": (
                int(np.count_nonzero(valid_labels == 8.0))
                if valid_labels is not None
                else 0
            ),
            "full_comparison": full_comparison,
            "synthesized_tip": synth_tip,
            "published_tip": published_tip,
            "tip_delta": tip_delta,
        }
    return {f"{rotation_result.rotation:.2f}": entry}


def repair_parsec_rosenfield2016_grid(
    source: str | Path,
    *,
    v12s_source: str | Path,
    out_dir: str | Path | None = None,
    spec: EEPSpec | None = None,
    write: bool = True,
    official_iso_dir: str | Path | None = None,
    log_age: float = 9.0,
    interpolation: Literal["linear", "pchip"] = "linear",
) -> ParsecRepairResult:
    """Repair Rosenfield et al. (2016) PARSEC v1.2S + COLIBRI tracks.

    The released tracks are MATCH EEP tracks with six native columns already
    spliced from PARSEC v1.2S and COLIBRI PR16.  This routine converts them
    back to physical columns, maps the R16 EEP boundaries to the PARSEC
    primary anchors (TPAGB onset and PostAGB end of the COLIBRI segment;
    using PARSEC v1.2s HB TPAGB ages for the HB subset) and resamples them
    onto ``PARSEC_V12S_R16_SPEC``.

    Parameters
    ----------
    source : str | Path
        Rosenfield2016 per-metallicity ``Z<z>Y<y>.tar.gz`` archive.
    v12s_source : str | Path
        Matching PARSEC v1.2s track archive providing HB TPAGB ages.
    out_dir : str | Path | None, optional
        Output directory for repaired FITS files and ``repair_report.json``.
    spec : EEPSpec | None, optional
        EEP specification; defaults to ``PARSEC_V12S_R16_SPEC``.
    write : bool, optional
        Whether to write repaired FITS products when ``out_dir`` is given.
    official_iso_dir : str | Path | None, optional
        Directory of CMD v1.2s + COLIBRI PR16 isochrones for validation.
    log_age : float, optional
        Isochrone age for official validation.
    interpolation : {"linear", "pchip"}, optional
        Isochrone contour interpolation default.

    Returns
    -------
    ParsecRepairResult
        Coverage, repaired rotation, report and optional validation metrics.

    Raises
    ------
    ValueError
        If the source is not a Rosenfield2016 grid, metadata are inconsistent,
        or no tracks are repaired.
    ParsecRepairError
        If HB resampling or track recalibration fails.
    """
    source_path = Path(source)
    v12s_path = Path(v12s_source)
    coverage = inspect_parsec_grid(source_path)
    if coverage.format_version != PARSEC_R16_FORMAT_VERSION:
        raise ValueError(
            f"expected a {PARSEC_R16_FORMAT_VERSION} grid, found "
            f"{coverage.format_version!r}"
        )
    if spec is None:
        spec = PARSEC_V12S_R16_SPEC
    if spec.family != "parsec":
        raise ValueError(f"EEP spec {spec.name!r} is not a PARSEC spec")
    if coverage.metallicity is None or coverage.helium is None:
        raise ValueError("Rosenfield2016 grid has no unique Z/Y metadata")
    if coverage.rotation_values != (0.0,):
        raise ValueError("Rosenfield2016 grid must be non-rotating")
    v12s_coverage = inspect_parsec_grid(v12s_path)
    if (
        v12s_coverage.metallicity is None
        or v12s_coverage.helium is None
        or not math.isclose(
            v12s_coverage.metallicity,
            coverage.metallicity,
            abs_tol=1.0e-8,
        )
        or not math.isclose(
            v12s_coverage.helium,
            coverage.helium,
            abs_tol=1.0e-8,
        )
    ):
        raise ValueError(
            "PARSEC v1.2s reference Z/Y do not match the R16 grid: "
            f"Z={v12s_coverage.metallicity}, Y={v12s_coverage.helium}"
        )

    report = RepairReport(
        operation="repair_parsec_rosenfield2016_grid",
        model="PARSEC",
        version=spec.version,
        source=source_path,
        metadata={
            "eep_spec": spec.name,
            "eep_status": "canonical",
            "eep_origin": "berliner_recalibrated",
            "source_eep": "rosenfield2016_match_eep_v2.0",
            "metric": _metric_label(spec.metric),
            "coverage": coverage.to_dict(),
            "rotations": {},
            "official_isochrone_dir": (
                str(Path(official_iso_dir)) if official_iso_dir else None
            ),
            "provenance": {
                "tracks_source": str(source_path),
                "r16_release": "padova_tracks v2.0",
                "r16_repository": (
                    "https://github.com/philrosenfield/padova_tracks"
                ),
                "r16_doi": "10.5281/zenodo.61584",
                "parent_model": "PARSEC v1.2S",
                "colibri": (
                    "COLIBRI PR16 (Marigo et al. 2013; "
                    "Rosenfield et al. 2016)"
                ),
                "v12s_hb_reference": str(v12s_path),
                "rotation": 0.0,
                "eep_range": [1, int(max(spec.anchors.values()))],
            },
        },
    )
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None and write:
        out_path.mkdir(parents=True, exist_ok=True)

    tabs, hbs = load_parsec_rotation_grid(source_path)
    if not tabs:
        raise ParsecRepairError(
            f"no Rosenfield2016 tracks in {source_path}"
        )
    tpagb_ages = _v12s_hb_tpagb_log_ages(v12s_path)
    hb_grid = _build_r16_hb_grid(hbs, tpagb_ages, spec=spec)
    rotation = 0.0

    parsed_tracks: list[tuple[float, Mapping[str, np.ndarray]]] = []
    for name, raw in tabs.items():
        info = parse_parsec_filename(name)
        if (
            info is None
            or info.format_version != PARSEC_R16_FORMAT_VERSION
        ):
            continue
        parsed_tracks.append((info.initial_mass, raw))
    parsed_tracks.sort(key=lambda item: item[0])
    masses = [mass for mass, _ in parsed_tracks]
    if len(set(masses)) != len(masses):
        raise ValueError("Rosenfield2016 grid has duplicate initial masses")

    eep_tracks: list[tuple[float, dict[str, np.ndarray]]] = []
    raw_tracks: list[tuple[float, dict[str, np.ndarray]]] = []
    track_details: list[dict[str, Any]] = []
    for mass, raw in parsed_tracks:
        columns = convert_rosenfield2016_columns(raw)
        n_rows = len(columns["AGE"])
        if n_rows == _R16_VLMS_ROWS:
            raw_tracks.append((mass, columns))
            continue
        repaired = _repair_r16_track(
            columns,
            hb_grid,
            spec=spec,
            initial_mass=mass,
            rotation=rotation,
        )
        eep_tracks.append((mass, repaired.columns))
        report.extend_issues(repaired.issues)
        track_details.append({"initial_mass": mass, **repaired.details()})

    if not eep_tracks:
        raise ValueError(
            f"no Rosenfield2016 tracks repaired from {source_path}"
        )

    fits_path: Path | None = None
    vlms_fits_path: Path | None = None
    if out_path is not None and write:
        stem = (
            f"VAR_ROT{rotation:.2f}_SH_Z{coverage.metallicity:g}_"
            f"Y{coverage.helium:g}"
        )
        metadata = {
            "MODEL": f"PARSECv{spec.version}",
            "Z": float(coverage.metallicity),
            "Y": float(coverage.helium),
            "ROT": float(rotation),
            "EEDEF": spec.name,
            "EEMETRIC": _metric_label(spec.metric),
            "HBSRC": "R16_HB",
            "COLIBRI": "PR16",
            "R16REL": "v2.0",
            "NTRACKS": len(eep_tracks),
            "MASSMIN": eep_tracks[0][0],
            "MASSMAX": eep_tracks[-1][0],
        }
        fits_path = write_eep_tracks_fits(
            out_path / f"{stem}.fits",
            eep_tracks,
            metadata,
        )
        if raw_tracks:
            vlms_stem = (
                f"VLMS_ROT{rotation:.2f}_SH_Z{coverage.metallicity:g}_"
                f"Y{coverage.helium:g}"
            )
            vlms_fits_path = write_raw_tracks_fits(
                out_path / f"{vlms_stem}.fits",
                raw_tracks,
                {
                    "MODEL": f"PARSECv{spec.version}",
                    "Z": float(coverage.metallicity),
                    "Y": float(coverage.helium),
                    "ROT": float(rotation),
                    "NOTE": (
                        "Rosenfield2016 VLMS subset without EEP "
                        "recalibration"
                    ),
                },
            )

    route_counts: dict[str, int] = {}
    for item in track_details:
        route_name = str(item["route"])
        route_counts[route_name] = route_counts.get(route_name, 0) + 1
    eep_min = min(float(cols["eep"][0]) for _, cols in eep_tracks)
    eep_max = max(float(cols["eep"][-1]) for _, cols in eep_tracks)
    details = {
        "rotation": rotation,
        "n_eep_tracks": len(eep_tracks),
        "n_vlms_tracks": len(raw_tracks),
        "eep_initial_mass_range": [
            float(eep_tracks[0][0]),
            float(eep_tracks[-1][0]),
        ],
        "vlms_initial_mass_range": (
            [float(raw_tracks[0][0]), float(raw_tracks[-1][0])]
            if raw_tracks
            else None
        ),
        "route_counts": route_counts,
        "eep_min": eep_min,
        "eep_max": eep_max,
        "fits": str(fits_path) if fits_path is not None else None,
        "vlms_fits": (
            str(vlms_fits_path) if vlms_fits_path is not None else None
        ),
        "tracks": track_details,
    }
    rotation_result = ParsecRotationRepairResult(
        rotation=rotation,
        tracks=tuple(eep_tracks),
        vlms_tracks=tuple(raw_tracks),
        details=details,
        fits_path=fits_path,
        vlms_fits_path=vlms_fits_path,
    )
    report.metadata["rotations"][f"{rotation:.2f}"] = {
        key: value
        for key, value in details.items()
        if key != "tracks"
    }

    validation: dict[str, Any] | None = None
    if official_iso_dir is not None:
        validation = _validate_r16_result(
            rotation_result,
            official_iso_dir=Path(official_iso_dir),
            metallicity=float(coverage.metallicity),
            helium=float(coverage.helium),
            spec=spec,
            log_age=log_age,
            interpolation=interpolation,
            report=report,
        )
        report.metadata["validation"] = validation

    if out_path is not None and write:
        report.write_json(out_path / "repair_report.json")
    return ParsecRepairResult(
        coverage=coverage,
        rotations=(rotation_result,),
        report=report,
        validation=validation,
    )


def _r16_native_columns(
    raw: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Convert one R16 MATCH track to canonical columns with row EEPs."""
    columns = convert_rosenfield2016_columns(raw)
    n_rows = len(columns["AGE"])
    if n_rows == 0:
        raise ParsecRepairError("Rosenfield2016 track has no rows")
    return {
        "eep": np.arange(1, n_rows + 1, dtype=float),
        **columns,
    }


def build_parsec_rosenfield2016_native_grid(
    source: str | Path,
    *,
    spec: EEPSpec | None = None,
    out_dir: str | Path | None = None,
    write: bool = False,
) -> ParsecRepairResult:
    """Build the unchanged native-row Rosenfield et al. (2016) grid.

    Unlike ``repair_parsec_rosenfield2016_grid``, this keeps every released
    MATCH track as shipped: ``eep`` is the 1-based data row number (``1..N``)
    with no stitching or recalibration.  Low-mass TAB tracks therefore end at
    the RGB tip, the 600-row HB tracks stay in a separate ``hb_`` group, and
    the 600-row VLMS tracks stay in ``vlms_``.  The resulting grid coexists
    with the berliner-recalibrated ``parsec_v1.2s_r16_bln`` grid.

    Parameters
    ----------
    source : str | Path
        Rosenfield2016 per-metallicity ``Z<z>Y<y>.tar.gz`` archive.
    spec : EEPSpec | None, optional
        Native EEP spec; defaults to ``PARSEC_V12S_R16_NATIVE_SPEC``.
    out_dir : str | Path | None, optional
        Optional directory for a native EEP FITS product when ``write`` is
        true.
    write : bool, optional
        Whether to write native FITS products when ``out_dir`` is given.

    Returns
    -------
    ParsecRepairResult
        Coverage, native-row track groups and report metadata.

    Raises
    ------
    ValueError
        If the source is not a non-rotating Rosenfield2016 grid with unique
        Z/Y metadata or tracks with duplicate masses.
    ParsecRepairError
        If a released track has an unsupported layout.
    """
    source_path = Path(source)
    coverage = inspect_parsec_grid(source_path)
    if coverage.format_version != PARSEC_R16_FORMAT_VERSION:
        raise ValueError(
            f"expected a {PARSEC_R16_FORMAT_VERSION} grid, found "
            f"{coverage.format_version!r}"
        )
    if coverage.metallicity is None or coverage.helium is None:
        raise ValueError("Rosenfield2016 grid has no unique Z/Y metadata")
    if coverage.rotation_values != (0.0,):
        raise ValueError("Rosenfield2016 grid must be non-rotating")
    if spec is None:
        spec = PARSEC_V12S_R16_NATIVE_SPEC
    if spec.family != "parsec":
        raise ValueError(f"EEP spec {spec.name!r} is not a PARSEC spec")

    report = RepairReport(
        operation="build_parsec_rosenfield2016_native_grid",
        model="PARSEC",
        version=spec.version,
        source=source_path,
        metadata={
            "eep_spec": spec.name,
            "eep_status": "native",
            "eep_origin": "rosenfield2016_match_eep_rows",
            "source_eep": "rosenfield2016_match_eep_v2.0",
            "coverage": coverage.to_dict(),
            "rotations": {},
            "provenance": {
                "tracks_source": str(source_path),
                "r16_release": "padova_tracks v2.0",
                "r16_repository": (
                    "https://github.com/philrosenfield/padova_tracks"
                ),
                "r16_doi": "10.5281/zenodo.61584",
                "parent_model": "PARSEC v1.2S",
                "colibri": (
                    "COLIBRI PR16 (Marigo et al. 2013; "
                    "Rosenfield et al. 2016)"
                ),
                "rotation": 0.0,
                "eep_layout": "1-based data row number (1..N)",
            },
        },
    )
    tabs, hbs = load_parsec_rotation_grid(source_path)
    if not tabs:
        raise ParsecRepairError(
            f"no Rosenfield2016 tracks in {source_path}"
        )

    def _collect(
        mapping: Mapping[str, Mapping[str, np.ndarray]],
    ) -> list[tuple[float, dict[str, np.ndarray]]]:
        collected: list[tuple[float, dict[str, np.ndarray]]] = []
        for name, raw in mapping.items():
            info = parse_parsec_filename(name)
            if info is None:
                continue
            columns = _r16_native_columns(raw)
            collected.append((float(info.initial_mass), columns))
        collected.sort(key=lambda item: item[0])
        masses = [mass for mass, _ in collected]
        if len(set(masses)) != len(masses):
            raise ValueError(
                "Rosenfield2016 grid has duplicate initial masses"
            )
        return collected

    all_tracks = _collect(tabs)
    vlms_tracks: list[tuple[float, dict[str, np.ndarray]]] = []
    eep_tracks: list[tuple[float, dict[str, np.ndarray]]] = []
    for mass, columns in all_tracks:
        if len(columns["AGE"]) == _R16_VLMS_ROWS:
            vlms_tracks.append((mass, columns))
        else:
            eep_tracks.append((mass, columns))
    hb_tracks = _collect(hbs)
    if not eep_tracks and not vlms_tracks and not hb_tracks:
        raise ParsecRepairError(
            f"no Rosenfield2016 tracks in {source_path}"
        )

    if hb_tracks:
        hb_rows = {len(columns["AGE"]) for _, columns in hb_tracks}
        if hb_rows != {_R16_HB_ROWS}:
            raise ParsecRepairError(
                f"unexpected Rosenfield2016 HB row counts: {sorted(hb_rows)}"
            )
    eep_rows = {len(columns["AGE"]) for _, columns in eep_tracks}
    eep_lengths = sorted(eep_rows | ({_R16_HB_ROWS} if hb_tracks else set()))
    report.metadata["provenance"]["eep_lengths"] = eep_lengths

    out_path = Path(out_dir) if out_dir is not None else None
    fits_path: Path | None = None
    vlms_fits_path: Path | None = None
    if out_path is not None and write:
        out_path.mkdir(parents=True, exist_ok=True)
        stem = (
            f"VAR_ROT0.00_SH_Z{coverage.metallicity:g}_"
            f"Y{coverage.helium:g}"
        )
        fits_path = write_eep_tracks_fits(
            out_path / f"{stem}.fits",
            eep_tracks,
            {
                "MODEL": f"PARSECv{spec.version}",
                "Z": float(coverage.metallicity),
                "Y": float(coverage.helium),
                "ROT": 0.0,
                "EEDEF": spec.name,
                "HBSRC": "SEPARATE",
                "NTRACKS": len(eep_tracks),
                "MASSMIN": eep_tracks[0][0] if eep_tracks else 0.0,
                "MASSMAX": eep_tracks[-1][0] if eep_tracks else 0.0,
            },
        )
        if vlms_tracks:
            vlms_fits_path = write_raw_tracks_fits(
                out_path / f"VLMS_ROT0.00_SH_Z{coverage.metallicity:g}_"
                f"Y{coverage.helium:g}.fits",
                vlms_tracks,
                {
                    "MODEL": f"PARSECv{spec.version}",
                    "Z": float(coverage.metallicity),
                    "Y": float(coverage.helium),
                    "ROT": 0.0,
                    "NOTE": "Rosenfield2016 native VLMS subset",
                },
            )

    details = {
        "rotation": 0.0,
        "n_eep_tracks": len(eep_tracks),
        "n_vlms_tracks": len(vlms_tracks),
        "n_hb_tracks": len(hb_tracks),
        "eep_initial_mass_range": (
            [float(eep_tracks[0][0]), float(eep_tracks[-1][0])]
            if eep_tracks
            else None
        ),
        "vlms_initial_mass_range": (
            [float(vlms_tracks[0][0]), float(vlms_tracks[-1][0])]
            if vlms_tracks
            else None
        ),
        "hb_initial_mass_range": (
            [float(hb_tracks[0][0]), float(hb_tracks[-1][0])]
            if hb_tracks
            else None
        ),
        "eep_lengths": eep_lengths,
        "eep_min": 1.0,
        "eep_max": float(max(eep_lengths)) if eep_lengths else None,
        "fits": str(fits_path) if fits_path is not None else None,
        "vlms_fits": (
            str(vlms_fits_path) if vlms_fits_path is not None else None
        ),
        "tracks": [
            {
                "initial_mass": mass,
                "route": "native",
                "n_eep": len(columns["AGE"]),
                "eep_min": 1.0,
                "eep_max": float(len(columns["AGE"])),
            }
            for mass, columns in eep_tracks
        ],
    }
    rotation_result = ParsecRotationRepairResult(
        rotation=0.0,
        tracks=tuple(eep_tracks),
        vlms_tracks=tuple(vlms_tracks),
        hb_tracks=tuple(hb_tracks),
        details=details,
        fits_path=fits_path,
        vlms_fits_path=vlms_fits_path,
    )
    report.metadata["rotations"]["0.00"] = {
        key: value for key, value in details.items() if key != "tracks"
    }
    if out_path is not None and write:
        report.write_json(out_path / "repair_report.json")
    return ParsecRepairResult(
        coverage=coverage,
        rotations=(rotation_result,),
        report=report,
        validation=None,
    )


@dataclass(frozen=True)
class ParsecGridArchive:
    """One PARSEC Z grid loaded from a jam ``.npz`` archive."""

    meta: dict[str, Any]
    tracks: tuple[tuple[float, float, dict[str, np.ndarray]], ...]
    vlms_tracks: tuple[tuple[float, float, dict[str, np.ndarray]], ...] = ()
    hb_tracks: tuple[tuple[float, float, dict[str, np.ndarray]], ...] = ()


def _canonical_repair_columns(
    columns: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Convert repaired PARSEC raw columns to canonical loader columns."""
    from berliner.isochrones.loaders import _canonicalize_parsec_columns

    raw = dict(columns)
    if "EEP" not in raw and "eep" in raw:
        raw["EEP"] = raw["eep"]
    return {
        key: np.asarray(value, dtype=float)
        for key, value in _canonicalize_parsec_columns(raw).items()
    }


def _pack_track_group(
    records: Sequence[tuple[float, float, Mapping[str, np.ndarray]]],
) -> dict[str, np.ndarray]:
    """Pack variable-length track columns into flat arrays plus offsets."""
    present: set[str] = set()
    for _, _, columns in records:
        present.update(columns)
    names = [name for name in _PARSEC_JAM_COLUMNS if name in present]
    names.extend(sorted(present.difference(names)))

    n_tracks = len(records)
    track_start = np.zeros(n_tracks, dtype=np.int64)
    track_n_pts = np.zeros(n_tracks, dtype=np.int32)
    track_initial_mass = np.zeros(n_tracks, dtype=float)
    track_rotation = np.zeros(n_tracks, dtype=float)
    total_rows = 0
    lengths: list[int] = []
    for index, (rotation, mass, columns) in enumerate(records):
        if not columns:
            raise ValueError("cannot pack an empty PARSEC track")
        column_lengths = {len(np.asarray(value)) for value in columns.values()}
        if len(column_lengths) != 1:
            raise ValueError(
                f"track {mass:g} has inconsistent column lengths"
            )
        n_rows = next(iter(column_lengths))
        track_start[index] = total_rows
        track_n_pts[index] = n_rows
        track_initial_mass[index] = float(mass)
        track_rotation[index] = float(rotation)
        lengths.append(n_rows)
        total_rows += n_rows

    data = np.full((total_rows, len(names)), np.nan, dtype=float)
    for index, (_, _, columns) in enumerate(records):
        start = int(track_start[index])
        n_rows = lengths[index]
        for col_index, name in enumerate(names):
            if name in columns:
                data[start : start + n_rows, col_index] = np.asarray(
                    columns[name], dtype=float
                )
    return {
        "column_names": np.array(names, dtype=str),
        "data": data,
        "track_start": track_start,
        "track_n_pts": track_n_pts,
        "track_initial_mass": track_initial_mass,
        "track_rotation": track_rotation,
    }


def write_parsec_grid_npz(
    result: ParsecRepairResult,
    path: str | Path,
    *,
    include_vlms: bool = True,
    include_hb: bool = False,
) -> Path:
    """Write one repaired PARSEC Z grid to a compact jam ``.npz`` archive.

    Parameters
    ----------
    result : ParsecRepairResult
        Repaired grid result.
    path : str | Path
        Output ``.npz`` path.
    include_vlms : bool, optional
        Whether to include VLMS tracks in a separate group.
    include_hb : bool, optional
        Whether to include the non-rotating HB grid in a separate ``hb_``
        group.

    Returns
    -------
    Path
        Written path.
    """
    eep_records: list[tuple[float, float, dict[str, np.ndarray]]] = []
    vlms_records: list[tuple[float, float, dict[str, np.ndarray]]] = []
    hb_records: list[tuple[float, float, dict[str, np.ndarray]]] = []
    for rotation_result in sorted(
        result.rotations, key=lambda item: item.rotation
    ):
        for mass, columns in sorted(
            rotation_result.tracks, key=lambda item: item[0]
        ):
            eep_records.append(
                (
                    float(rotation_result.rotation),
                    float(mass),
                    _canonical_repair_columns(columns),
                )
            )
        if include_vlms:
            for mass, columns in sorted(
                rotation_result.vlms_tracks, key=lambda item: item[0]
            ):
                vlms_records.append(
                    (
                        float(rotation_result.rotation),
                        float(mass),
                        _canonical_repair_columns(columns),
                    )
                )
        if include_hb:
            for mass, columns in sorted(
                rotation_result.hb_tracks, key=lambda item: item[0]
            ):
                hb_records.append(
                    (
                        float(rotation_result.rotation),
                        float(mass),
                        _canonical_repair_columns(columns),
                    )
                )

    eep_payload = _pack_track_group(eep_records)
    vlms_payload = _pack_track_group(vlms_records)
    meta = {
        "schema": PARSEC_GRID_NPZ_SCHEMA,
        "model": "PARSEC",
        "version": result.report.version,
        "eep_spec": result.report.metadata.get("eep_spec"),
        "eep_status": result.report.metadata.get("eep_status"),
        "eep_origin": result.report.metadata.get("eep_origin"),
        "source_eep": result.report.metadata.get("source_eep"),
        "z": result.coverage.metallicity,
        "y": result.coverage.helium,
        "source": result.coverage.source,
        "coverage": result.coverage.to_dict(),
        "rotations": result.report.metadata.get("rotations", {}),
        "repair": result.report.to_dict(),
        "validation": result.validation,
    }
    if result.report.metadata.get("provenance") is not None:
        meta["provenance"] = result.report.metadata["provenance"]
    payload: dict[str, np.ndarray] = {
        "schema_version": np.array(PARSEC_GRID_NPZ_SCHEMA),
        "meta_json": np.array(json.dumps(meta, sort_keys=True)),
    }
    payload.update(eep_payload)
    for key, value in vlms_payload.items():
        payload[f"vlms_{key}"] = value
    if hb_records:
        hb_payload = _pack_track_group(hb_records)
        for key, value in hb_payload.items():
            payload[f"hb_{key}"] = value

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **payload)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output


def load_parsec_grid_npz(path: str | Path) -> ParsecGridArchive:
    """Load one PARSEC jam ``.npz`` grid archive.

    Parameters
    ----------
    path : str | Path
        Jam archive path.

    Returns
    -------
    ParsecGridArchive
        Metadata and reconstructed ``(rotation, initial_mass, columns)``
        tracks.

    Raises
    ------
    ValueError
        If the archive schema or array shapes are invalid.
    """
    def _unpack_group(
        archive: np.lib.npyio.NpzFile,
        prefix: str,
    ) -> tuple[tuple[float, float, dict[str, np.ndarray]], ...]:
        names_key = f"{prefix}column_names"
        data_key = f"{prefix}data"
        start_key = f"{prefix}track_start"
        npts_key = f"{prefix}track_n_pts"
        mass_key = f"{prefix}track_initial_mass"
        rot_key = f"{prefix}track_rotation"
        if names_key not in archive.files:
            return ()
        column_names = [str(name) for name in archive[names_key]]
        data = np.asarray(archive[data_key], dtype=float)
        starts = np.asarray(archive[start_key], dtype=np.int64)
        n_pts = np.asarray(archive[npts_key], dtype=np.int64)
        masses = np.asarray(archive[mass_key], dtype=float)
        rotations = np.asarray(archive[rot_key], dtype=float)
        if data.ndim != 2 or data.shape[1] != len(column_names):
            raise ValueError("PARSEC jam track data has invalid shape")
        if not (starts.shape == n_pts.shape == masses.shape == rotations.shape):
            raise ValueError("PARSEC jam track index arrays have invalid shape")
        tracks: list[tuple[float, float, dict[str, np.ndarray]]] = []
        for index in range(masses.size):
            start = int(starts[index])
            n_rows = int(n_pts[index])
            if start < 0 or n_rows < 0 or start + n_rows > data.shape[0]:
                raise ValueError("PARSEC jam track offsets are out of bounds")
            block = data[start : start + n_rows]
            columns = {
                name: np.array(block[:, col_index], dtype=float, copy=True)
                for col_index, name in enumerate(column_names)
            }
            tracks.append(
                (float(rotations[index]), float(masses[index]), columns)
            )
        return tuple(tracks)

    with np.load(path, allow_pickle=False) as archive:
        if "schema_version" not in archive.files:
            raise ValueError("PARSEC jam archive has no schema_version")
        schema = str(archive["schema_version"])
        if schema != PARSEC_GRID_NPZ_SCHEMA:
            raise ValueError(
                f"unsupported PARSEC jam schema {schema!r}"
            )
        meta = json.loads(str(archive["meta_json"]))
        if not isinstance(meta, dict):
            raise ValueError("PARSEC jam metadata must decode to an object")
        tracks = _unpack_group(archive, "")
        vlms_tracks = _unpack_group(archive, "vlms_")
        hb_tracks = _unpack_group(archive, "hb_")
    return ParsecGridArchive(
        meta=meta,
        tracks=tracks,
        vlms_tracks=vlms_tracks,
        hb_tracks=hb_tracks,
    )
