"""Single-star forward modeling from age, mass and metallicity.

The facade chains three steps while staying on the track EEP coordinate:

1. interpolate the enclosing tracks in ``log10(initial_mass)`` at fixed EEP;
2. invert the resulting ``age(eep)`` relation with ``age_to_eep`` from
   ``berliner.coordinates``;
3. evaluate surface properties at that EEP and convert them to magnitudes
   through a ``PhotometricSystem``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from berliner.coordinates import age_to_eep
from berliner.interpolation import PchipCurve
from berliner.isochrones.types import Track

from .photometry import (
    DEFAULT_Z_SUN,
    PhotometricSystem,
    PhotometryResult,
)
from .photometry import photometry as compute_photometry

NDArrayFloat = npt.NDArray[np.floating]
MetallicityKind = Literal["feh", "z"]

DEFAULT_EEP_RANGE = (1.0, 808.0)
COMPOSITION_TOLERANCE_DEX = 0.1
MODEL_COLUMNS = ("age", "log_teff", "log_g", "log_l")


@dataclass(frozen=True)
class StarObservation:
    """Structured prediction of the single-star forward model.

    All array fields share the broadcast shape of the input parameters; scalar
    inputs produce zero-dimensional arrays.

    Parameters
    ----------
    age : npt.NDArray[np.floating]
        Requested ages in years.
    initial_mass : npt.NDArray[np.floating]
        Requested initial masses in solar masses.
    metallicity : npt.NDArray[np.floating]
        Requested metallicity values.
    metallicity_kind : {"feh", "z"}
        Interpretation of ``metallicity``.
    alpha_feh : npt.NDArray[np.floating]
        Alpha-element enhancement used for the BC evaluation.
    eep : npt.NDArray[np.floating]
        EEP coordinate located at the requested age.
    log_teff, log_g, log_l : npt.NDArray[np.floating]
        Logarithmic effective temperature, surface gravity and luminosity.
    teff : npt.NDArray[np.floating]
        Effective temperature in Kelvin.
    photometry : PhotometryResult
        Bolometric corrections and absolute/apparent magnitudes.
    """

    age: NDArrayFloat
    initial_mass: NDArrayFloat
    metallicity: NDArrayFloat
    metallicity_kind: MetallicityKind
    alpha_feh: NDArrayFloat
    eep: NDArrayFloat
    log_teff: NDArrayFloat
    log_g: NDArrayFloat
    log_l: NDArrayFloat
    teff: NDArrayFloat
    photometry: PhotometryResult

    @property
    def magnitudes(self) -> dict[str, NDArrayFloat]:
        """Absolute band magnitudes keyed by band name."""
        return self.photometry.absolute_magnitudes

    @property
    def apparent_magnitudes(self) -> dict[str, NDArrayFloat] | None:
        """Apparent band magnitudes when a distance was supplied."""
        return self.photometry.apparent_magnitudes


def _meta_float(meta: Mapping[str, object], *keys: str) -> float | None:
    """Return the first finite float stored under ``keys`` in track metadata."""
    for key in keys:
        if key not in meta:
            continue
        value = meta[key]
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            return number
    return None


def _shared_track_meta(track_list: Sequence[Track]) -> dict[str, object]:
    """Return composition metadata shared by every track in a stack."""
    meta: dict[str, object] = {}
    for key in ("feh", "z", "alpha_feh", "y", "rotation", "vvcrit"):
        values: list[object] = []
        for track in track_list:
            if key not in track.meta:
                break
            values.append(track.meta[key])
        if len(values) != len(track_list):
            continue
        try:
            numeric = [float(value) for value in values]
        except (TypeError, ValueError):
            continue
        if not all(
            np.isclose(value, numeric[0], rtol=0.0, atol=1.0e-12)
            for value in numeric
        ):
            raise ValueError(
                f"tracks have inconsistent {key!r} composition metadata"
            )
        meta[key] = numeric[0]
    return meta


def _prepare_track_grid(
    tracks: Track | Sequence[Track],
    eep_range: tuple[float, float],
) -> tuple[
    Mapping[str, object],
    NDArrayFloat,
    NDArrayFloat,
    dict[str, NDArrayFloat],
    npt.NDArray[np.int64],
]:
    """Align EEP tracks onto one axis for mass interpolation."""
    if isinstance(tracks, Track):
        track_list = [tracks]
    else:
        track_list = list(tracks)
    if not track_list:
        raise ValueError("tracks must contain at least one track")
    track_list.sort(key=lambda track: track.initial_mass)
    meta = _shared_track_meta(track_list)

    masses = np.array([track.initial_mass for track in track_list], dtype=float)
    if np.any(~np.isfinite(masses)) or np.any(masses <= 0.0):
        raise ValueError("track initial masses must be finite and positive")
    if masses.size > 1 and np.any(np.diff(masses) <= 0.0):
        raise ValueError("track initial masses must be strictly increasing")

    lo, hi = float(eep_range[0]), float(eep_range[1])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0.0 or hi < lo:
        raise ValueError("eep_range must satisfy 0 < low <= high")
    eep_start = int(np.ceil(lo))
    eep_end = int(np.floor(hi))
    if eep_end < eep_start:
        raise ValueError("eep_range contains no integer EEP")

    prepared: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    axis_end = eep_start - 1
    for track in track_list:
        required = ("eep", *MODEL_COLUMNS)
        missing = [key for key in required if key not in track.columns]
        if missing:
            raise KeyError(
                f"track {track.initial_mass:g} is missing columns: {missing}"
            )
        eep = np.asarray(track.columns["eep"], dtype=float)
        if eep.ndim != 1 or eep.size < 2:
            raise ValueError(
                f"track {track.initial_mass:g} needs at least two EEP rows"
            )
        if np.any(~np.isfinite(eep)) or np.any(np.diff(eep) <= 0.0):
            raise ValueError(
                f"track {track.initial_mass:g} has a non-increasing EEP column"
            )
        if eep[0] > eep_start + 1.0e-8:
            raise ValueError(
                f"track {track.initial_mass:g} starts at EEP {eep[0]:g}, "
                f"above requested eep_range start {eep_start}"
            )
        arrays: dict[str, np.ndarray] = {}
        for key in MODEL_COLUMNS:
            values = np.asarray(track.columns[key], dtype=float)
            if values.shape != eep.shape:
                raise ValueError(
                    f"track {track.initial_mass:g} column {key!r} has shape "
                    f"{values.shape}, expected {eep.shape}"
                )
            if np.any(~np.isfinite(values)):
                raise ValueError(
                    f"track {track.initial_mass:g} column {key!r} has non-finite values"
                )
            arrays[key] = values
        ages = arrays["age"]
        if np.any(ages < 0.0) or np.any(np.diff(ages) < 0.0):
            raise ValueError(f"track {track.initial_mass:g} has non-monotonic ages")
        track_end = int(min(np.floor(eep[-1]), eep_end))
        if track_end >= eep_start:
            axis_end = max(axis_end, track_end)
        prepared.append((eep, arrays))

    if axis_end < eep_start:
        raise ValueError(f"no track covers EEP range [{eep_start}, {eep_end}]")

    eep_axis = np.arange(eep_start, axis_end + 1, dtype=float)
    n_tracks = len(track_list)
    columns = {
        key: np.full((n_tracks, eep_axis.size), np.nan, dtype=float)
        for key in MODEL_COLUMNS
    }
    n_valid = np.zeros(n_tracks, dtype=np.int64)
    for idx, (eep, arrays) in enumerate(prepared):
        track_end = int(min(np.floor(eep[-1]), axis_end))
        if track_end < eep_start:
            continue
        n_rows = track_end - eep_start + 1
        grid = eep_axis[:n_rows]
        for key in MODEL_COLUMNS:
            columns[key][idx, :n_rows] = np.interp(grid, eep, arrays[key])
        n_valid[idx] = n_rows
    return meta, masses, eep_axis, columns, n_valid


def _interp_rows(
    axis: NDArrayFloat,
    values: NDArrayFloat,
    points: NDArrayFloat,
) -> NDArrayFloat:
    """Linearly interpolate one point per row of a 2-D value array."""
    n_rows, n_axis = values.shape
    if n_axis < 2:
        return np.full(n_rows, np.nan, dtype=float)
    upper = np.searchsorted(axis, points, side="right")
    upper = np.clip(upper, 1, n_axis - 1)
    lower = upper - 1
    x0 = axis[lower]
    x1 = axis[upper]
    span = x1 - x0
    fraction = np.divide(
        points - x0,
        span,
        out=np.zeros_like(points, dtype=float),
        where=span != 0.0,
    )
    rows = np.arange(n_rows)
    return values[rows, lower] * (1.0 - fraction) + values[rows, upper] * fraction


def _check_track_metallicity(
    meta: Mapping[str, object],
    requested: NDArrayFloat,
    kind: MetallicityKind,
    z_sun: float,
) -> None:
    """Validate requested metallicities against fixed track composition."""
    track_feh = _meta_float(meta, "feh")
    track_z = _meta_float(meta, "z")
    if track_feh is None and track_z is None:
        return
    if kind == "feh":
        if track_feh is not None:
            expected = track_feh
        else:
            assert track_z is not None
            expected = float(np.log10(track_z / z_sun))
        delta = np.abs(requested - expected)
    else:
        if track_z is not None:
            expected = track_z
        else:
            assert track_feh is not None
            expected = float(z_sun * 10.0**track_feh)
        delta = np.abs(np.log10(requested / expected))
    if np.any(delta > COMPOSITION_TOLERANCE_DEX):
        raise ValueError(
            "requested metallicity does not match the track composition "
            f"([Fe/H]={track_feh}, Z={track_z})"
        )


def _select_bc_metallicity(
    source: str,
    meta: Mapping[str, object],
    requested: NDArrayFloat,
    kind: MetallicityKind,
) -> tuple[NDArrayFloat, MetallicityKind]:
    """Use native track composition for the BC grid when it is known."""
    track_feh = _meta_float(meta, "feh")
    track_z = _meta_float(meta, "z")
    if source == "ybc":
        if track_z is not None:
            return np.full(requested.shape, track_z), "z"
        if track_feh is not None:
            return np.full(requested.shape, track_feh), "feh"
    else:
        if track_feh is not None:
            return np.full(requested.shape, track_feh), "feh"
        if track_z is not None:
            return np.full(requested.shape, track_z), "z"
    return requested, kind


def _build_mass_segments(
    masses: NDArrayFloat,
    columns: Mapping[str, NDArrayFloat],
    n_valid: npt.NDArray[np.int64],
) -> list[tuple[int, int, npt.NDArray[np.int64], dict[str, object]]]:
    """Build per-EEP-range PCHIP curves along the initial-mass axis."""
    log_masses = np.log10(masses)
    n_max = int(n_valid.max())
    boundaries = sorted(
        {
            0,
            n_max,
            *(int(value) for value in np.unique(n_valid) if 0 < int(value) < n_max),
        }
    )
    segments: list[tuple[int, int, npt.NDArray[np.int64], dict[str, object]]] = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if end <= start:
            continue
        active = np.flatnonzero(n_valid > start)
        if active.size == 0:
            continue
        curves: dict[str, object] = {}
        if active.size >= 2:
            x = log_masses[active]
            for key in MODEL_COLUMNS:
                curves[key] = PchipCurve(x, columns[key][active, start:end])
        else:
            for key in MODEL_COLUMNS:
                curves[key] = np.asarray(
                    columns[key][active[0], start:end], dtype=float
                )
        segments.append((start, end, active, curves))
    return segments


def _synthetic_track(
    log_mass: float,
    segments: list[tuple[int, int, npt.NDArray[np.int64], dict[str, object]]],
    n_eep: int,
    log_masses: NDArrayFloat,
) -> dict[str, NDArrayFloat]:
    """Interpolate one synthetic track in mass at every EEP grid point."""
    track = {key: np.full(n_eep, np.nan, dtype=float) for key in MODEL_COLUMNS}
    for start, end, active, curves in segments:
        if active.size >= 2:
            for key in MODEL_COLUMNS:
                curve = curves[key]
                assert isinstance(curve, PchipCurve)
                track[key][start:end] = curve(log_mass)
        elif np.isclose(log_mass, log_masses[active[0]], rtol=0.0, atol=1.0e-12):
            for key in MODEL_COLUMNS:
                curve = curves[key]
                assert isinstance(curve, np.ndarray)
                track[key][start:end] = curve
    return track


def forward_star(
    age: npt.ArrayLike,
    initial_mass: npt.ArrayLike,
    metallicity: npt.ArrayLike,
    *,
    tracks: Track | Sequence[Track],
    photometry: PhotometricSystem,
    metallicity_kind: MetallicityKind = "feh",
    alpha_feh: npt.ArrayLike | None = None,
    bands: Sequence[str] | None = None,
    av: npt.ArrayLike = 0.0,
    rv: npt.ArrayLike = 3.1,
    distance_pc: npt.ArrayLike | None = None,
    z_sun: float = DEFAULT_Z_SUN,
    age_coordinate: Literal["log_age", "age"] = "log_age",
    interpolation: Literal["pchip", "linear"] = "pchip",
    eep_range: tuple[float, float] = DEFAULT_EEP_RANGE,
    bounds_error: bool = False,
) -> StarObservation:
    """Predict the observable state of a single star.

    Parameters
    ----------
    age : npt.ArrayLike
        Age in years; must be positive.
    initial_mass : npt.ArrayLike
        Initial mass in solar masses; must be positive and lie within the
        track grid.
    metallicity : npt.ArrayLike
        Metallicity interpreted as ``[Fe/H]`` or total ``Z`` according to
        ``metallicity_kind``.  When the tracks carry composition metadata the
        value is validated against it and the native track composition is used
        for the BC grid.
    tracks : Track or Sequence[Track]
        EEP-resampled tracks sharing one composition.  Tracks must provide
        ``eep``, ``age``, ``log_teff``, ``log_g`` and ``log_l`` columns.
    photometry : PhotometricSystem
        Photometric system and BC grid for magnitude synthesis.
    metallicity_kind : {"feh", "z"}, optional
        Convention of ``metallicity``.
    alpha_feh : npt.ArrayLike | None, optional
        Alpha-element enhancement for the BC grid.  Defaults to the track
        metadata value when present, otherwise zero.
    bands : Sequence[str] | None, optional
        Band subset; defaults to all bands of ``photometry``.
    av : npt.ArrayLike, optional
        V-band extinction in magnitudes; extinction is included in the BC grid
        so absolute magnitudes are extincted while ``m_bol`` stays intrinsic.
    rv : npt.ArrayLike, optional
        Total-to-selective extinction ratio (``3.1`` for YBC grids).
    distance_pc : npt.ArrayLike | None, optional
        Distance in parsec; enables apparent magnitudes and distance modulus.
    z_sun : float, optional
        Solar metallicity used for ``[Fe/H]`` <-> ``Z`` conversion.
    age_coordinate : {"log_age", "age"}, optional
        Coordinate used when inverting age to EEP.
    interpolation : {"pchip", "linear"}, optional
        Mass and age interpolation scheme.  ``"pchip"`` (default) is a smooth,
        shape-preserving cubic Hermite interpolant; ``"linear"`` reproduces the
        piecewise-linear convention.
    eep_range : tuple[float, float], optional
        Integer EEP interval searched; defaults to the shared MIST/PARSEC
        pre-TPAGB range ``(1, 808)``.  Tracks shorter than the upper bound are
        used up to their last available EEP.
    bounds_error : bool, optional
        If ``True``, raise ``ValueError`` when masses or ages fall outside the
        track grid; otherwise those entries return NaN.

    Returns
    -------
    StarObservation
        EEP coordinate, surface properties and synthetic magnitudes.

    Raises
    ------
    ValueError
        If parameters are malformed, requested metallicity or ``alpha_feh``
        conflicts with the track composition, or bounds are exceeded with
        ``bounds_error=True``.
    KeyError
        If required track columns are missing.
    """
    if metallicity_kind not in ("feh", "z"):
        raise ValueError("metallicity_kind must be 'feh' or 'z'")
    if age_coordinate not in ("log_age", "age"):
        raise ValueError("age_coordinate must be 'log_age' or 'age'")
    if interpolation not in ("pchip", "linear"):
        raise ValueError("interpolation must be 'pchip' or 'linear'")
    if not np.isfinite(float(z_sun)) or float(z_sun) <= 0.0:
        raise ValueError("z_sun must be finite and positive")

    age_arr = np.asarray(age, dtype=float)
    mass_arr = np.asarray(initial_mass, dtype=float)
    met_arr = np.asarray(metallicity, dtype=float)
    av_arr = np.asarray(av, dtype=float)
    rv_arr = np.asarray(rv, dtype=float)
    alpha_input = None if alpha_feh is None else np.asarray(alpha_feh, dtype=float)
    distance_input = (
        None if distance_pc is None else np.asarray(distance_pc, dtype=float)
    )

    for name, values in (
        ("age", age_arr),
        ("initial_mass", mass_arr),
        ("metallicity", met_arr),
        ("av", av_arr),
        ("rv", rv_arr),
    ):
        if np.any(~np.isfinite(values)):
            raise ValueError(f"{name} must be finite")
    if alpha_input is not None and np.any(~np.isfinite(alpha_input)):
        raise ValueError("alpha_feh must be finite")
    if distance_input is not None:
        if np.any(~np.isfinite(distance_input)) or np.any(distance_input <= 0.0):
            raise ValueError("distance_pc must be finite and positive")
    if np.any(age_arr <= 0.0):
        raise ValueError("age must be positive")
    if np.any(mass_arr <= 0.0):
        raise ValueError("initial_mass must be positive")
    if metallicity_kind == "z" and np.any(met_arr <= 0.0):
        raise ValueError("metallicity Z must be positive")
    if np.any(av_arr < 0.0):
        raise ValueError("av must be non-negative")
    if np.any(rv_arr <= 0.0):
        raise ValueError("rv must be positive")

    shape_parts: list[tuple[int, ...]] = [
        age_arr.shape,
        mass_arr.shape,
        met_arr.shape,
        av_arr.shape,
        rv_arr.shape,
    ]
    if alpha_input is not None:
        shape_parts.append(alpha_input.shape)
    if distance_input is not None:
        shape_parts.append(distance_input.shape)
    shape = np.broadcast_shapes(*shape_parts)
    n_total = int(np.prod(shape, dtype=int)) if shape else 1

    age_b = np.broadcast_to(age_arr, shape)
    mass_b = np.broadcast_to(mass_arr, shape)
    met_b = np.broadcast_to(met_arr, shape)
    av_b = np.broadcast_to(av_arr, shape)
    rv_b = np.broadcast_to(rv_arr, shape)
    distance_b = (
        None if distance_input is None else np.broadcast_to(distance_input, shape)
    )

    meta, masses, eep_axis, columns, n_valid = _prepare_track_grid(tracks, eep_range)
    met_flat = met_b.reshape(-1)
    _check_track_metallicity(meta, met_flat, metallicity_kind, float(z_sun))
    bc_met_flat, bc_kind = _select_bc_metallicity(
        photometry.source, meta, met_flat, metallicity_kind
    )

    track_alpha = _meta_float(meta, "alpha_feh")
    if alpha_input is None:
        if track_alpha is not None:
            alpha_b = np.full(shape, track_alpha, dtype=float)
        else:
            alpha_b = np.zeros(shape, dtype=float)
    else:
        alpha_b = np.broadcast_to(alpha_input, shape)
        if track_alpha is not None and np.any(
            np.abs(alpha_b - track_alpha) > COMPOSITION_TOLERANCE_DEX
        ):
            raise ValueError(
                "alpha_feh does not match the track composition "
                f"([alpha/Fe]={track_alpha})"
            )
    alpha_flat = alpha_b.reshape(-1)
    age_flat = age_b.reshape(-1)
    mass_flat = mass_b.reshape(-1)
    av_flat = av_b.reshape(-1)
    rv_flat = rv_b.reshape(-1)
    distance_flat = None if distance_b is None else distance_b.reshape(-1)

    log_masses = np.log10(masses)
    in_mass = (mass_flat >= masses[0]) & (mass_flat <= masses[-1])
    if np.any(~in_mass):
        if bounds_error:
            raise ValueError(
                "initial_mass outside track grid range "
                f"[{masses[0]:g}, {masses[-1]:g}] Msun"
            )
        warnings.warn(
            "some initial_mass values are outside the track grid range; returning NaN",
            UserWarning,
            stacklevel=2,
        )

    eep_out = np.full(n_total, np.nan, dtype=float)
    log_teff_out = np.full(n_total, np.nan, dtype=float)
    log_g_out = np.full(n_total, np.nan, dtype=float)
    log_l_out = np.full(n_total, np.nan, dtype=float)
    age_out_of_range = False

    if interpolation == "pchip":
        segments = _build_mass_segments(masses, columns, n_valid)
        mass_groups: dict[float, list[int]] = {}
        for query_idx in range(n_total):
            if not bool(in_mass[query_idx]):
                continue
            mass_groups.setdefault(float(mass_flat[query_idx]), []).append(
                query_idx
            )
        for mass_value, indices in mass_groups.items():
            track_values = _synthetic_track(
                float(np.log10(mass_value)),
                segments,
                eep_axis.size,
                log_masses,
            )
            finite = np.ones(eep_axis.size, dtype=bool)
            for key in MODEL_COLUMNS:
                finite &= np.isfinite(track_values[key])
            if int(np.count_nonzero(finite)) < 2:
                age_out_of_range = True
                continue
            grid = eep_axis[finite]
            age_values = track_values["age"][finite]
            target_ages = np.asarray(
                [age_flat[index] for index in indices], dtype=float
            )
            if age_coordinate == "log_age":
                coord = np.log10(np.clip(age_values, 1.0, None))
                target_coords = np.log10(target_ages)
            else:
                coord = age_values
                target_coords = target_ages
            steps = np.diff(coord)
            tolerance = 1.0e-6 * np.maximum(np.abs(coord[1:]), 1.0)
            if np.any(steps < -tolerance):
                age_out_of_range = True
                continue
            if np.any(steps < 0.0):
                coord = np.maximum.accumulate(coord)
            age_curve = PchipCurve(grid, coord)
            value_curves = {
                key: PchipCurve(grid, track_values[key][finite])
                for key in ("log_teff", "log_g", "log_l")
            }
            for local_index, query_idx in enumerate(indices):
                target_coord = float(target_coords[local_index])
                if target_coord < coord[0] or target_coord > coord[-1]:
                    if bounds_error:
                        raise ValueError(
                            "target_age outside track age range "
                            f"[{age_values[0]:g}, {age_values[-1]:g}] yr"
                        )
                    age_out_of_range = True
                    continue
                eep_value = float(age_curve.invert(target_coord))
                if not np.isfinite(eep_value):
                    age_out_of_range = True
                    continue
                eep_out[query_idx] = eep_value
                log_teff_out[query_idx] = float(
                    value_curves["log_teff"](eep_value)
                )
                log_g_out[query_idx] = float(value_curves["log_g"](eep_value))
                log_l_out[query_idx] = float(value_curves["log_l"](eep_value))
    else:
        mass_weight = np.zeros(n_total, dtype=float)
        pair_groups: dict[tuple[int, int], list[int]] = {}
        for query_idx in range(n_total):
            if not bool(in_mass[query_idx]):
                continue
            mass = float(mass_flat[query_idx])
            position = int(np.searchsorted(masses, mass, side="left"))
            if position < masses.size and masses[position] == mass:
                lo = hi = position
                weight = 0.0
            else:
                hi = position
                lo = position - 1
                span = log_masses[hi] - log_masses[lo]
                weight = (
                    0.0
                    if span <= 0.0
                    else (np.log10(mass) - log_masses[lo]) / span
                )
            mass_weight[query_idx] = weight
            pair_groups.setdefault((int(lo), int(hi)), []).append(query_idx)

        for (lo, hi), indices in pair_groups.items():
            idx = np.asarray(indices, dtype=np.int64)
            n_common = int(min(n_valid[lo], n_valid[hi]))
            if n_common < 2:
                age_out_of_range = True
                continue
            grid = eep_axis[:n_common]
            weight = mass_weight[idx]
            age_grid = (1.0 - weight[:, None]) * columns["age"][lo, :n_common][
                None, :
            ] + weight[:, None] * columns["age"][hi, :n_common][None, :]
            eeps = age_to_eep(
                grid,
                age_grid,
                age_flat[idx],
                age_coordinate=age_coordinate,
                interpolation="linear",
                bounds_error=bounds_error,
            )
            valid = np.isfinite(eeps)
            if not np.any(valid):
                age_out_of_range = True
                continue
            if np.any(~valid):
                age_out_of_range = True
            valid_idx = idx[valid]
            eeps_valid = eeps[valid]
            weight_valid = weight[valid]
            eep_out[valid_idx] = eeps_valid
            for key, target in (
                ("log_teff", log_teff_out),
                ("log_g", log_g_out),
                ("log_l", log_l_out),
            ):
                column_grid = (
                    1.0 - weight_valid[:, None]
                ) * columns[key][lo, :n_common][None, :] + weight_valid[
                    :, None
                ] * columns[key][hi, :n_common][None, :]
                target[valid_idx] = _interp_rows(
                    grid, column_grid, eeps_valid
                )

    if age_out_of_range and not bounds_error:
        warnings.warn(
            "some ages are outside the track age range; returning NaN",
            UserWarning,
            stacklevel=2,
        )

    teff_out = np.power(10.0, log_teff_out)
    valid_model = (
        np.isfinite(eep_out)
        & np.isfinite(log_teff_out)
        & np.isfinite(log_g_out)
        & np.isfinite(log_l_out)
    )

    band_names = photometry.resolve_bands(bands)[0]
    n_bands = len(band_names)
    bc_full = np.full((n_total, n_bands), np.nan, dtype=float)
    m_bol_full = np.full(n_total, np.nan, dtype=float)
    absolute_full = {band: np.full(n_total, np.nan, dtype=float) for band in band_names}
    distance_modulus_full = (
        None if distance_flat is None else np.full(n_total, np.nan, dtype=float)
    )
    apparent_full = (
        None
        if distance_flat is None
        else {band: np.full(n_total, np.nan, dtype=float) for band in band_names}
    )

    valid_indices = np.flatnonzero(valid_model)
    if valid_indices.size:
        subset = compute_photometry(
            log_teff_out[valid_indices],
            log_g_out[valid_indices],
            log_l_out[valid_indices],
            bc_met_flat[valid_indices],
            system=photometry,
            metallicity_kind=bc_kind,
            av=av_flat[valid_indices],
            alpha_feh=alpha_flat[valid_indices],
            rv=rv_flat[valid_indices],
            distance_pc=(
                None if distance_flat is None else distance_flat[valid_indices]
            ),
            z_sun=float(z_sun),
            bands=band_names,
        )
        bc_full[valid_indices, :] = subset.bc
        m_bol_full[valid_indices] = subset.m_bol
        for band in band_names:
            absolute_full[band][valid_indices] = subset.absolute_magnitudes[band]
        if distance_modulus_full is not None:
            assert subset.distance_modulus is not None
            assert subset.apparent_magnitudes is not None
            distance_modulus_full[valid_indices] = subset.distance_modulus
            for band in band_names:
                apparent_full[band][valid_indices] = subset.apparent_magnitudes[band]

    photometry_result = PhotometryResult(
        bands=band_names,
        bc=bc_full.reshape(shape + (n_bands,)),
        m_bol=m_bol_full.reshape(shape),
        absolute_magnitudes={
            band: values.reshape(shape) for band, values in absolute_full.items()
        },
        distance_modulus=(
            None
            if distance_modulus_full is None
            else distance_modulus_full.reshape(shape)
        ),
        apparent_magnitudes=(
            None
            if apparent_full is None
            else {band: values.reshape(shape) for band, values in apparent_full.items()}
        ),
    )
    return StarObservation(
        age=np.array(age_b, dtype=float),
        initial_mass=np.array(mass_b, dtype=float),
        metallicity=np.array(met_b, dtype=float),
        metallicity_kind=metallicity_kind,
        alpha_feh=np.array(alpha_b, dtype=float),
        eep=eep_out.reshape(shape),
        log_teff=log_teff_out.reshape(shape),
        log_g=log_g_out.reshape(shape),
        log_l=log_l_out.reshape(shape),
        teff=teff_out.reshape(shape),
        photometry=photometry_result,
    )
