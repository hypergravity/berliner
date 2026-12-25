"""Isochrone synthesis from EEP-resampled evolutionary tracks."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

from berliner.interpolation import PchipCurve

from .types import Track

_AGE_MONOTONIC_RTOL = 1.0e-6


def _as_tracks(tracks: Track | Sequence[Track]) -> list[Track]:
    if isinstance(tracks, Track):
        return [tracks]
    tracks_list = list(tracks)
    if not tracks_list:
        raise ValueError("empty track list")
    return tracks_list


def _age_coord(
    ages: np.ndarray,
    target_age: float,
    age_coordinate: str,
) -> tuple[np.ndarray, float]:
    if age_coordinate == "log_age":
        coord = np.log10(np.clip(ages, 1.0, None))
        target_coord = np.log10(max(target_age, 1.0))
    elif age_coordinate == "age":
        coord = ages
        target_coord = target_age
    else:
        raise ValueError("age_coordinate must be 'log_age' or 'age'")
    return coord, target_coord


def _sample_at_track_age(
    track: Track,
    target_age: float,
    *,
    age_key: str,
    age_coordinate: str,
    interpolation: str,
    eep_range: tuple[float, float] | None,
):
    ages = np.asarray(track.columns[age_key], dtype=float)
    if ages.ndim != 1 or ages.size < 2:
        raise ValueError(
            f"track {track.initial_mass:g} has invalid age array"
        )
    if not np.all(np.isfinite(ages)):
        raise ValueError(
            f"track {track.initial_mass:g} has non-finite ages"
        )
    steps = np.diff(ages)
    tolerance = _AGE_MONOTONIC_RTOL * np.maximum(np.abs(ages[1:]), 1.0)
    if np.any(steps < -tolerance):
        raise ValueError(
            f"track {track.initial_mass:g} has non-monotonic ages"
        )
    if np.any(steps < 0.0):
        # Official MIST EEP tracks have round-off level age reversals.
        ages = np.maximum.accumulate(ages)

    if eep_range is not None:
        if "eep" not in track.columns:
            raise ValueError("eep_range requires an 'eep' column")
        eep = np.asarray(track.columns["eep"], dtype=float)
        mask = (eep >= float(eep_range[0])) & (eep <= float(eep_range[1]))
        if not np.any(mask):
            return None
        ages = ages[mask]
        if ages.size < 2:
            return None
    else:
        mask = None

    if target_age < ages[0] or target_age > ages[-1]:
        return None
    coord, target_coord = _age_coord(ages, target_age, age_coordinate)

    if interpolation == "pchip":
        if "eep" in track.columns:
            axis = np.asarray(track.columns["eep"], dtype=float)
            if mask is not None:
                axis = axis[mask]
        else:
            axis = np.arange(ages.size, dtype=float)
        if np.any(np.diff(axis) <= 0.0):
            raise ValueError(
                f"track {track.initial_mass:g} needs a strictly increasing "
                "EEP column for pchip interpolation"
            )
        age_curve = PchipCurve(axis, coord)
        solution = float(age_curve.invert(target_coord))
        if not np.isfinite(solution):
            return None
        values: dict[str, float] = {}
        column_names: list[str] = []
        column_arrays: list[np.ndarray] = []
        for key, raw in track.columns.items():
            if key in (age_key, "initial_mass"):
                continue
            if key == "eep":
                values[key] = solution
                continue
            arr = np.asarray(raw, dtype=float)
            if mask is not None:
                arr = arr[mask]
            column_names.append(key)
            column_arrays.append(arr)
        if column_arrays:
            stacked = np.column_stack(column_arrays)
            interpolated = PchipCurve(axis, stacked)(solution)
            for index, key in enumerate(column_names):
                values[key] = float(interpolated[index])
        return values

    hi = int(np.searchsorted(coord, target_coord, side="left"))
    if hi < coord.size and coord[hi] == target_coord:
        lo = hi
        fraction = 0.0
    else:
        if hi == 0 or hi >= coord.size:
            return None
        lo = hi - 1
        denominator = coord[hi] - coord[lo]
        fraction = (
            0.0
            if denominator <= 0.0
            else (target_coord - coord[lo]) / denominator
        )

    values = {}
    for key, raw in track.columns.items():
        if key in (age_key, "initial_mass"):
            continue
        arr = np.asarray(raw, dtype=float)
        if mask is not None:
            arr = arr[mask]
        if lo == hi:
            values[key] = float(arr[lo])
        else:
            left = arr[lo]
            right = arr[hi]
            if np.isfinite(left) and np.isfinite(right):
                values[key] = float(left + fraction * (right - left))
            else:
                values[key] = float(np.nan)
    return values


def _synthesize_track_crossing(
    tracks: list[Track],
    *,
    target_age: float,
    log_age: float,
    column_keys: list[str],
    age_key: str,
    age_coordinate: str,
    interpolation: str,
    eep_range: tuple[float, float] | None,
) -> dict[str, np.ndarray]:
    rows: list[tuple[float, dict[str, float]]] = []
    for track in sorted(tracks, key=lambda item: item.initial_mass):
        state = _sample_at_track_age(
            track,
            target_age,
            age_key=age_key,
            age_coordinate=age_coordinate,
            interpolation=interpolation,
            eep_range=eep_range,
        )
        if state is None:
            continue
        rows.append((float(track.initial_mass), state))

    if not rows:
        raise ValueError(
            f"no tracks bracket age={target_age:g} yr (log_age={log_age:g})"
        )

    rows.sort(key=lambda item: item[0])
    out: dict[str, np.ndarray] = {
        "initial_mass": np.array([mass for mass, _ in rows], dtype=float),
        "age": np.full(len(rows), target_age, dtype=float),
        "log_age": np.full(len(rows), log_age, dtype=float),
    }
    for key in column_keys:
        if key in ("age", "initial_mass"):
            continue
        out[key] = np.array([values[key] for _, values in rows], dtype=float)
    return out


def _is_sequential_eep(eep: np.ndarray) -> bool:
    return eep.size > 0 and np.array_equal(
        eep, np.arange(1, eep.size + 1, dtype=float)
    )


def _synthesize_eep_contour(
    tracks: list[Track],
    *,
    target_age: float,
    log_age: float,
    column_keys: list[str],
    age_key: str,
    age_coordinate: str,
    interpolation: str,
    eep_range: tuple[float, float] | None,
) -> dict[str, np.ndarray]:
    """Trace the target-age contour on the (initial_mass, EEP) surface."""
    prepared = []
    for track in sorted(tracks, key=lambda item: item.initial_mass):
        if "eep" not in track.columns:
            raise ValueError("method='eep_contour' requires an 'eep' column")
        eep = np.asarray(track.columns["eep"], dtype=float)
        if eep.ndim != 1 or eep.size == 0 or np.any(np.diff(eep) <= 0.0):
            raise ValueError(
                f"track {track.initial_mass:g} has invalid EEP array"
            )
        arrays = {
            key: np.asarray(track.columns[key], dtype=float)
            for key in dict.fromkeys([age_key, *column_keys])
        }
        prepared.append(
            {
                "mass": float(track.initial_mass),
                "eep": eep,
                "sequential": _is_sequential_eep(eep),
                "arrays": arrays,
            }
        )

    all_sequential = all(item["sequential"] for item in prepared)
    if all_sequential:
        j_max = max(item["eep"].size for item in prepared)
        j_values = np.arange(1, j_max + 1, dtype=float)
    else:
        j_values = np.unique(
            np.concatenate([item["eep"] for item in prepared])
        )
    if eep_range is not None:
        lo, hi = float(eep_range[0]), float(eep_range[1])
        if hi < lo:
            raise ValueError("eep_range lower bound exceeds upper bound")
        j_values = j_values[(j_values >= lo) & (j_values <= hi)]

    points: list[dict[str, float]] = []
    last_mass: float | None = None
    for j in j_values:
        masses: list[float] = []
        ages: list[float] = []
        values_by_key: dict[str, list[float]] = {key: [] for key in column_keys}
        for item in prepared:
            eep = item["eep"]
            if item["sequential"]:
                if not float(j).is_integer():
                    continue
                j_int = int(j)
                if j_int < 1 or j_int > eep.size:
                    continue
                index = j_int - 1
            else:
                index = int(np.searchsorted(eep, j))
                if index >= eep.size or eep[index] != j:
                    continue
            ages.append(float(item["arrays"][age_key][index]))
            masses.append(item["mass"])
            for key in column_keys:
                if key in ("eep", "age", "initial_mass"):
                    continue
                values_by_key[key].append(
                    float(item["arrays"][key][index])
                )

        if not masses:
            continue
        masses_arr = np.asarray(masses, dtype=float)
        ages_arr = np.asarray(ages, dtype=float)
        coord, target_coord = _age_coord(
            ages_arr, target_age, age_coordinate
        )

        exact = np.flatnonzero(
            np.isclose(coord, target_coord, rtol=0.0, atol=1.0e-12)
        )
        interpolation_pair = None
        mass_solution: float | None = None
        if exact.size:
            track_index = int(exact[0])
            fraction = 0.0
            mass = float(masses_arr[track_index])
        elif interpolation == "pchip":
            if masses_arr.size < 2:
                continue
            if np.any(np.diff(masses_arr) <= 0.0):
                raise ValueError(
                    "pchip contour interpolation requires distinct track masses"
                )
            roots = PchipCurve(masses_arr, coord).invert_roots(target_coord)
            if roots.size == 0:
                continue
            if last_mass is not None:
                monotonic = roots[roots >= last_mass - 1.0e-8]
                if monotonic.size:
                    roots = monotonic
            mass = float(roots[0])
            mass_solution = mass
        else:
            candidates: list[tuple[float, int, float]] = []
            for i in range(masses_arr.size - 1):
                a0 = coord[i]
                a1 = coord[i + 1]
                if a0 >= target_coord >= a1 and a1 < a0:
                    fraction = float((target_coord - a0) / (a1 - a0))
                    candidate_mass = float(
                        masses_arr[i] + fraction * (masses_arr[i + 1] - masses_arr[i])
                    )
                    candidates.append((candidate_mass, i, fraction))
            if not candidates:
                continue
            candidates.sort(key=lambda entry: entry[0])
            if last_mass is not None:
                monotonic = [
                    entry for entry in candidates if entry[0] >= last_mass - 1.0e-8
                ]
                if monotonic:
                    candidates = monotonic
            mass, track_index, fraction = candidates[0]
            mass = float(mass)
            interpolation_pair = (track_index, fraction)

        if masses_arr.size == 1 and not exact.size:
            continue

        point: dict[str, float] = {
            "initial_mass": mass,
            "age": target_age,
            "log_age": log_age,
        }
        if mass_solution is not None:
            value_keys = [
                key
                for key in column_keys
                if key not in ("age", "initial_mass", "eep")
            ]
            if value_keys:
                stacked = np.column_stack(
                    [
                        np.asarray(values_by_key[key], dtype=float)
                        for key in value_keys
                    ]
                )
                interpolated = PchipCurve(masses_arr, stacked)(mass_solution)
                for index, key in enumerate(value_keys):
                    point[key] = float(interpolated[index])
            if "eep" in column_keys:
                point["eep"] = float(j)
        else:
            for key in column_keys:
                if key in ("age", "initial_mass"):
                    continue
                if key == "eep":
                    point[key] = float(j)
                    continue
                column = np.asarray(values_by_key[key], dtype=float)
                if interpolation_pair is None:
                    point[key] = float(column[track_index])
                else:
                    i, fraction = interpolation_pair
                    left = column[i]
                    right = column[i + 1]
                    if np.isfinite(left) and np.isfinite(right):
                        point[key] = float(left + fraction * (right - left))
                    else:
                        point[key] = float(np.nan)
        points.append(point)
        last_mass = mass

    if not points:
        raise ValueError(
            f"no EEP contour solutions for age={target_age:g} yr "
            f"(log_age={log_age:g})"
        )

    points.sort(key=lambda item: item["initial_mass"])
    out: dict[str, np.ndarray] = {
        "initial_mass": np.array(
            [point["initial_mass"] for point in points], dtype=float
        ),
        "age": np.full(len(points), target_age, dtype=float),
        "log_age": np.full(len(points), log_age, dtype=float),
    }
    for key in column_keys:
        if key in ("age", "initial_mass"):
            continue
        out[key] = np.array([point[key] for point in points], dtype=float)
    return out


def synthesize_isochrone(
    tracks: Track | Sequence[Track],
    log_age: float,
    *,
    columns: Sequence[str] | None = None,
    age_key: str = "age",
    age_coordinate: Literal["log_age", "age"] = "log_age",
    interpolation: Literal["pchip", "linear"] = "pchip",
    eep_range: tuple[float, float] | None = None,
    method: Literal["eep_contour", "track"] = "eep_contour",
) -> dict[str, np.ndarray]:
    """Build an isochrone at one age from a set of EEP tracks.

    The default ``eep_contour`` method traces the target-age contour on the
    ``(initial_mass, EEP)`` surface: for each EEP step it interpolates in
    initial mass between tracks whose ages bracket the target.  This preserves
    the fast post-MS phases (e.g. the hook from IAMS through TAMS and the RGB)
    that a one-point-per-track crossing would connect with a straight line.

    Parameters
    ----------
    tracks : Track or Sequence[Track]
        EEP-resampled tracks sharing one composition.
    log_age : float
        Target ``log10(age / yr)``.
    columns : Sequence[str] | None, optional
        Columns to interpolate; defaults to the common columns of all tracks.
    age_key : str, optional
        Name of the age column.
    age_coordinate : {"log_age", "age"}, optional
        Coordinate used when interpolating the age contour.
    interpolation : {"pchip", "linear"}, optional
        Mass-interpolation scheme.  ``"pchip"`` (default) is a smooth,
        shape-preserving cubic Hermite interpolant; ``"linear"`` reproduces the
        piecewise-linear convention.
    eep_range : tuple[float, float] | None, optional
        Optional EEP interval to keep, e.g. ``(1, 808)`` for the pre-TPAGB
        coverage shared by MIST and PARSEC.
    method : {"eep_contour", "track"}, optional
        ``"eep_contour"`` (default) traces the contour along EEPs;
        ``"track"`` samples one point per track, useful for small test sets
        that do not share a dense EEP grid.

    Returns
    -------
    dict[str, np.ndarray]
        Isochrone columns including ``initial_mass``, ``age`` and ``log_age``.

    Raises
    ------
    ValueError
        If the age is invalid, the method or interpolation is unknown, or a
        track cannot be interpolated.
    KeyError
        If a requested column is missing from any track.
    """
    if age_coordinate not in ("log_age", "age"):
        raise ValueError("age_coordinate must be 'log_age' or 'age'")
    if interpolation not in ("pchip", "linear"):
        raise ValueError("interpolation must be 'pchip' or 'linear'")
    if method not in ("eep_contour", "track"):
        raise ValueError("method must be 'eep_contour' or 'track'")

    log_age = float(log_age)
    if not np.isfinite(log_age):
        raise ValueError("log_age must be finite")
    target_age = float(10.0**log_age)

    tracks_list = _as_tracks(tracks)
    if columns is None:
        common = set(tracks_list[0].columns)
        for track in tracks_list[1:]:
            common &= set(track.columns)
        column_keys = sorted(common)
    else:
        column_keys = list(dict.fromkeys(columns))

    missing: dict[str, list[float]] = {}
    for key in column_keys:
        absent = [
            track.initial_mass
            for track in tracks_list
            if key not in track.columns or age_key not in track.columns
        ]
        if absent:
            missing[key] = absent
    if missing:
        raise KeyError(f"columns missing in some tracks: {missing}")

    if method == "track":
        return _synthesize_track_crossing(
            tracks_list,
            target_age=target_age,
            log_age=log_age,
            column_keys=column_keys,
            age_key=age_key,
            age_coordinate=age_coordinate,
            interpolation=interpolation,
            eep_range=eep_range,
        )
    return _synthesize_eep_contour(
        tracks_list,
        target_age=target_age,
        log_age=log_age,
        column_keys=column_keys,
        age_key=age_key,
        age_coordinate=age_coordinate,
        interpolation=interpolation,
        eep_range=eep_range,
    )


def synthesize_isochrones(
    tracks: Track | Sequence[Track],
    log_ages: Sequence[float],
    **kwargs,
) -> list[dict[str, np.ndarray]]:
    """Convenience helper to synthesize several ages."""
    return [
        synthesize_isochrone(tracks, log_age=float(log_age), **kwargs)
        for log_age in log_ages
    ]
