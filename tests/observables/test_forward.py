"""Tests for the single-star forward-model facade."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from berliner.data import mist_bc_jam_path
from berliner.isochrones import Track, TrackSet
from berliner.observables import (
    DEFAULT_MBOL_SUN,
    PhotometricSystem,
    forward_star,
    load_photometric_system,
)


def _mist_bc(
    log_teff: float,
    log_g: float,
    feh: float,
    afe: float,
    av: float,
    filter_idx: int,
) -> float:
    return (
        0.2 * (log_teff - 3.8)
        + 0.05 * (log_g - 4.0)
        - 0.1 * feh
        + 0.1 * afe
        - 0.1 * av
        + 0.5 * filter_idx
    )


def _make_system(root: Path) -> PhotometricSystem:
    path = mist_bc_jam_path("2.5", "TEST", root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    log_teff = np.array([3.5, 4.0])
    log_g = np.array([2.0, 4.5])
    feh = np.array([-0.5, 0.0])
    afe = np.array([0.0, 0.2])
    av = np.array([0.0, 1.0])
    rv = np.array([3.1])
    lt = log_teff[:, None, None, None, None, None]
    lg = log_g[None, :, None, None, None, None]
    fh = feh[None, None, :, None, None, None]
    af = afe[None, None, None, :, None, None]
    avv = av[None, None, None, None, :, None]
    base = 0.2 * (lt - 3.8) + 0.05 * (lg - 4.0) - 0.1 * fh + 0.1 * af - 0.1 * avv
    values = np.stack([base, base + 0.5], axis=-1).astype(np.float32)
    np.savez_compressed(
        path,
        schema_version=np.int64(1),
        source=np.array("mist"),
        version=np.array("2.5"),
        filter_set=np.array("TEST"),
        filter_names=np.array(["g", "r"]),
        log_teff=log_teff,
        log_g=log_g,
        feh=feh,
        afe=afe,
        av=av,
        rv=rv,
        values=values,
    )
    return load_photometric_system("TEST", source="mist", version="2.5", root=root)


def _make_tracks(meta: dict[str, object] | None = None) -> TrackSet:
    eep = np.arange(1.0, 9.0)
    tracks: list[Track] = []
    for mass in (0.5, 1.0, 2.0):
        log_m = np.log10(mass)
        tracks.append(
            Track(
                initial_mass=mass,
                columns={
                    "eep": eep,
                    "age": 10.0 ** (6.0 + 0.5 * eep - log_m),
                    "log_teff": 3.9 - 0.05 * eep + 0.1 * log_m,
                    "log_g": 4.5 - 0.2 * eep - 0.1 * log_m,
                    "log_l": 0.5 * eep + 2.0 * log_m,
                },
            )
        )
    if meta is None:
        meta = {"feh": 0.0, "afe": 0.0}
    return TrackSet(tracks=tuple(tracks), meta=meta)


def test_forward_star_scalar_exact_mass(tmp_path: Path) -> None:
    system = _make_system(tmp_path)
    tracks = _make_tracks()
    target_age = 10.0 ** (6.0 + 0.5 * 4.0)

    obs = forward_star(
        age=target_age,
        initial_mass=1.0,
        metallicity=0.0,
        tracks=tracks,
        photometry=system,
    )
    assert obs.eep.shape == ()
    assert np.isclose(float(obs.eep), 4.0)
    assert np.isclose(float(obs.log_teff), 3.7)
    assert np.isclose(float(obs.log_g), 3.7)
    assert np.isclose(float(obs.log_l), 2.0)
    assert np.isclose(float(obs.teff), 10.0**3.7)
    assert obs.magnitudes.keys() == {"g", "r"}
    assert obs.apparent_magnitudes is None

    expected_mbol = DEFAULT_MBOL_SUN - 2.5 * 2.0
    assert np.isclose(float(obs.photometry.m_bol), expected_mbol)
    for idx, band in enumerate(("g", "r")):
        expected_bc = _mist_bc(3.7, 3.7, 0.0, 0.0, 0.0, idx)
        assert np.isclose(float(obs.photometry.bc[idx]), expected_bc, atol=1e-6)
        assert np.isclose(
            float(obs.magnitudes[band]),
            expected_mbol - expected_bc,
            atol=1e-6,
        )

    repeat = forward_star(
        age=target_age,
        initial_mass=1.0,
        metallicity=0.0,
        tracks=tracks,
        photometry=system,
    )
    assert float(repeat.eep) == float(obs.eep)
    assert float(repeat.magnitudes["g"]) == float(obs.magnitudes["g"])


def test_forward_star_mass_interpolation_uses_log_mass(tmp_path: Path) -> None:
    system = _make_system(tmp_path)
    tracks = _make_tracks()
    mass = np.sqrt(2.0)
    log_m = float(np.log10(mass))

    age_low = 10.0 ** (6.0 + 0.5 * 5.0)
    age_high = 10.0 ** (6.0 + 0.5 * 5.0 - np.log10(2.0))
    target_age = 0.5 * (age_low + age_high)

    obs = forward_star(
        age=target_age,
        initial_mass=mass,
        metallicity=0.0,
        tracks=tracks,
        photometry=system,
    )
    assert np.isclose(float(obs.eep), 5.0)
    assert np.isclose(float(obs.log_teff), 3.9 - 0.25 + 0.1 * log_m)
    assert np.isclose(float(obs.log_g), 4.5 - 1.0 - 0.1 * log_m)
    assert np.isclose(float(obs.log_l), 2.5 + 2.0 * log_m)


def test_forward_star_batch_broadcast_and_distance(tmp_path: Path) -> None:
    system = _make_system(tmp_path)
    tracks = _make_tracks()
    ages = 10.0 ** np.array([[7.5], [8.5]])
    masses = np.array([[1.0, 1.5, 2.0]])
    av = np.array([[0.0], [0.5]])

    obs = forward_star(
        ages,
        masses,
        0.0,
        tracks=tracks,
        photometry=system,
        bands=["r"],
        av=av,
        distance_pc=100.0,
    )
    assert obs.eep.shape == (2, 3)
    assert obs.teff.shape == (2, 3)
    assert obs.alpha_feh.shape == (2, 3)
    assert tuple(obs.magnitudes) == ("r",)
    assert obs.apparent_magnitudes is not None
    assert obs.magnitudes["r"].shape == (2, 3)
    assert obs.apparent_magnitudes["r"].shape == (2, 3)
    assert obs.photometry.bc.shape == (2, 3, 1)
    np.testing.assert_allclose(obs.photometry.distance_modulus, 5.0)
    np.testing.assert_allclose(obs.apparent_magnitudes["r"], obs.magnitudes["r"] + 5.0)

    scalar = forward_star(
        float(ages[1, 0]),
        float(masses[0, 1]),
        0.0,
        tracks=tracks,
        photometry=system,
        bands=["r"],
        av=float(av[1, 0]),
        distance_pc=100.0,
    )
    assert np.isclose(float(obs.eep[1, 1]), float(scalar.eep))
    assert np.isclose(
        float(obs.magnitudes["r"][1, 1]),
        float(scalar.magnitudes["r"]),
    )


def test_forward_star_composition_metadata_and_alpha(tmp_path: Path) -> None:
    system = _make_system(tmp_path)
    tracks = _make_tracks(meta={"feh": 0.0, "afe": 0.2, "z": 0.02})
    target_age = 10.0 ** (6.0 + 0.5 * 4.0)

    obs = forward_star(
        target_age,
        1.0,
        0.0,
        tracks=tracks,
        photometry=system,
    )
    assert np.isclose(float(obs.alpha_feh), 0.2)
    for idx in range(2):
        expected_bc = _mist_bc(3.7, 3.7, 0.0, 0.2, 0.0, idx)
        assert np.isclose(float(obs.photometry.bc[idx]), expected_bc, atol=1e-6)

    by_z = forward_star(
        target_age,
        1.0,
        0.02,
        metallicity_kind="z",
        tracks=tracks,
        photometry=system,
    )
    np.testing.assert_allclose(by_z.photometry.bc, obs.photometry.bc)

    with pytest.raises(ValueError, match="metallicity"):
        forward_star(
            target_age,
            1.0,
            0.2,
            tracks=tracks,
            photometry=system,
        )
    with pytest.raises(ValueError, match="alpha_feh"):
        forward_star(
            target_age,
            1.0,
            0.0,
            tracks=tracks,
            photometry=system,
            alpha_feh=0.0,
        )

    no_meta = _make_tracks(meta={})
    free = forward_star(
        target_age,
        1.0,
        0.0,
        tracks=no_meta,
        photometry=system,
        alpha_feh=0.1,
    )
    assert np.isclose(float(free.alpha_feh), 0.1)
    assert np.isfinite(float(free.magnitudes["g"]))


def test_forward_star_bounds_warn_and_fill_nan(tmp_path: Path) -> None:
    system = _make_system(tmp_path)
    tracks = _make_tracks()
    target_age = 10.0 ** (6.0 + 0.5 * 4.0)

    with pytest.warns(UserWarning, match="initial_mass"):
        mass_oor = forward_star(
            1.0,
            5.0,
            0.0,
            tracks=tracks,
            photometry=system,
        )
    assert np.isnan(float(mass_oor.eep))
    assert np.isnan(float(mass_oor.magnitudes["g"]))
    assert np.isnan(float(mass_oor.photometry.m_bol))

    with pytest.warns(UserWarning, match="ages"):
        age_oor = forward_star(
            1.0,
            1.0,
            0.0,
            tracks=tracks,
            photometry=system,
        )
    assert np.isnan(float(age_oor.eep))
    assert np.isnan(float(age_oor.magnitudes["g"]))

    with pytest.raises(ValueError, match="initial_mass"):
        forward_star(
            target_age,
            5.0,
            0.0,
            tracks=tracks,
            photometry=system,
            bounds_error=True,
        )
    with pytest.raises(ValueError, match="outside"):
        forward_star(
            1.0,
            1.0,
            0.0,
            tracks=tracks,
            photometry=system,
            bounds_error=True,
        )


def test_forward_star_partial_track_coverage(tmp_path: Path) -> None:
    system = _make_system(tmp_path)
    eep_long = np.arange(1.0, 9.0)
    eep_short = np.arange(1.0, 5.0)
    tracks = TrackSet(
        tracks=(
            Track(
                initial_mass=1.0,
                columns={
                    "eep": eep_long,
                    "age": 10.0 ** (6.0 + 0.5 * eep_long),
                    "log_teff": 3.9 - 0.05 * eep_long,
                    "log_g": 4.5 - 0.2 * eep_long,
                    "log_l": 0.5 * eep_long,
                },
            ),
            Track(
                initial_mass=2.0,
                columns={
                    "eep": eep_short,
                    "age": 10.0 ** (6.0 + 0.5 * eep_short - np.log10(2.0)),
                    "log_teff": 3.9 - 0.05 * eep_short + 0.1 * np.log10(2.0),
                    "log_g": 4.5 - 0.2 * eep_short - 0.1 * np.log10(2.0),
                    "log_l": 0.5 * eep_short + 2.0 * np.log10(2.0),
                },
            ),
        ),
        meta={"feh": 0.0, "afe": 0.0},
    )
    mass = np.sqrt(2.0)
    weight = 0.5
    age_eep3 = (1.0 - weight) * 10.0 ** (6.0 + 1.5) + weight * 10.0 ** (
        6.0 + 1.5 - np.log10(2.0)
    )
    obs = forward_star(
        age_eep3,
        mass,
        0.0,
        tracks=tracks,
        photometry=system,
    )
    assert np.isclose(float(obs.eep), 3.0)

    age_eep6 = (1.0 - weight) * 10.0 ** (6.0 + 3.0) + weight * 10.0 ** (
        6.0 + 3.0 - np.log10(2.0)
    )
    with pytest.warns(UserWarning, match="ages"):
        out_of_range = forward_star(
            age_eep6,
            mass,
            0.0,
            tracks=tracks,
            photometry=system,
        )
    assert np.isnan(float(out_of_range.eep))


def test_forward_star_invalid_inputs_and_missing_columns(tmp_path: Path) -> None:
    system = _make_system(tmp_path)
    tracks = _make_tracks()
    age = 10.0 ** (6.0 + 0.5 * 4.0)

    with pytest.raises(ValueError, match="age"):
        forward_star(0.0, 1.0, 0.0, tracks=tracks, photometry=system)
    with pytest.raises(ValueError, match="initial_mass"):
        forward_star(age, -1.0, 0.0, tracks=tracks, photometry=system)
    with pytest.raises(ValueError, match="av"):
        forward_star(age, 1.0, 0.0, tracks=tracks, photometry=system, av=-0.1)
    with pytest.raises(ValueError, match="rv"):
        forward_star(age, 1.0, 0.0, tracks=tracks, photometry=system, rv=0.0)
    with pytest.raises(ValueError, match="positive"):
        forward_star(
            age,
            1.0,
            0.0,
            metallicity_kind="z",
            tracks=tracks,
            photometry=system,
        )
    with pytest.raises(ValueError, match="eep_range"):
        forward_star(
            age,
            1.0,
            0.0,
            tracks=tracks,
            photometry=system,
            eep_range=(8.0, 2.0),
        )

    broken = TrackSet(
        tracks=(
            Track(
                initial_mass=1.0,
                columns={
                    "eep": np.array([1.0, 2.0]),
                    "age": np.array([1.0e6, 1.0e9]),
                    "log_teff": np.array([3.8, 3.7]),
                    "log_g": np.array([4.5, 4.0]),
                },
            ),
        )
    )
    with pytest.raises(KeyError, match="log_l"):
        forward_star(age, 1.0, 0.0, tracks=broken, photometry=system)
