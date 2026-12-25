"""Tests for photometric-system metadata and synthetic magnitudes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from berliner.data import mist_bc_jam_path, ybc_jam_path
from berliner.observables import (
    DEFAULT_MBOL_SUN,
    DEFAULT_Z_SUN,
    PhotometricSystem,
    bolometric_magnitude,
    distance_modulus,
    list_bands,
    load_photometric_system,
    photometry,
)


def _mist_bc(
    log_teff: float,
    log_g: float,
    feh: float,
    alpha_feh: float,
    av: float,
    filter_idx: int,
) -> float:
    return (
        0.5 * (log_teff - 3.8)
        + 0.1 * (log_g - 4.0)
        - 0.2 * feh
        + 0.3 * alpha_feh
        - 0.15 * av
        + 0.4 * filter_idx
    )


def _write_mist_jam(root: Path) -> None:
    path = mist_bc_jam_path("2.5", "TEST", root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    log_teff = np.array([3.6, 3.8, 4.0])
    log_g = np.array([2.0, 4.0, 6.0])
    feh = np.array([-0.5, 0.0, 0.5])
    alpha_feh = np.array([0.0, 0.2])
    av = np.array([0.0, 1.0])
    rv = np.array([3.1])
    log_teff_grid = log_teff[:, None, None, None, None, None]
    log_g_grid = log_g[None, :, None, None, None, None]
    feh_grid = feh[None, None, :, None, None, None]
    alpha_feh_grid = alpha_feh[None, None, None, :, None, None]
    av_grid = av[None, None, None, None, :, None]
    base = (
        0.5 * (log_teff_grid - 3.8)
        + 0.1 * (log_g_grid - 4.0)
        - 0.2 * feh_grid
        + 0.3 * alpha_feh_grid
        - 0.15 * av_grid
    )
    values = np.stack([base, base + 0.4], axis=-1).astype(np.float32)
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
        alpha_feh=alpha_feh,
        av=av,
        rv=rv,
        values=values,
    )


def _ybc_bc(
    log_teff: float,
    log_g: float,
    z: float,
    av: float,
    filter_idx: int,
) -> float:
    return (
        0.4 * (log_teff - 3.7)
        + 0.1 * (log_g - 4.2)
        - 0.15 * av
        + 10.0 * np.log10(z)
        + 0.3 * filter_idx
    )


def _write_ybc_jam(root: Path) -> None:
    path = ybc_jam_path("CSST", release="20211014", root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    teff = np.array([3.6, 3.7, 3.8])
    logg = np.array([4.0, 4.5])
    av_nodes = np.array([0.0, 1.0])
    filters = ("g", "r")
    z_nodes = (0.01, 0.02)

    value_parts: list[np.ndarray] = []
    table_meta: list[dict[str, object]] = []
    teff_offsets = [0]
    grid_offsets = [0]
    row_offsets = [0]
    shape_teff: list[int] = []
    shape_grid: list[int] = []

    for patch_id, z in enumerate(z_nodes):
        log_teff_grid = teff[:, None, None, None]
        log_g_grid = logg[None, :, None, None]
        av_grid = av_nodes[None, None, :, None]
        band_index = np.arange(len(filters), dtype=float)[None, None, None, :]
        values = (
            0.4 * (log_teff_grid - 3.7)
            + 0.1 * (log_g_grid - 4.2)
            - 0.15 * av_grid
            + 10.0 * np.log10(z)
            + 0.3 * band_index
            + np.zeros_like(log_teff_grid)
        )
        value_parts.append(values.reshape(-1, av_nodes.size, len(filters)))
        table_meta.append(
            {
                "patch_id": patch_id,
                "block_id": 0,
                "label": 0,
                "filename": f"p{patch_id}.fits",
                "tstep": 0.01,
                "gstep": 0.1,
                "params": [z, 0.0, 0.0],
                "second_axis": "logg",
            }
        )
        teff_offsets.append(teff_offsets[-1] + teff.size)
        grid_offsets.append(grid_offsets[-1] + logg.size)
        row_offsets.append(row_offsets[-1] + teff.size * logg.size)
        shape_teff.append(teff.size)
        shape_grid.append(logg.size)

    values = np.concatenate(value_parts, axis=0).astype(np.float32)
    np.savez_compressed(
        path,
        schema_version=np.int64(1),
        source=np.array("ybc"),
        release=np.array("20211014"),
        filter_set=np.array("CSST"),
        list_name=np.array("test.list"),
        filter_names=np.array(filters),
        av_nodes=av_nodes,
        mbol_sun=np.float64(4.74),
        lum_sun=np.float64(3.828e33),
        header_version=np.array("test"),
        table_meta=np.array(json.dumps(table_meta)),
        axis_teff=np.concatenate([teff, teff]).astype(np.float32),
        axis_teff_offsets=np.array(teff_offsets, dtype=np.int64),
        axis_grid=np.concatenate([logg, logg]).astype(np.float32),
        axis_grid_offsets=np.array(grid_offsets, dtype=np.int64),
        shape_teff=np.array(shape_teff, dtype=np.int32),
        shape_grid=np.array(shape_grid, dtype=np.int32),
        row_offsets=np.array(row_offsets, dtype=np.int64),
        values=values,
    )


def test_mist_photometric_system_metadata_and_bc(tmp_path: Path) -> None:
    _write_mist_jam(tmp_path)
    assert list_bands("TEST", source="mist", version="2.5", root=tmp_path) == (
        "g",
        "r",
    )
    system = load_photometric_system(
        "TEST", source="mist", version="2.5", root=tmp_path
    )
    assert isinstance(system, PhotometricSystem)
    assert system.name == "TEST"
    assert system.source == "mist"
    assert system.filter_set == "TEST"
    assert system.bands == ("g", "r")
    assert system.version == "2.5"
    assert system.mbol_sun == DEFAULT_MBOL_SUN
    assert system.n_bands == 2

    log_teff = np.log10(5000.0)
    log_g = 3.0
    feh = -0.25
    alpha_feh = 0.1
    av = 0.5
    bc = system.bolometric_corrections(
        log_teff, log_g, feh, av=av, alpha_feh=alpha_feh
    )
    expected = np.array(
        [
            _mist_bc(log_teff, log_g, feh, alpha_feh, av, idx)
            for idx in range(2)
        ]
    )
    assert bc.shape == (2,)
    np.testing.assert_allclose(bc, expected, atol=1e-6)

    selected = system.bolometric_corrections(
        log_teff, log_g, feh, av=av, alpha_feh=alpha_feh, bands=["r"]
    )
    assert selected.shape == (1,)
    np.testing.assert_allclose(selected, expected[1:2], atol=1e-6)

    reordered = system.bolometric_corrections(
        log_teff, log_g, feh, av=av, alpha_feh=alpha_feh, bands=["r", "g"]
    )
    np.testing.assert_allclose(reordered, expected[::-1], atol=1e-6)

    grid = system.bolometric_corrections(
        np.log10(np.array([[4000.0, 5000.0], [6000.0, 4000.0]])),
        log_g,
        feh,
        av=av,
        alpha_feh=alpha_feh,
    )
    assert grid.shape == (2, 2, 2)

    converted = system.bolometric_corrections(
        log_teff,
        log_g,
        DEFAULT_Z_SUN * 10.0**feh,
        metallicity_kind="z",
        av=av,
        alpha_feh=alpha_feh,
    )
    np.testing.assert_allclose(converted, expected, atol=1e-6)

    subset = load_photometric_system(
        "TEST", source="mist", version="2.5", root=tmp_path, bands=["r"]
    )
    assert subset.bands == ("r",)
    np.testing.assert_allclose(
        subset.bolometric_corrections(
            log_teff, log_g, feh, av=av, alpha_feh=alpha_feh
        )[0],
        expected[1],
        atol=1e-6,
    )

    with pytest.raises(ValueError, match="unknown band"):
        system.bolometric_corrections(
            log_teff, log_g, feh, av=av, alpha_feh=alpha_feh, bands=["missing"]
        )
    with pytest.raises(ValueError, match="metallicity_kind"):
        system.bolometric_corrections(
            log_teff, log_g, feh, metallicity_kind="metal"
        )
    with pytest.raises(ValueError, match="positive"):
        system.bolometric_corrections(
            log_teff, log_g, 0.0, metallicity_kind="z"
        )
    with pytest.raises(ValueError, match="version"):
        load_photometric_system("TEST", source="mist", root=tmp_path)
    with pytest.raises(ValueError, match="source"):
        load_photometric_system("TEST", source="bad", root=tmp_path)
    with pytest.raises(FileNotFoundError):
        list_bands("MISSING", source="mist", version="2.5", root=tmp_path)


def test_ybc_photometric_system_and_photometry(tmp_path: Path) -> None:
    _write_ybc_jam(tmp_path)
    system = load_photometric_system(
        "CSST", source="ybc", root=tmp_path, mode="phoenix_only"
    )
    assert system.source == "ybc"
    assert system.release == "20211014"
    assert system.bands == ("g", "r")
    assert system.mbol_sun == pytest.approx(4.74)

    log_teff = np.log10(5000.0)
    log_g = 4.2
    z = 0.015
    av = 0.5
    bc = system.bolometric_corrections(
        log_teff, log_g, z, metallicity_kind="z", av=av
    )
    expected_bc = np.array(
        [_ybc_bc(log_teff, log_g, z, av, idx) for idx in range(2)]
    )
    np.testing.assert_allclose(bc, expected_bc, atol=1e-5)

    feh_bc = system.bolometric_corrections(
        log_teff, log_g, 0.0, metallicity_kind="feh", av=av
    )
    z_bc = system.bolometric_corrections(
        log_teff,
        log_g,
        DEFAULT_Z_SUN,
        metallicity_kind="z",
        av=av,
    )
    np.testing.assert_allclose(feh_bc, z_bc, atol=1e-6)

    log_l = 0.0
    result = photometry(
        log_teff,
        log_g,
        log_l,
        z,
        system=system,
        metallicity_kind="z",
        av=av,
        distance_pc=100.0,
    )
    assert result.bands == ("g", "r")
    assert np.isclose(float(result.m_bol), DEFAULT_MBOL_SUN)
    expected_abs = DEFAULT_MBOL_SUN - expected_bc
    for idx, band in enumerate(result.bands):
        assert np.isclose(
            float(result.absolute_magnitudes[band]), expected_abs[idx], atol=1e-5
        )
        assert np.isclose(
            float(result.apparent_magnitudes[band]),
            expected_abs[idx] + 5.0,
            atol=1e-5,
        )
    assert np.isclose(float(result.distance_modulus), 5.0)
    assert result.bc.shape == (2,)

    no_distance = photometry(
        log_teff,
        log_g,
        log_l,
        z,
        system=system,
        metallicity_kind="z",
        bands=["r"],
    )
    assert no_distance.apparent_magnitudes is None
    assert no_distance.distance_modulus is None
    assert tuple(no_distance.absolute_magnitudes) == ("r",)

    log_teff_grid = np.log10(np.array([[4500.0], [5500.0]]))
    log_l_grid = np.array([[0.0, 0.5, 1.0]])
    batched = photometry(
        log_teff_grid,
        log_g,
        log_l_grid,
        z,
        system=system,
        metallicity_kind="z",
        av=av,
    )
    assert batched.absolute_magnitudes["g"].shape == (2, 3)
    assert batched.m_bol.shape == (2, 3)

    with pytest.raises(ValueError, match="alpha"):
        system.bolometric_corrections(
            log_teff, log_g, z, metallicity_kind="z", alpha_feh=0.1
        )
    with pytest.raises(ValueError, match="Rv"):
        system.bolometric_corrections(
            log_teff, log_g, z, metallicity_kind="z", rv=3.0
        )
    with pytest.raises(ValueError, match="distance_pc"):
        photometry(
            log_teff,
            log_g,
            log_l,
            z,
            system=system,
            metallicity_kind="z",
            distance_pc=0.0,
        )
    with pytest.raises(ValueError, match="log_teff"):
        photometry(
            np.nan, log_g, log_l, z, system=system, metallicity_kind="z"
        )


def test_magnitude_helpers_and_system_validation(tmp_path: Path) -> None:
    np.testing.assert_allclose(bolometric_magnitude(np.array([0.0, 1.0])), [4.74, 2.24])
    np.testing.assert_allclose(distance_modulus(np.array([10.0, 100.0])), [0.0, 5.0])
    with pytest.raises(ValueError):
        bolometric_magnitude(0.0, mbol_sun=np.nan)
    with pytest.raises(ValueError):
        distance_modulus(0.0)
    with pytest.raises(ValueError):
        distance_modulus(-10.0)

    _write_mist_jam(tmp_path)
    system = load_photometric_system(
        "TEST", source="mist", version="2.5", root=tmp_path
    )
    with pytest.raises(ValueError, match="unknown bands"):
        PhotometricSystem(
            name="bad",
            source="mist",
            filter_set="TEST",
            bands=("missing",),
            bc=system.bc,
        )
    with pytest.raises(ValueError, match="duplicates"):
        PhotometricSystem(
            name="bad",
            source="mist",
            filter_set="TEST",
            bands=("g", "g"),
            bc=system.bc,
        )
    with pytest.raises(ValueError, match="source"):
        PhotometricSystem(
            name="bad",
            source="bad",
            filter_set="TEST",
            bands=("g",),
            bc=system.bc,
        )
