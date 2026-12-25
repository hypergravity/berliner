"""Tests for MIST bolometric-correction jam products and loader."""

from __future__ import annotations

import tarfile
from pathlib import Path

import joblib
import numpy as np
import pytest

from berliner.data import mist_bc_jam_path
from berliner.observables.bc import (
    MISTBCInterpolator,
    load_mist_bc,
    save_mist_bc_jam,
)


def _mist_value(
    log_teff: float,
    log_g: float,
    feh: float,
    alpha_feh: float,
    av: float,
    filter_idx: int,
) -> float:
    return (
        (log_teff - 3.5)
        + 0.1 * log_g
        + 0.5 * feh
        + 0.3 * alpha_feh
        + 0.2 * av
        + 0.3 * filter_idx
    )


def _write_mist_file(
    path: Path,
    *,
    version: str,
    feh: float,
    afe: float,
    teff_nodes: np.ndarray,
    logg_nodes: np.ndarray,
    av_nodes: np.ndarray,
    filters: tuple[str, ...],
    rv: float = 3.1,
) -> None:
    log_teff_nodes = np.log10(teff_nodes)
    lines: list[str] = ["# synthetic MIST BC table"]
    if version == "2.5":
        lines.extend(
            [
                "#  filters spectra  num Av  num Rv version",
                (
                    f"#  {len(filters)} "
                    f"{teff_nodes.size * logg_nodes.size * av_nodes.size}"
                    f"  {av_nodes.size} 1 2"
                ),
                "# lgTef  logg  Fe_H a_Fe   Av   Rv "
                + " ".join(f"{name:>8}" for name in filters),
            ]
        )
    else:
        lines.extend(
            [
                "#  filters spectra  num Av  num Rv",
                (
                    f"#  {len(filters)} "
                    f"{teff_nodes.size * logg_nodes.size * av_nodes.size}"
                    f"  {av_nodes.size} 1"
                ),
                "#",
                "#  Teff logg [Fe/H]   Av    Rv "
                + " ".join(f"{name:>8}" for name in filters),
            ]
        )

    for teff, log_teff in zip(teff_nodes, log_teff_nodes):
        for log_g in logg_nodes:
            for av in av_nodes:
                values = [
                    _mist_value(log_teff, log_g, feh, afe, av, idx)
                    for idx in range(len(filters))
                ]
                if version == "2.5":
                    meta = [log_teff, log_g, feh, afe, av, rv]
                else:
                    meta = [teff, log_g, feh, av, rv]
                lines.append(" ".join(f"{v:.8g}" for v in meta + values))
    path.write_text("\n".join(lines) + "\n")


def _build_mist_tree(
    root: Path,
    version: str,
    *,
    filters: tuple[str, ...] = ("U", "V"),
) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    teff = np.array([4000.0, 5000.0, 6000.0])
    logg = np.array([2.0, 4.0])
    av = np.array([0.0, 0.5, 1.0])
    files: list[Path] = []
    if version == "2.5":
        for feh in (-0.5, 0.0):
            for afe in (0.0, 0.2):
                path = root / f"feh{feh:+.2f}_afe{afe:+.1f}.MIST"
                _write_mist_file(
                    path,
                    version=version,
                    feh=feh,
                    afe=afe,
                    teff_nodes=teff,
                    logg_nodes=logg,
                    av_nodes=av,
                    filters=filters,
                )
                files.append(path)
    else:
        for feh in (-0.5, 0.0):
            path = root / f"feh_{feh:+.2f}.MIST"
            _write_mist_file(
                path,
                version=version,
                feh=feh,
                afe=0.0,
                teff_nodes=teff,
                logg_nodes=logg,
                av_nodes=av,
                filters=filters,
            )
            files.append(path)
    return files


def _make_txz(files: list[Path], archive: Path) -> Path:
    with tarfile.open(archive, "w:xz") as tar:
        for path in files:
            tar.add(path, arcname=path.name)
    return archive


def test_mist_v25_directory_and_interpolation(tmp_path: Path) -> None:
    files = _build_mist_tree(tmp_path / "v25", "2.5")
    jam = tmp_path / "bc" / "LSST.npz"
    save_mist_bc_jam(
        tmp_path / "v25", jam, version="2.5", filter_set="LSST"
    )
    model = load_mist_bc("2.5", "LSST", path=jam)
    assert isinstance(model, MISTBCInterpolator)
    assert model.version == "2.5"
    assert model.filter_names == ("U", "V")
    assert model.feh.size == 2
    assert model.alpha_feh.size == 2
    log_teff = np.log10(5000.0)
    bc = model.bc(log_teff, 3.0, -0.25, 0.25, alpha_feh=0.1)
    assert bc.shape == (2,)
    expected = np.array(
        [_mist_value(log_teff, 3.0, -0.25, 0.1, 0.25, idx) for idx in range(2)]
    )
    np.testing.assert_allclose(bc, expected, atol=1.0e-6)

    # Broadcasting.
    log_teff_grid = np.log10(
        np.array([[4000.0, 5000.0], [6000.0, 4000.0]])
    )
    bc_grid = model.bc(log_teff_grid, 3.0, -0.25, 0.25, alpha_feh=0.1)
    assert bc_grid.shape == (2, 2, 2)

    # Filter subset.
    u_only = load_mist_bc("2.5", "LSST", path=jam, filters=["V"])
    assert u_only.filter_names == ("V",)
    np.testing.assert_allclose(
        u_only.bc(log_teff, 3.0, -0.25, 0.25, alpha_feh=0.1)[0],
        bc[1],
        atol=1.0e-6,
    )

    # Out-of-grid behaviour and argument validation.
    assert np.isnan(model.bc(log_teff, 3.0, 1.0, 0.0, alpha_feh=0.1)[0])
    strict = load_mist_bc("2.5", "LSST", path=jam, bounds_error=True)
    with pytest.raises(ValueError):
        strict.bc(log_teff, 3.0, 1.0, 0.0, alpha_feh=0.1)
    with pytest.raises(ValueError):
        model.bc(log_teff, 3.0, -0.25, 0.0, alpha_feh=0.1, rv=3.0)
    with pytest.raises(ValueError):
        model.bc(np.nan, 3.0, -0.25, 0.0, alpha_feh=0.1)
    with pytest.raises(ValueError):
        load_mist_bc("1.2", "LSST", path=jam)

    # joblib roundtrip.
    cache = tmp_path / "model.joblib"
    joblib.dump(model, cache)
    loaded = joblib.load(cache)
    np.testing.assert_allclose(
        loaded.bc(log_teff, 3.0, -0.25, 0.25, alpha_feh=0.1),
        bc,
    )
    assert len(files) == 4


def test_mist_v12_archive_and_alpha_validation(tmp_path: Path) -> None:
    files = _build_mist_tree(tmp_path / "v12", "1.2")
    archive = _make_txz(files, tmp_path / "V12TEST.txz")
    jam = tmp_path / "V12TEST.npz"
    # Infer version from file column layout and filter_set from archive stem.
    save_mist_bc_jam(archive, jam)
    model = load_mist_bc("1.2", "V12TEST", path=jam)
    assert model.version == "1.2"
    assert model.alpha_feh.size == 1
    assert model.alpha_feh[0] == 0.0

    log_teff = np.log10(5000.0)
    bc = model.bc(log_teff, 3.0, -0.25, 0.25)
    expected = np.array(
        [_mist_value(log_teff, 3.0, -0.25, 0.0, 0.25, idx) for idx in range(2)]
    )
    np.testing.assert_allclose(bc, expected, atol=1.0e-6)
    with pytest.raises(ValueError):
        model.bc(log_teff, 3.0, -0.25, 0.25, alpha_feh=0.1)
    with pytest.raises(ValueError):
        model.bc(log_teff, 3.0, -0.25, 0.25, rv=3.0)


def test_load_mist_bc_auto_build_from_raw_layout(tmp_path: Path) -> None:
    files = _build_mist_tree(tmp_path / "tmpfiles", "2.5")
    raw_dir = tmp_path / "raw" / "mist" / "v2.5" / "bc"
    raw_dir.mkdir(parents=True)
    _make_txz(files, raw_dir / "LSST.txz")
    model = load_mist_bc("2.5", "LSST", root=tmp_path, auto_build=True)
    expected_path = mist_bc_jam_path("2.5", "LSST", root=tmp_path)
    assert expected_path.is_file()
    assert model.filter_names == ("U", "V")
    with pytest.raises(FileNotFoundError):
        load_mist_bc("2.5", "MISSING", root=tmp_path)
