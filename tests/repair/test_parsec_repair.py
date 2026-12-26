import io
import json
import tarfile
import zipfile
from dataclasses import replace

import numpy as np
import pytest

from berliner.coordinates.eep import PARSEC_V20_SPEC
from berliner.isochrones import load_parsec_tracks
from berliner.repair import (
    ParsecHBGrid,
    ParsecRepairError,
    RepairReport,
    build_parsec_rosenfield2016_native_grid,
    compare_parsec_isochrone,
    inspect_parsec_grid,
    load_parsec_grid_npz,
    parse_parsec_cmd_isochrone,
    repair_parsec_grid,
    repair_parsec_rosenfield2016_grid,
    repair_parsec_track,
    write_parsec_grid_npz,
)

SYNTHETIC_SPEC = replace(
    PARSEC_V20_SPEC,
    name="synthetic_parsec",
    anchors={
        "PreMS": 1,
        "ZAMS": 3,
        "IAMS": 4,
        "TAMS": 5,
        "RGBTip": 6,
        "ZACHeB": 8,
        "TACHeB": 9,
        "TPAGB": 10,
    },
    hb_local_anchors={"ZACHeB": 1, "TACHeB": 2, "TPAGB": 3},
    hb_global_offset=7,
)


def _synth_tab(n: int = 100, initial_mass: float = 1.0) -> dict[str, np.ndarray]:
    t = np.linspace(0.0, 1.0, n)
    xh1 = np.where(
        t < 0.1,
        0.71,
        np.clip(0.71 * (1.0 - (t - 0.1) / 0.35), 0.0, 0.71),
    )
    xh1 = np.where(t >= 0.45, 0.0, xh1)
    log_tc = np.where(
        t < 0.1,
        5.5 + 1.7 * (t / 0.1),
        7.2 + 0.6 * ((t - 0.1) / 0.9),
    )
    xhe4 = np.clip(0.27 + 0.71 * t, 0.27, 0.98)
    log_l = np.where(
        t < 0.45,
        -1.0 + 3.0 * t,
        0.35 + 3.0 * (t - 0.45) / 0.55,
    )
    return {
        "MASS": initial_mass * (1.0 - 0.1 * t),
        "AGE": np.geomspace(1.0e5, 1.0e10, n),
        "LOG_L": log_l,
        "LOG_TE": 3.8 - 0.2 * t,
        "LOG_TC": log_tc,
        "LOG_RHC": np.linspace(0.0, 5.0, n),
        "XH1_CEN": xh1,
        "XHE4_CEN": xhe4,
        "RSTAR": 6.957e10 * initial_mass**0.8 * (1.0 + 0.5 * t),
        "QHEL": 0.01 * t,
        "QCAROX": np.zeros(n),
        "DTIME": np.ones(n),
    }


def _synth_hb(n: int = 40, mass: float = 0.9) -> dict[str, np.ndarray]:
    t = np.linspace(0.0, 1.0, n)
    xhe4 = np.clip(0.98 - 1.5 * t, 0.0, 0.98)
    return {
        "MASS": np.full(n, mass),
        "AGE": np.linspace(1.0e7, 2.0e8, n),
        "LOG_L": np.linspace(1.0, 1.5, n),
        "LOG_TE": np.linspace(3.6, 3.5, n),
        "LOG_TC": np.linspace(7.5, 7.8, n),
        "LOG_RHC": np.linspace(1.0, 3.0, n),
        "XH1_CEN": np.zeros(n),
        "XHE4_CEN": xhe4,
        "RSTAR": np.full(n, 6.957e10),
        "QHEL": 0.5 * (1.0 - t),
        "QCAROX": 0.4 * np.clip((t - 0.65) / 0.35, 0.0, 1.0),
        "DTIME": np.ones(n),
    }


def _write_parsec_table(path, columns: dict[str, np.ndarray]) -> None:
    names = list(columns)
    data = np.column_stack([columns[name] for name in names])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, data, header=" ".join(names), comments="")


def test_repair_report_summary_and_json(tmp_path):
    report = RepairReport(operation="test", version="2.0", source=tmp_path)
    report.add_issue("warning", "TEST_CODE", "example", value=1)
    report.add_issue("info", "TEST_INFO", "example info")
    summary = report.summary()
    assert summary["n_issues"] == 2
    assert summary["severities"] == {"info": 1, "warning": 1, "error": 0}
    output = report.write_json(tmp_path / "report.json")
    data = json.loads(output.read_text())
    assert data["operation"] == "test"
    assert data["issues"][0]["code"] == "TEST_CODE"


def test_inspect_parsec_grid_extracted_and_nested_zip(tmp_path):
    root = tmp_path / "grid"
    for rotation, mass in ((0.0, 0.8), (0.3, 1.3)):
        rot_dir = root / f"VAR_ROT{rotation:.2f}_SH_Z0.014_Y0.273"
        rot_dir.mkdir(parents=True)
        table = (
            rot_dir
            / f"Z0.014Y0.273O_IN{rotation:.2f}OUTA1.74_F74_M{mass:.2f}.TAB"
        )
        table.write_text("")
    hb_file = (
        root
        / "VAR_ROT0.00_SH_Z0.014_Y0.273"
        / "Z0.014Y0.273O_IN0.00OUTA1.74_F74_M.90.TAB.HB"
    )
    hb_file.write_text("")

    coverage = inspect_parsec_grid(root)
    assert coverage.format_version == "v2.0"
    assert coverage.metallicity == 0.014
    assert coverage.helium == 0.273
    assert coverage.rotation_values == (0.0, 0.3)
    assert coverage.rotations[0].has_hb
    assert coverage.rotations[0].initial_mass_range == (0.8, 0.8)
    assert coverage.initial_mass_range == (0.8, 1.3)

    outer = tmp_path / "ALL_ROT_Z0.014_Y0.273.zip"
    inner = tmp_path / "VAR_ROT0.00_SH_Z0.014_Y0.273.zip"
    with zipfile.ZipFile(inner, "w") as archive:
        archive.writestr("Z0.014Y0.273O_IN0.00OUTA1.74_F74_M0.80.TAB", "")
    with zipfile.ZipFile(outer, "w") as archive:
        archive.write(inner, inner.name)
    nested = inspect_parsec_grid(outer)
    assert nested.rotation_values == (0.0,)
    assert nested.rotations[0].n_tracks == 1


def test_parsec_hb_grid_clamp_and_bounds():
    hb_tracks = {
        "Z0.014Y0.273O_IN0.00OUTA1.74_F74_M.90.TAB.HB": _synth_hb(mass=0.9),
        "Z0.014Y0.273O_IN0.00OUTA1.74_F74_M1.00.TAB.HB": _synth_hb(mass=1.0),
    }
    grid = ParsecHBGrid(hb_tracks, spec=SYNTHETIC_SPEC)
    report = RepairReport(operation="hb_test")
    clamped = grid.clamp_mass(1.02, report=report, initial_mass=1.0)
    assert clamped == 1.0
    assert report.issues[0].code == "HB_MASS_CLAMPED"
    with pytest.raises(ParsecRepairError):
        grid.clamp_mass(1.2)


def test_repair_parsec_track_stitches_tab_and_hb():
    hb_tracks = {
        "Z0.014Y0.273O_IN0.00OUTA1.74_F74_M.90.TAB.HB": _synth_hb(mass=0.9),
        "Z0.014Y0.273O_IN0.00OUTA1.74_F74_M1.00.TAB.HB": _synth_hb(mass=1.0),
    }
    hb_grid = ParsecHBGrid(hb_tracks, spec=SYNTHETIC_SPEC)
    result = repair_parsec_track(
        _synth_tab(),
        hb_grid,
        spec=SYNTHETIC_SPEC,
        initial_mass=1.0,
        rotation=0.0,
    )
    assert result.route == "stitched_hb"
    assert np.array_equal(result.columns["eep"], np.arange(1.0, 11.0))
    assert result.m_trgb == pytest.approx(0.9)
    assert result.hb_interp_mass == pytest.approx(0.9)
    assert result.hb_age_offset == pytest.approx(1.0e10 - 1.0e7)
    assert all(issue.severity != "error" for issue in result.issues)


def test_repair_parsec_grid_writes_fits_and_report(tmp_path):
    grid_dir = tmp_path / "grid"
    rot_dir = grid_dir / "VAR_ROT0.00_SH_Z0.014_Y0.273"
    rot_dir.mkdir(parents=True)
    _write_parsec_table(
        rot_dir / "Z0.014Y0.273O_IN0.00OUTA1.74_F74_M1.00.TAB",
        _synth_tab(),
    )
    _write_parsec_table(
        rot_dir / "Z0.014Y0.273O_IN0.00OUTA1.74_F74_M.90.TAB.HB",
        _synth_hb(mass=0.9),
    )
    _write_parsec_table(
        rot_dir / "Z0.014Y0.273O_IN0.00OUTA1.74_F74_M1.00.TAB.HB",
        _synth_hb(mass=1.0),
    )
    _write_parsec_table(
        rot_dir / "Z0.014Y0.273O_IN0.00OUTA1.74_F74_M0.20.TAB",
        {"MASS": np.linspace(0.2, 0.1, 20), "AGE": np.linspace(1.0, 2.0, 20)},
    )
    out_dir = tmp_path / "out"
    result = repair_parsec_grid(
        grid_dir,
        out_dir=out_dir,
        spec=SYNTHETIC_SPEC,
        interpolation="linear",
    )
    assert result.coverage.metallicity == 0.014
    assert len(result.rotations) == 1
    rotation_result = result.rotations[0]
    assert rotation_result.details["n_eep_tracks"] == 1
    assert rotation_result.details["n_vlms_tracks"] == 1
    assert rotation_result.details["route_counts"]["stitched_hb"] == 1
    assert rotation_result.fits_path is not None
    assert rotation_result.vlms_fits_path is not None
    assert result.report.summary()["severities"]["error"] == 0
    assert (out_dir / "repair_report.json").is_file()
    tracks = load_parsec_tracks(rotation_result.fits_path)
    assert len(tracks) == 1
    assert len(tracks[0]["eep"]) == 10

    npz_path = write_parsec_grid_npz(result, out_dir / "Z0.014_Y0.273.npz")
    archive = load_parsec_grid_npz(npz_path)
    assert archive.meta["model"] == "PARSEC"
    assert archive.meta["z"] == 0.014
    assert len(archive.tracks) == 1
    rotation, mass, columns = archive.tracks[0]
    assert rotation == 0.0
    assert mass == 1.0
    assert np.allclose(columns["eep"], np.arange(1.0, 11.0))
    assert len(archive.vlms_tracks) == 1


def test_parse_and_compare_parsec_cmd_isochrone(tmp_path):
    header = "# Zini MH logAge Mini logL logTe logg"
    text = "\n".join(
        [
            header,
            "0.014 -0.02 8.0 1.0 1.0 3.8 4.4",
            header,
            "0.014 -0.02 9.0 1.0 1.0 3.8 4.4",
            "0.014 -0.02 9.0 1.2 1.5 3.7 4.3",
        ]
    )
    path = tmp_path / "iso.dat"
    path.write_text(text)
    published = parse_parsec_cmd_isochrone(path, log_age=9.0)
    assert np.allclose(published["initial_mass"], [1.0, 1.2])
    synthesized = {
        "initial_mass": np.array([1.0, 1.2]),
        "log_teff": published["log_teff"] + 0.01,
        "log_l": published["log_l"] - 0.02,
        "log_g": published["log_g"] + 0.03,
    }
    comparison = compare_parsec_isochrone(synthesized, published)
    assert comparison["n_points"] == 2
    assert comparison["metrics"]["log_teff"]["rms"] == pytest.approx(0.01)
    assert comparison["metrics"]["log_l"]["rms"] == pytest.approx(0.02)
    assert comparison["metrics"]["log_g"]["rms"] == pytest.approx(0.03)


def _synth_r16_track(
    n_rows: int,
    mass: float,
) -> dict[str, np.ndarray]:
    """Build a synthetic Rosenfield2016 six-column track."""
    t = np.linspace(0.0, 1.0, n_rows)
    log_age = 6.0 + 3.0 * t
    log_te = 3.75 - 0.15 * t
    log_l = 0.5 + 2.0 * t
    log_g = 4.5 - 0.5 * np.abs(t - 0.2)
    return {
        "logAge": log_age,
        "Mass": np.full(n_rows, mass),
        "logTe": log_te,
        "Mbol": 4.77 - 2.5 * log_l,
        "logg": log_g,
        "C/O": np.zeros(n_rows),
    }


def _synth_r16_hb(mass: float) -> dict[str, np.ndarray]:
    """Build a synthetic Rosenfield2016 HB six-column track."""
    n_rows = 600
    log_age = np.linspace(4.0, 8.0, n_rows)
    log_te = np.linspace(3.7, 3.5, n_rows)
    log_l = np.linspace(0.5, 3.0, n_rows)
    log_g = np.linspace(2.4, 0.0, n_rows)
    return {
        "logAge": log_age,
        "Mass": np.full(n_rows, mass),
        "logTe": log_te,
        "Mbol": 4.77 - 2.5 * log_l,
        "logg": log_g,
        "C/O": np.zeros(n_rows),
    }


def _format_r16_table(columns: dict[str, np.ndarray]) -> str:
    names = list(columns)
    header = "# " + " ".join(names)
    rows = np.column_stack([columns[name] for name in names])
    buffer = io.StringIO()
    np.savetxt(buffer, rows, header=header, comments="")
    return buffer.getvalue()


def _write_r16_archive(path, members: dict[str, dict[str, np.ndarray]]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, columns in members.items():
            payload = _format_r16_table(columns).encode()
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        junk = tarfile.TarInfo(f"._{next(iter(members))}")
        payload = b"\xff\xfe not utf-8"
        junk.size = len(payload)
        archive.addfile(junk, io.BytesIO(payload))


def _synth_v12s_hb(mass: float) -> dict[str, np.ndarray]:
    n_rows = 100
    ages = np.geomspace(1.0e6, 1.0e8, n_rows)
    return {
        "MODELL": np.arange(n_rows, dtype=float),
        "MASS": np.full(n_rows, mass),
        "AGE": ages,
        "LOG_L": np.linspace(0.5, 2.0, n_rows),
        "LOG_TE": np.linspace(3.7, 3.5, n_rows),
        "LOG_R": np.linspace(11.0, 12.0, n_rows),
        "M_CORE_HE": np.full(n_rows, 0.5),
        "M_CORE_C": np.where(np.arange(n_rows) >= 75, 0.45, 0.30),
        "H_CEN": np.zeros(n_rows),
        "HE_CEN": np.where(np.arange(n_rows) >= 30, 0.0, 0.98),
    }


def test_repair_rosenfield2016_grid(tmp_path):
    members = {
        "match_Z0.014Y0.273OUTA1.74_F7_M000.100.dat": (
            _synth_r16_track(600, 0.1)
        ),
        "match_Z0.014Y0.273OUTA1.74_F7_M000.800.dat": (
            _synth_r16_track(1100, 0.8)
        ),
        "match_Z0.014Y0.273OUTA1.74_F7_M002.000.dat": (
            _synth_r16_track(1930, 2.0)
        ),
        "match_Z0.014Y0.273OUTA1.74_F7_M005.000.dat": (
            _synth_r16_track(1730, 5.0)
        ),
        "match_Z0.014Y0.273OUTA1.74_F7_M0.750.HB.dat": _synth_r16_hb(0.75),
        "match_Z0.014Y0.273OUTA1.74_F7_M0.850.HB.dat": _synth_r16_hb(0.85),
    }
    tar_path = tmp_path / "Z0.014Y0.273.tar.gz"
    _write_r16_archive(tar_path, members)

    v12s_path = tmp_path / "Z0.014Y0.273.zip"
    with zipfile.ZipFile(v12s_path, "w") as archive:
        for mass in (0.75, 0.85):
            name = (
                f"Z0.014Y0.273OUTA1.74_F7_M{mass:.3f}.HB.DAT"
            )
            archive.writestr(
                name,
                _format_r16_table(_synth_v12s_hb(mass)).replace(
                    "# logAge Mass logTe Mbol logg C/O",
                    "MODELL MASS AGE LOG_L LOG_TE LOG_R M_CORE_HE "
                    "M_CORE_C H_CEN HE_CEN",
                ),
            )

    coverage = inspect_parsec_grid(tar_path)
    assert coverage.format_version == "rosenfield2016"
    assert coverage.metallicity == 0.014
    assert coverage.helium == 0.273
    assert coverage.rotation_values == (0.0,)
    assert coverage.rotations[0].hb_masses == (0.75, 0.85)

    out_dir = tmp_path / "out"
    result = repair_parsec_rosenfield2016_grid(
        tar_path,
        v12s_source=v12s_path,
        out_dir=out_dir,
        interpolation="linear",
    )
    rotation = result.rotations[0]
    assert rotation.details["n_eep_tracks"] == 3
    assert rotation.details["n_vlms_tracks"] == 1
    assert rotation.details["route_counts"] == {
        "stitched_hb": 1,
        "direct": 2,
    }
    by_mass = {mass: cols for mass, cols in rotation.tracks}
    assert np.array_equal(by_mass[0.8]["eep"], np.arange(1.0, 809.0))
    assert np.array_equal(by_mass[2.0]["eep"], np.arange(1.0, 1410.0))
    assert np.array_equal(by_mass[5.0]["eep"], np.arange(1.0, 809.0))
    assert all(issue.severity != "error" for issue in result.report.issues)
    assert (out_dir / "repair_report.json").is_file()

    assert rotation.fits_path is not None
    tracks = load_parsec_tracks(rotation.fits_path)
    assert len(tracks) == 3
    assert "c_over_o" in tracks[0].columns

    npz_path = write_parsec_grid_npz(
        result, out_dir / "Z0.014_Y0.273.npz"
    )
    archive = load_parsec_grid_npz(npz_path)
    assert archive.meta["eep_spec"] == "parsec_v1.2s_r16_bln"
    assert archive.meta["eep_status"] == "canonical"
    assert archive.meta["eep_origin"] == "berliner_recalibrated"
    assert archive.meta["source_eep"] == "rosenfield2016_match_eep_v2.0"
    assert len(archive.tracks) == 3
    assert len(archive.vlms_tracks) == 1

    native = build_parsec_rosenfield2016_native_grid(tar_path)
    assert native.report.metadata["eep_spec"] == "parsec_v1.2s_r16"
    assert native.report.metadata["eep_status"] == "native"
    assert native.report.metadata["eep_origin"] == (
        "rosenfield2016_match_eep_rows"
    )
    native_rotation = native.rotations[0]
    assert native_rotation.details["n_eep_tracks"] == 3
    assert native_rotation.details["n_vlms_tracks"] == 1
    assert native_rotation.details["n_hb_tracks"] == 2
    native_mass = {mass: cols for mass, cols in native_rotation.tracks}
    assert np.array_equal(native_mass[0.8]["eep"], np.arange(1.0, 1101.0))
    assert np.array_equal(native_mass[2.0]["eep"], np.arange(1.0, 1931.0))
    assert np.array_equal(native_mass[5.0]["eep"], np.arange(1.0, 1731.0))
    native_hb = {mass: cols for mass, cols in native_rotation.hb_tracks}
    assert np.array_equal(native_hb[0.75]["eep"], np.arange(1.0, 601.0))

    native_npz = write_parsec_grid_npz(
        native,
        out_dir / "Z0.014_Y0.273_native.npz",
        include_hb=True,
    )
    native_archive = load_parsec_grid_npz(native_npz)
    assert native_archive.meta["eep_spec"] == "parsec_v1.2s_r16"
    assert native_archive.meta["eep_status"] == "native"
    assert len(native_archive.hb_tracks) == 2
