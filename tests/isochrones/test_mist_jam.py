"""Tests for jam MIST track serialization and loading."""

from __future__ import annotations

import tarfile
from pathlib import Path

import numpy as np
import pytest

from berliner.isochrones import load_mist_tracks, save_mist_tracks_jam
from berliner.isochrones.loaders import MIST_TRACK_JAM_SCHEMA

_HEADER = """# MIST version number  = 2.5
# MESA revision number =    11701
# --------------------------------------------------------------------------------------
#  Yinit        Zinit   [Fe/H]   [a/Fe]  v/vcrit
# 0.2703  1.63577E-02     0.00     0.00     0.00
# --------------------------------------------------------------------------------------
#     initial_mass   N_pts   N_EEP   N_col   phase        type
# {mass:.10E}       3       3       6     YES    low-mass
# EEPs:        1       2       3
# --------------------------------------------------------------------------------------
# star_age star_mass log_L log_Teff log_g log_R
1.0 1.0 0.0 3.6 4.5 0.0
1.0e6 1.0 0.5 3.7 4.4 0.1
1.0e9 1.0 1.0 3.75 4.3 0.2
"""


def _make_archive(tmp_path: Path) -> Path:
    archive = tmp_path / "MIST_v2.5_test_EEPS.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        for mass in (1.0, 2.0):
            content = _HEADER.format(mass=mass).encode()
            info = tarfile.TarInfo(f"test/{int(mass * 100):05d}M.track.eep")
            info.size = len(content)
            import io

            tf.addfile(info, io.BytesIO(content))
    return archive


def test_save_and_load_mist_tracks_jam(tmp_path: Path) -> None:
    archive = _make_archive(tmp_path)
    jam = tmp_path / "solar.npz"
    written = save_mist_tracks_jam(archive, jam)
    assert written == jam
    assert jam.is_file()

    with np.load(jam, allow_pickle=False) as data:
        assert str(data["schema_version"]) == MIST_TRACK_JAM_SCHEMA
        assert list(data["column_names"])[:3] == ["eep", "age", "mass"]

    raw_tracks = load_mist_tracks(archive)
    jam_tracks = load_mist_tracks(jam)
    assert len(raw_tracks) == len(jam_tracks) == 2
    for raw, packed in zip(raw_tracks, jam_tracks, strict=True):
        assert isinstance(packed, type(raw))
        assert packed.initial_mass == pytest.approx(raw.initial_mass)
        assert set(packed.columns) == set(raw.columns)
        for key in raw.columns:
            np.testing.assert_allclose(packed.columns[key], raw.columns[key])
        assert packed.meta["model"] == "MIST"
        assert packed.meta["version"] == "2.5"
        assert packed.meta["spec"] == "mist_v2.5"
        assert packed.meta["eep_status"] == "native"
        assert packed.meta["feh"] == 0.0
        assert packed.meta["alpha_feh"] == 0.0
        assert packed.meta["vvcrit"] == 0.0
        assert packed.meta["z"] == pytest.approx(0.0163577, rel=1e-5)
        assert packed.meta["source"] == str(jam)


def test_load_mist_tracks_jam_rejects_missing_extra_columns(
    tmp_path: Path,
) -> None:
    archive = _make_archive(tmp_path)
    jam = save_mist_tracks_jam(archive, tmp_path / "solar.npz")
    with pytest.raises(ValueError, match="extra columns"):
        load_mist_tracks(jam, extra_columns=["star_mdot"])
