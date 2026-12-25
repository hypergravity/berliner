from pathlib import Path

import numpy as np
import pytest

from berliner.adapters.mist import read_mist_eep_track, validate_mist_track
from berliner.coordinates.eep import MIST_V12_SPEC, MIST_V25_SPEC, get_mist_spec


def _write_synthetic_mist_track(path: Path, *, version: str = "2.5") -> None:
    text = f"""# MIST version number  = {version}
# MESA revision number =    11701
# --------------------------------------------------------------------------------------
#  Yinit        Zinit   [Fe/H]   [a/Fe]  v/vcrit
# 0.2703  1.63577E-02     0.00     0.00     0.00
# --------------------------------------------------------------------------------------
#     initial_mass   N_pts   N_EEP   N_col   phase        type
# 1.0000000000E+00       8       8       6     YES    low-mass
# EEPs:        1       2       3       4       5       6       7       8
# --------------------------------------------------------------------------------------
# star_age star_mass log_L log_Teff center_h1 center_he4
1.0 1.0 0.0 3.6 0.71 0.27
1.0e6 1.0 0.1 3.75 0.71 0.27
1.0e9 1.0 0.5 3.8 0.345 0.64
1.0e10 1.0 1.0 3.75 0.0 0.986
1.1e10 1.0 3.0 3.5 0.0 0.98
1.11e10 1.0 2.0 3.65 0.0 0.95
1.12e10 1.0 2.2 3.6 0.0 0.001
1.13e10 1.0 3.0 3.55 0.0 0.0
"""
    path.write_text(text)


def test_get_mist_spec_versions():
    assert get_mist_spec("1.2") is MIST_V12_SPEC
    assert get_mist_spec("2.5") is MIST_V25_SPEC
    assert get_mist_spec("v2.5") is MIST_V25_SPEC


def test_read_mist_eep_track_and_validate(tmp_path):
    path = tmp_path / "00100M.track.eep"
    _write_synthetic_mist_track(path)

    track = read_mist_eep_track(path)
    assert track.spec is MIST_V25_SPEC
    assert track.initial_mass == 1.0
    assert track.n_pts == 8
    assert track.header_anchors == (1, 2, 3, 4, 5, 6, 7, 8)
    assert track.events["PreMS"] == 0
    assert track.events["TPAGB"] == 7
    assert track.events["PostAGB"] == -1
    assert np.allclose(track.columns["star_age"], [1.0, 1e6, 1e9, 1e10, 1.1e10, 1.11e10, 1.12e10, 1.13e10])
    assert track.issues == ()
    assert track.composition["y"] == pytest.approx(0.2703)
    assert track.composition["z"] == pytest.approx(0.0163577, rel=1e-5)
    assert track.composition["feh"] == 0.0
    assert track.composition["alpha_feh"] == 0.0
    assert track.composition["vvcrit"] == 0.0
    assert validate_mist_track(track) == []


def test_read_mist_v12_track_spec_selection(tmp_path):
    path = tmp_path / "00100M.track.eep"
    _write_synthetic_mist_track(path, version="1.2")

    track = read_mist_eep_track(path, validate=False)
    assert track.spec is MIST_V12_SPEC
    assert track.events["TPAGB"] == 7
