import io

import numpy as np

from berliner.adapters.parsec import (
    convert_rosenfield2016_columns,
    parse_parsec_filename,
    parsec_spec_from_version,
    read_parsec_columns,
)
from berliner.coordinates.eep import (
    G_CM3_G_S2_MSUN,
    PARSEC_V12S_R16_NATIVE_SPEC,
    PARSEC_V12S_SPEC,
    PARSEC_V20_SPEC,
)


def test_parse_parsec_filename_tab_and_hb():
    tab = parse_parsec_filename(
        "Z0.014Y0.273O_IN0.00OUTA1.74_F74_M1.00.TAB"
    )
    assert tab is not None
    assert tab.metallicity == 0.014
    assert tab.helium == 0.273
    assert tab.rotation == 0.0
    assert tab.initial_mass == 1.0
    assert not tab.is_hb
    assert tab.format_version == "v2.0"

    hb = parse_parsec_filename(
        "Z0.014Y0.273O_IN0.30OUTA1.74_F74_M.481.TAB.HB"
    )
    assert hb is not None
    assert hb.initial_mass == 0.481
    assert hb.rotation == 0.30
    assert hb.is_hb
    assert hb.format_version == "v2.0"


def test_parse_parsec_v12s_filename_tab_hb_and_add():
    tab = parse_parsec_filename(
        "Z0.014Y0.273OUTA1.74_F7_M001.000.DAT"
    )
    assert tab is not None
    assert tab.metallicity == 0.014
    assert tab.helium == 0.273
    assert tab.rotation == 0.0
    assert tab.initial_mass == 1.0
    assert not tab.is_hb
    assert tab.format_version == "v1.2s"

    hb = parse_parsec_filename(
        "Z0.014Y0.273OUTA1.74_F7_M0.760.HB.DAT"
    )
    assert hb is not None
    assert hb.initial_mass == 0.76
    assert hb.is_hb
    assert hb.format_version == "v1.2s"

    assert parse_parsec_filename(
        "Z0.014Y0.273OUTA1.74_F7_M014.000ADD.DAT"
    ) is None


def test_parse_parsec_rosenfield2016_filename_and_columns():
    tab = parse_parsec_filename(
        "match_Z0.014Y0.273OUTA1.74_F7_M001.000.dat"
    )
    assert tab is not None
    assert tab.metallicity == 0.014
    assert tab.helium == 0.273
    assert tab.rotation == 0.0
    assert tab.initial_mass == 1.0
    assert not tab.is_hb
    assert tab.format_version == "rosenfield2016"

    hb = parse_parsec_filename(
        "match_Z0.014Y0.273OUTA1.74_F7_M0.479.HB.dat"
    )
    assert hb is not None
    assert hb.initial_mass == 0.479
    assert hb.is_hb
    assert hb.format_version == "rosenfield2016"

    text = (
        "# logAge Mass logTe Mbol logg C/O\n"
        "8.0 1.0 3.7 4.77 4.4 0.5\n"
    )
    columns = read_parsec_columns(io.BytesIO(text.encode()))
    assert set(columns) == {"logAge", "Mass", "logTe", "Mbol", "logg", "C/O"}
    assert np.allclose(columns["C/O"], [0.5])


def test_convert_rosenfield2016_columns():
    raw = {
        "logAge": np.array([8.0, 9.0]),
        "Mass": np.array([2.0, 2.0]),
        "logTe": np.array([3.7, 3.6]),
        "Mbol": np.array([4.77, 0.0]),
        "logg": np.array([4.0, 1.0]),
        "C/O": np.array([0.0, 1.2]),
    }
    columns = convert_rosenfield2016_columns(raw)
    assert np.allclose(columns["AGE"], [1.0e8, 1.0e9])
    assert np.allclose(columns["LOG_L"], [0.0, 4.77 / 2.5])
    expected_radius = 0.5 * (
        np.log10(G_CM3_G_S2_MSUN * 2.0) - np.array([4.0, 1.0])
    )
    assert np.allclose(columns["LOG_R"], expected_radius)
    assert np.allclose(columns["LOG_G"], raw["logg"])
    assert np.allclose(columns["C_OVER_O"], raw["C/O"])


def test_parsec_spec_from_version():
    assert parsec_spec_from_version("v2.0") is PARSEC_V20_SPEC
    assert parsec_spec_from_version("v1.2s") is PARSEC_V12S_SPEC
    assert (
        parsec_spec_from_version("rosenfield2016")
        is PARSEC_V12S_R16_NATIVE_SPEC
    )


def test_read_parsec_columns():
    text = "MASS AGE LOG_L\n1.0 100.0 -1.0\n0.9 200.0 -0.5\n"
    cols = read_parsec_columns(io.BytesIO(text.encode()))
    assert np.allclose(cols["MASS"], [1.0, 0.9])
    assert np.allclose(cols["AGE"], [100.0, 200.0])
    assert np.allclose(cols["LOG_L"], [-1.0, -0.5])
