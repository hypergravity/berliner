import numpy as np
import pytest

from berliner.coordinates.eep import (
    MIST_ANCHOR_INDEX,
    MIST_V12_SPEC,
    MIST_V25_SPEC,
    PARSEC_V12S_SPEC,
    PARSEC_V12S_R16_NATIVE_SPEC,
    PARSEC_V12S_R16_SPEC,
    PARSEC_V20_SPEC,
    age_to_eep,
    compute_metric_distance,
    detect_primary_events,
    events_from_header_anchors,
    get_eep_spec,
    parse_mist_header_anchors,
    resample_to_eep,
    validate_primary_events,
)


def test_metric_distance_monotonic():
    columns = {
        "LOG_TE": np.linspace(3.8, 3.6, 10),
        "LOG_L": np.linspace(0.0, 1.0, 10),
        "AGE": np.linspace(1.0e6, 1.0e9, 10),
        "LOG_TC": np.linspace(7.0, 7.5, 10),
        "LOG_RHC": np.linspace(1.0, 2.0, 10),
        "XH1_CEN": np.linspace(0.7, 0.0, 10),
    }
    dist = compute_metric_distance(columns)
    assert dist[0] == 0.0
    assert np.all(np.diff(dist) > 0)


def test_resample_to_eep_endpoints():
    n = 6
    columns = {
        "LOG_TE": np.linspace(3.8, 3.5, n),
        "LOG_L": np.linspace(0.0, 2.0, n),
        "AGE": np.geomspace(1.0e6, 1.0e10, n),
        "LOG_TC": np.linspace(7.0, 7.8, n),
        "LOG_RHC": np.linspace(1.0, 3.0, n),
        "XH1_CEN": np.linspace(0.7, 0.0, n),
        "XHE4_CEN": np.linspace(0.27, 0.99, n),
        "RSTAR": np.linspace(1.0e11, 5.0e11, n),
        "MASS": np.ones(n),
    }
    events = {
        "PreMS": 0,
        "ZAMS": 2,
        "IAMS": 3,
        "TAMS": 4,
        "RGBTip": 5,
    }
    out = resample_to_eep(columns, events)
    assert out["eep"][0] == 1
    assert out["eep"][-1] == MIST_ANCHOR_INDEX["RGBTip"]
    assert out["LOG_TE"][0] == columns["LOG_TE"][0]
    assert np.isclose(out["LOG_TE"][-1], columns["LOG_TE"][-1])
    assert np.all(np.diff(out["eep"]) > 0)


def test_detect_primary_events_smoke():
    n = 30
    columns = {
        "LOG_TE": np.concatenate(
            [np.linspace(3.6, 3.8, 10), np.linspace(3.8, 3.5, 20)]
        ),
        "LOG_L": np.concatenate(
            [np.linspace(-0.5, 0.5, 10), np.linspace(0.5, 3.5, 20)]
        ),
        "AGE": np.geomspace(1.0e5, 1.0e10, n),
        "LOG_TC": np.concatenate(
            [np.linspace(5.5, 7.2, 10), np.linspace(7.2, 7.8, 20)]
        ),
        "LOG_RHC": np.linspace(0.0, 5.0, n),
        "XH1_CEN": np.concatenate(
            [np.linspace(0.71, 0.71, 5), np.linspace(0.71, 0.0, 15), np.zeros(10)]
        ),
        "XHE4_CEN": np.concatenate(
            [np.linspace(0.27, 0.98, 20), np.linspace(0.98, 0.99, 10)]
        ),
        "MASS": np.ones(n),
        "RSTAR": np.geomspace(1.0e11, 5.0e11, n),
    }
    events = detect_primary_events(columns)
    assert events["PreMS"] >= 0
    assert events["ZAMS"] >= events["PreMS"]
    assert events["IAMS"] >= events["ZAMS"]
    assert events["TAMS"] >= events["IAMS"]
    assert events["RGBTip"] >= events["TAMS"]


def test_eep_spec_registry_versions():
    assert MIST_V12_SPEC.name == "mist_v1.2"
    assert MIST_V25_SPEC.name == "mist_v2.5"
    assert PARSEC_V12S_SPEC.name == "parsec_v1.2s_bln"
    assert PARSEC_V20_SPEC.name == "parsec_v2.0_bln"
    assert PARSEC_V12S_R16_SPEC.name == "parsec_v1.2s_r16_bln"
    assert PARSEC_V12S_R16_NATIVE_SPEC.name == "parsec_v1.2s_r16"
    assert get_eep_spec("mist_v1.2") is MIST_V12_SPEC
    assert get_eep_spec("mist_v2.5") is MIST_V25_SPEC
    assert get_eep_spec("mist_v1.2_bln") is MIST_V12_SPEC
    assert get_eep_spec("mist_v2.5_bln") is MIST_V25_SPEC
    assert get_eep_spec("parsec_v1.2s_bln") is PARSEC_V12S_SPEC
    assert get_eep_spec("parsec_v2.0_bln") is PARSEC_V20_SPEC
    assert get_eep_spec("parsec_v1.2s_r16_bln") is PARSEC_V12S_R16_SPEC
    assert get_eep_spec("parsec_v1.2s") is PARSEC_V12S_SPEC
    assert get_eep_spec("parsec_v2.0") is PARSEC_V20_SPEC
    assert get_eep_spec("parsec_v1.2s_r16") is PARSEC_V12S_R16_NATIVE_SPEC
    assert get_eep_spec("parsec_v12s_r16") is PARSEC_V12S_R16_SPEC
    assert get_eep_spec("rosenfield2016") is PARSEC_V12S_R16_SPEC
    assert get_eep_spec("rosenfield2016_native") is PARSEC_V12S_R16_NATIVE_SPEC
    assert MIST_V12_SPEC.anchors["WDCS"] == 1710
    assert MIST_V25_SPEC.anchors["END"] == 1721
    assert PARSEC_V12S_SPEC.metric.tc_scale == 0.0
    assert PARSEC_V12S_SPEC.metric.rhoc_scale == 0.0
    assert PARSEC_V12S_R16_SPEC.anchors["TPAGB"] == 808
    assert PARSEC_V12S_R16_SPEC.anchors["PostAGB"] == 1409
    assert "END" not in PARSEC_V12S_R16_SPEC.anchors
    assert PARSEC_V12S_R16_NATIVE_SPEC.anchors["TPAGB"] == 1731
    assert PARSEC_V12S_R16_NATIVE_SPEC.anchors["PostAGB"] == 1930
    assert PARSEC_V12S_R16_SPEC.metric.tc_scale == 0.0
    assert PARSEC_V12S_R16_SPEC.metric.rhoc_scale == 0.0
    with pytest.raises(KeyError):
        get_eep_spec("mist_v9.9")


def test_parsec_v12s_degraded_metric_without_central_columns():
    columns = {
        "LOG_TE": np.linspace(3.8, 3.5, 12),
        "LOG_L": np.linspace(-0.5, 3.0, 12),
        "AGE": np.concatenate([[0.0], np.geomspace(1.0, 1.0e10, 11)]),
        "H_CEN": np.linspace(0.71, 0.0, 12),
    }
    dist = compute_metric_distance(columns, spec=PARSEC_V12S_SPEC)
    assert np.all(np.isfinite(dist))
    assert np.all(np.diff(dist) >= 0)
    with pytest.raises(KeyError):
        compute_metric_distance(columns, spec=PARSEC_V20_SPEC)


def test_resample_parsec_v12s_spec():
    n = 10
    columns = {
        "MASS": np.linspace(1.0, 0.99, n),
        "AGE": np.concatenate([[0.0], np.geomspace(1.0e3, 1.0e10, n - 1)]),
        "LOG_L": np.linspace(-0.5, 3.0, n),
        "LOG_TE": np.linspace(3.8, 3.5, n),
        "LOG_R": np.full(n, 11.7),
        "H_CEN": np.linspace(0.71, 0.0, n),
        "HE_CEN": np.linspace(0.27, 0.986, n),
        "M_CORE_HE": np.linspace(0.0, 0.47, n),
        "M_CORE_C": np.zeros(n),
    }
    events = {
        "PreMS": 0,
        "ZAMS": 2,
        "IAMS": 4,
        "TAMS": 6,
        "RGBTip": 9,
    }
    out = resample_to_eep(columns, events, spec=PARSEC_V12S_SPEC)
    assert out["eep"][0] == 1
    assert out["eep"][-1] == PARSEC_V12S_SPEC.anchors["RGBTip"]
    assert len(out["eep"]) == PARSEC_V12S_SPEC.anchors["RGBTip"]
    assert all(np.all(np.isfinite(v)) for v in out.values())


def test_mist_header_anchor_mapping():
    line = "# EEPs:        1     202     353     454     605     631     707     808    1409    1420    1721"
    anchors = parse_mist_header_anchors(line)
    assert anchors == [1, 202, 353, 454, 605, 631, 707, 808, 1409, 1420, 1721]
    events = events_from_header_anchors(anchors)
    assert events["PreMS"] == 0
    assert events["IAMS"] == 352
    assert events["PostAGB"] == 1408
    assert events["WDCS"] == 1419
    assert events["END"] == 1720

    vlms = events_from_header_anchors([1, 202, 353, 454])
    assert vlms["TAMS"] == 453
    assert vlms["RGBTip"] == -1


def test_age_to_eep_inverts_log_age_track() -> None:
    eep = np.arange(1.0, 5.0)
    age = 10.0 ** (6.0 + 0.5 * eep)
    assert np.isclose(float(age_to_eep(eep, age, 10.0**7.25)), 2.5)

    ages = np.vstack([age, age * 10.0])
    out = age_to_eep(eep, ages, np.array([10.0**7.25, 10.0**7.75]))
    assert out.shape == (2,)
    np.testing.assert_allclose(out, [2.5, 1.5])


def test_age_to_eep_modes_bounds_and_validation() -> None:
    eep = np.array([1.0, 2.0, 3.0])
    age = np.array([1.0e6, 2.0e6, 3.0e6])
    assert np.isclose(
        float(
            age_to_eep(
                eep, age, 1.5e6, age_coordinate="age", interpolation="linear"
            )
        ),
        1.5,
    )
    log_value = float(
        age_to_eep(
            eep, age, 1.5e6, age_coordinate="log_age", interpolation="linear"
        )
    )
    assert 1.5 < log_value < 2.0
    smooth_value = float(
        age_to_eep(eep, age, 1.5e6, age_coordinate="log_age")
    )
    assert 1.5 < smooth_value < 2.0

    assert np.isnan(float(age_to_eep(eep, age, 1.0)))
    assert float(age_to_eep(eep, age, 1.0, fill_value=-1.0)) == -1.0
    with pytest.raises(ValueError, match="outside"):
        age_to_eep(eep, age, 1.0, bounds_error=True)
    with pytest.raises(ValueError):
        age_to_eep(eep, age, -1.0)
    with pytest.raises(ValueError):
        age_to_eep(eep, age, 1.5e6, interpolation="bad")
    with pytest.raises(ValueError):
        age_to_eep(eep, age, 1.5e6, age_coordinate="bad")
    with pytest.raises(ValueError):
        age_to_eep(eep[::-1], age, 1.5e6)
    with pytest.raises(ValueError):
        age_to_eep(eep, np.array([1.0e6, 3.0e6, 2.0e6]), 1.5e6)


def test_age_to_eep_exact_duplicate_age_selects_first() -> None:
    eep = np.array([1.0, 2.0, 3.0, 4.0])
    age = np.array([1.0e6, 1.0e8, 1.0e8, 1.0e9])
    assert np.isclose(float(age_to_eep(eep, age, 1.0e8)), 2.0)


def test_validate_primary_events_detects_bad_tams():
    columns = {
        "center_h1": np.array([0.71, 0.35, 0.2, 0.0]),
        "center_he4": np.array([0.27, 0.64, 0.98, 0.99]),
    }
    events = {
        "PreMS": 0,
        "ZAMS": 0,
        "IAMS": 1,
        "TAMS": 2,
        "RGBTip": 3,
        "ZACHeB": -1,
        "TACHeB": -1,
        "TPAGB": -1,
    }
    issues = validate_primary_events(columns, events, spec=PARSEC_V12S_SPEC)
    assert any(issue.startswith("TAMS:") for issue in issues)
