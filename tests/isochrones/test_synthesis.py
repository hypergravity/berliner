
import numpy as np
import pytest

from berliner.isochrones import (
    Track,
    load_mist_tracks,
    load_parsec_tracks,
    synthesize_isochrone,
)


def test_synthesize_isochrone_basic():
    tracks = [
        Track(
            initial_mass=2.0,
            columns={
                "eep": np.array([1.0, 2.0, 3.0]),
                "age": np.array([1.0e5, 5.0e8, 5.0e9]),
                "log_l": np.array([1.0, 2.0, 3.0]),
                "log_teff": np.array([4.0, 3.9, 3.6]),
                "log_g": np.array([4.2, 3.9, 2.0]),
            },
        ),
        Track(
            initial_mass=1.0,
            columns={
                "eep": np.array([1.0, 2.0, 3.0]),
                "age": np.array([1.0e6, 1.0e9, 1.0e10]),
                "log_l": np.array([0.0, 1.0, 2.0]),
                "log_teff": np.array([3.8, 3.7, 3.5]),
                "log_g": np.array([4.4, 4.0, 2.0]),
            },
        ),
        Track(
            initial_mass=0.5,
            columns={
                "eep": np.array([1.0, 2.0, 3.0]),
                "age": np.array([1.0e6, 1.0e10, 2.0e10]),
                "log_l": np.array([-1.0, 0.0, 1.0]),
                "log_teff": np.array([3.6, 3.6, 3.5]),
                "log_g": np.array([4.8, 4.5, 4.0]),
            },
        ),
        Track(
            initial_mass=5.0,
            columns={
                "eep": np.array([1.0, 2.0]),
                "age": np.array([1.0e5, 1.0e7]),
                "log_l": np.array([2.0, 4.0]),
                "log_teff": np.array([4.3, 3.9]),
                "log_g": np.array([4.2, 2.5]),
            },
        ),
    ]
    iso = synthesize_isochrone(
        tracks, log_age=9.0, interpolation="linear", method="track"
    )
    assert np.allclose(iso["initial_mass"], [0.5, 1.0, 2.0])
    assert np.allclose(iso["age"], 1.0e9)
    assert np.allclose(iso["log_age"], 9.0)
    assert np.isclose(iso["log_l"][1], 1.0)
    assert np.isclose(iso["log_teff"][1], 3.7)
    # mass=2 interpolation between 5e8 and 5e9 in log age
    frac = (9.0 - np.log10(5.0e8)) / (np.log10(5.0e9) - np.log10(5.0e8))
    assert np.isclose(iso["log_l"][2], 2.0 + frac)
    # mass=0.5 interpolation between 1e6 and 1e10
    frac05 = (9.0 - 6.0) / (10.0 - 6.0)
    assert np.isclose(iso["log_l"][0], -1.0 + frac05)


def test_synthesize_isochrone_age_interpolation_mode():
    track = Track(
        initial_mass=1.0,
        columns={
            "eep": np.array([1.0, 2.0]),
            "age": np.array([1.0e8, 1.0e10]),
            "log_l": np.array([0.0, 2.0]),
            "log_teff": np.array([3.8, 3.6]),
        },
    )
    log_iso = synthesize_isochrone(
        [track],
        log_age=9.0,
        age_coordinate="log_age",
        interpolation="linear",
        method="track",
    )
    lin_iso = synthesize_isochrone(
        [track],
        log_age=9.0,
        age_coordinate="age",
        interpolation="linear",
        method="track",
    )
    assert np.isclose(log_iso["log_l"][0], 1.0)
    assert np.isclose(
        lin_iso["log_l"][0],
        0.0 + 2.0 * (1.0e9 - 1.0e8) / (1.0e10 - 1.0e8),
    )


def test_synthesize_isochrone_no_tracks_bracket_age():
    track = Track(
        initial_mass=1.0,
        columns={
            "age": np.array([1.0e6, 1.0e7]),
            "log_l": np.array([0.0, 1.0]),
            "log_teff": np.array([3.8, 3.7]),
        },
    )
    with pytest.raises(ValueError, match="no tracks bracket"):
        synthesize_isochrone([track], log_age=9.0, method="track")


def test_synthesize_isochrone_eep_contour_interpolates_mass():
    eep = np.arange(1.0, 14.0)
    track_a = Track(
        initial_mass=1.0,
        columns={
            "eep": eep,
            "age": 10.0 ** (0.5 * eep + 1.0),
            "log_l": 0.1 * eep,
            "log_teff": 3.5 + 0.01 * eep,
            "log_g": 4.5 - 0.05 * eep,
        },
    )
    track_b = Track(
        initial_mass=2.0,
        columns={
            "eep": eep,
            "age": 10.0 ** (0.5 * eep - 1.0),
            "log_l": 0.1 * eep + 1.0,
            "log_teff": 3.7 + 0.01 * eep,
            "log_g": 4.0 - 0.05 * eep,
        },
    )
    iso = synthesize_isochrone([track_a, track_b], log_age=5.0)
    assert np.allclose(iso["initial_mass"], [1.0, 1.25, 1.5, 1.75, 2.0])
    assert np.allclose(iso["eep"], [8.0, 9.0, 10.0, 11.0, 12.0])
    assert np.allclose(iso["log_l"], [0.8, 1.15, 1.5, 1.85, 2.2])
    assert np.allclose(iso["log_teff"], [3.58, 3.64, 3.7, 3.76, 3.82])
    assert np.allclose(iso["age"], 1.0e5)

    clipped = synthesize_isochrone(
        [track_a, track_b], log_age=5.0, eep_range=(9.0, 11.0)
    )
    assert np.allclose(clipped["initial_mass"], [1.25, 1.5, 1.75])
    assert np.allclose(clipped["eep"], [9.0, 10.0, 11.0])


def test_synthesize_isochrone_pchip_default_and_linear_option():
    eep = np.arange(1.0, 13.0)
    offsets = {1.0: 1.0, 2.0: 0.1, 4.0: -2.0}
    tracks = [
        Track(
            initial_mass=mass,
            columns={
                "eep": eep,
                "age": 10.0 ** (0.5 * eep + offset),
                "log_l": eep + offset,
                "log_teff": 3.8 + 0.02 * eep + offset,
            },
        )
        for mass, offset in offsets.items()
    ]
    default = synthesize_isochrone(tracks, log_age=5.0)
    pchip = synthesize_isochrone(
        tracks, log_age=5.0, interpolation="pchip"
    )
    linear = synthesize_isochrone(
        tracks, log_age=5.0, interpolation="linear"
    )
    np.testing.assert_allclose(default["initial_mass"], pchip["initial_mass"])
    assert not np.allclose(linear["initial_mass"], pchip["initial_mass"])
    assert np.all(np.diff(default["initial_mass"]) >= -1.0e-12)
    assert np.all(np.isfinite(default["log_l"]))


def test_load_parsec_tracks_fits(tmp_path):
    from astropy.io import fits

    n = 4
    mass = np.array([1.0, 1.0, 2.0, 2.0])
    cols = [
        fits.Column(name="INITIAL_MASS", format="D", array=mass),
        fits.Column(name="EEP", format="J", array=np.array([1, 2, 1, 2])),
        fits.Column(name="AGE", format="D", array=np.array([1e6, 1e9, 1e7, 1e9])),
        fits.Column(name="LOG_L", format="D", array=np.array([0.0, 1.0, 1.0, 2.0])),
        fits.Column(name="LOG_TE", format="D", array=np.array([3.8, 3.7, 3.9, 3.8])),
        fits.Column(name="MASS", format="D", array=np.array([1.0, 0.99, 2.0, 1.95])),
        fits.Column(name="RSTAR", format="D", array=np.full(n, 6.957e10)),
        fits.Column(name="LOG_TC", format="D", array=np.full(n, 7.0)),
        fits.Column(name="H_CEN", format="D", array=np.array([0.7, 0.0, 0.7, 0.0])),
    ]
    hdu = fits.BinTableHDU.from_columns(cols, name="EEP_TRACKS")
    hdu.header["MODEL"] = "PARSECv1.2s"
    hdu.header["Z"] = 0.014
    hdu.header["Y"] = 0.273
    hdu.header["ROT"] = 0.0
    path = tmp_path / "test.fits"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)

    tracks = load_parsec_tracks(path)
    assert len(tracks) == 2
    first = tracks[0]
    assert first.meta["model"] == "PARSECv1.2s"
    assert first.meta["z"] == 0.014
    assert first.meta["y"] == 0.273
    assert first.meta["rotation"] == 0.0
    assert first.initial_mass == 1.0
    assert np.allclose(first.columns["age"], [1e6, 1e9])
    assert np.isclose(first.columns["log_r"][0], 0.0)
    assert np.allclose(first.columns["log_g"], 4.438, atol=0.01)
    assert "center_h1" in first.columns


def test_load_mist_tracks_directory(tmp_path):
    header = """# MIST version number  = 2.5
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
    for mass in (1.0, 2.0):
        (tmp_path / f"{int(mass * 100):05d}M.track.eep").write_text(
            header.format(mass=mass)
        )
    tracks = load_mist_tracks(tmp_path)
    assert len(tracks) == 2
    first = tracks[0]
    assert first.meta["model"] == "MIST"
    assert first.meta["version"] == "2.5"
    assert first.meta["feh"] == 0.0
    assert first.meta["alpha_feh"] == 0.0
    assert first.meta["z"] == pytest.approx(0.0163577, rel=1e-5)
    assert [track.initial_mass for track in tracks] == [1.0, 2.0]
    assert np.allclose(first.columns["eep"], [1.0, 2.0, 3.0])
    assert np.allclose(first.columns["age"], [1.0, 1.0e6, 1.0e9])
    assert np.isclose(first.columns["log_r"].max(), 0.2)


def test_synthesize_isochrone_tolerates_roundoff_age_reversal():
    ages = np.array([1.0e7, 1.0e9, 1.0e9 - 3.0, 1.0e10])
    track = Track(
        initial_mass=1.0,
        columns={
            "age": ages,
            "log_l": np.array([0.0, 1.0, 1.5, 2.0]),
            "log_teff": np.array([3.9, 3.8, 3.75, 3.6]),
        },
    )
    iso = synthesize_isochrone([track], log_age=9.0, method="track")
    assert np.isclose(iso["log_l"][0], 1.0)
    assert np.isclose(iso["log_teff"][0], 3.8)


def test_synthesize_isochrone_rejects_large_age_reversal():
    track = Track(
        initial_mass=1.0,
        columns={
            "age": np.array([1.0e7, 1.0e9, 1.0e8, 1.0e10]),
            "log_l": np.array([0.0, 1.0, 1.5, 2.0]),
            "log_teff": np.array([3.9, 3.8, 3.75, 3.6]),
        },
    )
    with pytest.raises(ValueError, match="non-monotonic ages"):
        synthesize_isochrone([track], log_age=9.0, method="track")
