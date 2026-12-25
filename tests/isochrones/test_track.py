"""Tests for the astropy Table-backed Track container."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from berliner.isochrones import Track


def test_track_is_astropy_table_with_meta() -> None:
    track = Track(
        initial_mass=1.0,
        columns={
            "eep": np.array([1.0, 2.0, 3.0]),
            "age": np.array([1.0e6, 1.0e8, 1.0e9]),
        },
        meta={"feh": 0.0, "model": "MIST"},
    )
    assert isinstance(track, Table)
    assert track.initial_mass == 1.0
    assert track.meta["initial_mass"] == 1.0
    assert track.meta["feh"] == 0.0
    assert track.meta["model"] == "MIST"
    assert len(track) == 3
    assert list(track.columns) == ["eep", "age"]
    np.testing.assert_allclose(track["age"], [1.0e6, 1.0e8, 1.0e9])
    np.testing.assert_allclose(track.columns["eep"], [1.0, 2.0, 3.0])

    copied = track.copy()
    assert isinstance(copied, Track)
    assert copied.initial_mass == 1.0
    assert copied.meta["feh"] == 0.0
    sliced = track[0:2]
    assert isinstance(sliced, Track)
    assert sliced.initial_mass == 1.0
    np.testing.assert_allclose(sliced["age"], [1.0e6, 1.0e8])


def test_track_initial_mass_from_meta_and_validation() -> None:
    track = Track(
        columns={"eep": np.array([1.0, 2.0])},
        meta={"initial_mass": 0.8},
    )
    assert track.initial_mass == 0.8

    with pytest.raises(ValueError, match="positive and finite"):
        Track(initial_mass=0.0, columns={"eep": np.array([1.0, 2.0])})
    with pytest.raises(ValueError, match="initial_mass"):
        Track(columns={"eep": np.array([1.0, 2.0])})
    with pytest.raises(ValueError, match="initial_mass"):
        Track().initial_mass
