"""Isochrone synthesis from MIST/PARSEC EEP tracks."""

from .loaders import load_mist_track_set, load_parsec_track_set_fits
from .synthesis import synthesize_isochrone, synthesize_isochrones
from .types import Track, TrackSet

__all__ = [
    "Track",
    "TrackSet",
    "load_mist_track_set",
    "load_parsec_track_set_fits",
    "synthesize_isochrone",
    "synthesize_isochrones",
]
