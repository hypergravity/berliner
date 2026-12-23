"""Online web downloaders for PARSEC and MIST models."""

from ._http import WebDownloadError
from .mist import (
    MIST_ISO_ENDPOINT,
    MIST_ISO_URL,
    MIST_TRACK_ENDPOINT,
    MIST_TRACK_URL,
    get_mist_isochrone,
    get_mist_track,
)
from .parsec import CMD_URL, get_parsec_isochrone

__all__ = [
    "CMD_URL",
    "MIST_ISO_ENDPOINT",
    "MIST_ISO_URL",
    "MIST_TRACK_ENDPOINT",
    "MIST_TRACK_URL",
    "WebDownloadError",
    "get_mist_isochrone",
    "get_mist_track",
    "get_parsec_isochrone",
]
