"""Data containers for track collections and isochrone synthesis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Mapping

import numpy as np


@dataclass(frozen=True)
class Track:
    """One EEP-resampled stellar evolutionary track."""

    initial_mass: float
    columns: Mapping[str, np.ndarray]
    meta: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not np.isfinite(float(self.initial_mass)) or float(self.initial_mass) <= 0.0:
            raise ValueError("initial_mass must be positive and finite")


@dataclass(frozen=True)
class TrackSet:
    """A collection of tracks sharing the same model/physics parameters."""

    tracks: tuple[Track, ...]
    meta: Mapping[str, object] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.tracks)

    def __iter__(self) -> Iterator[Track]:
        return iter(self.tracks)
