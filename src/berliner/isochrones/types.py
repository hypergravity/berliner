"""Data containers for stellar tracks and isochrone synthesis."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
from astropy.table import Table


class Track(Table):
    """One EEP-resampled stellar evolutionary track.

    ``Track`` is an ``astropy.table.Table`` subclass: columns are accessible
    through ``track["age"]`` or ``track.columns["age"]``, and metadata lives
    in ``track.meta``.  ``initial_mass`` is stored in ``track.meta`` and is
    also available as a property.

    Parameters
    ----------
    columns : Mapping[str, npt.ArrayLike] | Table | None, optional
        Column mapping or existing table used to build the track.  ``None``
        is accepted internally by ``astropy.table.Table`` when slicing.
    initial_mass : float | None, optional
        Initial mass in solar masses.  When omitted, ``meta["initial_mass"]``
        is used.
    meta : Mapping[str, object] | None, optional
        Metadata stored on the track.  ``initial_mass`` is written into this
        mapping.
    **kwargs : Any
        Additional keyword arguments forwarded to ``astropy.table.Table``.

    Raises
    ------
    ValueError
        If a non-empty track has no valid positive finite ``initial_mass``.
    """

    def __init__(
        self,
        columns: Mapping[str, npt.ArrayLike] | Table | None = None,
        *,
        initial_mass: float | None = None,
        meta: Mapping[str, object] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(columns, Table):
            base_meta = dict(columns.meta)
            if initial_mass is None:
                initial_mass = base_meta.get("initial_mass")
            if meta is not None:
                base_meta.update(meta)
            data: Any = columns
            has_columns = True
        else:
            base_meta = dict(meta) if meta is not None else {}
            if initial_mass is None:
                initial_mass = base_meta.get("initial_mass")
            data = columns
            has_columns = columns is not None

        if initial_mass is not None:
            mass = float(initial_mass)
            if not np.isfinite(mass) or mass <= 0.0:
                raise ValueError("initial_mass must be positive and finite")
            base_meta["initial_mass"] = mass
        elif has_columns:
            raise ValueError(
                "Track requires initial_mass (or meta['initial_mass'])"
            )
        super().__init__(data, meta=base_meta, **kwargs)

    @property
    def initial_mass(self) -> float:
        """Initial mass in solar masses."""
        try:
            value = self.meta["initial_mass"]
        except KeyError as exc:
            raise ValueError("Track metadata has no initial_mass") from exc
        return float(value)
