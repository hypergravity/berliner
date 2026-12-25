"""Photometric-system metadata and synthetic magnitudes from BC grids.

The module wraps the two bolometric-correction backends
(``berliner.observables.bc``) behind one ``PhotometricSystem`` descriptor and
converts stellar surface properties into absolute and apparent magnitudes:

.. math::

    M_{\\mathrm{bol}} = M_{\\mathrm{bol},\\odot} - 2.5 \\log_{10}(L / L_\\odot),
    \\qquad M_{\\mathrm{band}} = M_{\\mathrm{bol}} - BC_{\\mathrm{band}}.

The ``Av`` coordinate of every BC grid already includes extinction in the band
magnitudes; ``m_bol`` stays intrinsic.  Apparent magnitudes are obtained by
adding the distance modulus ``mu = 5 log10(d / 10 pc)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

from berliner.data import YBC_RELEASE, mist_bc_jam_path, ybc_jam_path

from .bc import (
    MISTBCInterpolator,
    YBCInterpolator,
    load_mist_bc,
    load_ybc_jam,
)

NDArrayFloat = npt.NDArray[np.floating]
MetallicityKind = Literal["feh", "z"]
BCInterpolator = YBCInterpolator | MISTBCInterpolator

DEFAULT_MBOL_SUN = 4.74
# Caffau et al. (2011) solar metallicity used by PARSEC and the YBC tables.
DEFAULT_Z_SUN = 0.01524
MIST_MBOL_SUN = 4.74
YBC_MBOL_SUN_FALLBACK = 4.74


def _normalize_metallicity_kind(kind: str) -> MetallicityKind:
    """Validate and narrow the metallicity convention label."""
    if kind not in ("feh", "z"):
        raise ValueError("metallicity_kind must be 'feh' or 'z'")
    return kind


def _validate_z_sun(z_sun: float) -> float:
    value = float(z_sun)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("z_sun must be finite and positive")
    return value


@dataclass(frozen=True)
class PhotometricSystem:
    """A named band set backed by one bolometric-correction grid.

    Parameters
    ----------
    name : str
        Photometric-system label, usually the BC filter-set name.
    source : {"ybc", "mist"}
        Bolometric-correction family of ``bc``.
    filter_set : str
        Filter system name in the jam data layout.
    bands : tuple[str, ...]
        Native band names exposed by this system; each must exist in
        ``bc.filter_names``.
    bc : YBCInterpolator or MISTBCInterpolator
        Underlying bolometric-correction interpolator.
    mbol_sun : float, optional
        Solar bolometric magnitude used for absolute magnitudes.
    release : str | None, optional
        Release label for YBC jam products.
    version : str | None, optional
        Version label for MIST BC jam products.
    """

    name: str
    source: Literal["ybc", "mist"]
    filter_set: str
    bands: tuple[str, ...]
    bc: BCInterpolator = field(repr=False, compare=False)
    mbol_sun: float = DEFAULT_MBOL_SUN
    release: str | None = None
    version: str | None = None

    def __post_init__(self) -> None:
        if self.source not in ("ybc", "mist"):
            raise ValueError("source must be 'ybc' or 'mist'")
        if not np.isfinite(float(self.mbol_sun)):
            raise ValueError("mbol_sun must be finite")
        available = tuple(self.bc.filter_names)
        if not self.bands:
            raise ValueError("bands must contain at least one band")
        if len(set(self.bands)) != len(self.bands):
            raise ValueError("bands must not contain duplicates")
        missing = [band for band in self.bands if band not in available]
        if missing:
            raise ValueError(
                f"unknown bands for {self.name!r}: {missing}; "
                f"available: {list(available)}"
            )

    @property
    def n_bands(self) -> int:
        """Number of bands exposed by the system."""
        return len(self.bands)

    def resolve_bands(
        self, bands: Sequence[str] | None = None
    ) -> tuple[tuple[str, ...], tuple[int, ...]]:
        """Resolve requested band names to positions in ``bc.filter_names``.

        Parameters
        ----------
        bands : Sequence[str] | None, optional
            Band subset.  ``None`` keeps all system bands.

        Returns
        -------
        names : tuple[str, ...]
            Selected band names in requested order.
        positions : tuple[int, ...]
            Positions of ``names`` along the trailing dimension of ``bc``.

        Raises
        ------
        ValueError
            If a requested band is not part of this system or the selection is
            empty.
        """
        selected = self.bands if bands is None else tuple(str(item) for item in bands)
        if not selected:
            raise ValueError("bands must contain at least one band")
        index_by_name = {name: idx for idx, name in enumerate(self.bc.filter_names)}
        missing = [name for name in selected if name not in index_by_name]
        if missing:
            raise ValueError(
                f"unknown bands for {self.name!r}: {missing}; "
                f"available: {list(self.bands)}"
            )
        return selected, tuple(index_by_name[name] for name in selected)

    def bolometric_corrections(
        self,
        log_teff: npt.ArrayLike,
        log_g: npt.ArrayLike,
        metallicity: npt.ArrayLike,
        *,
        metallicity_kind: MetallicityKind = "feh",
        av: npt.ArrayLike = 0.0,
        alpha_feh: npt.ArrayLike = 0.0,
        rv: npt.ArrayLike = 3.1,
        z_sun: float = DEFAULT_Z_SUN,
        bands: Sequence[str] | None = None,
    ) -> NDArrayFloat:
        """Evaluate bolometric corrections with a common metallicity input.

        Parameters
        ----------
        log_teff : npt.ArrayLike
            Logarithmic effective temperature ``log10(Teff / K)``.
        log_g : npt.ArrayLike
            Logarithmic surface gravity ``log10(g / (cm s^-2))``.
        metallicity : npt.ArrayLike
            Metallicity interpreted as ``[Fe/H]`` or total ``Z`` according to
            ``metallicity_kind``.
        metallicity_kind : {"feh", "z"}, optional
            Convention of ``metallicity``.
        av : npt.ArrayLike, optional
            V-band extinction in magnitudes.
        alpha_feh : npt.ArrayLike, optional
            Alpha-element enhancement ``[alpha/Fe]``; must be zero for YBC.
        rv : npt.ArrayLike, optional
            Total-to-selective extinction ratio; only ``3.1`` is supported by
            YBC tables.
        z_sun : float, optional
            Solar metallicity used to convert between ``[Fe/H]`` and ``Z``.
        bands : Sequence[str] | None, optional
            Optional band subset; defaults to all system bands.

        Returns
        -------
        npt.NDArray[np.floating]
            Bolometric corrections with shape
            ``broadcast_shape + (n_bands,)``.
        """
        kind = _normalize_metallicity_kind(metallicity_kind)
        z_sun_value = _validate_z_sun(z_sun)
        selected, positions = self.resolve_bands(bands)
        met = np.asarray(metallicity, dtype=float)
        if np.any(~np.isfinite(met)):
            raise ValueError("metallicity must be finite")
        if kind == "z" and np.any(met <= 0.0):
            raise ValueError("metallicity Z must be positive")

        if self.source == "ybc":
            alpha_arr = np.asarray(alpha_feh, dtype=float)
            rv_arr = np.asarray(rv, dtype=float)
            if np.any(~np.isfinite(alpha_arr)) or np.any(~np.isfinite(rv_arr)):
                raise ValueError("alpha_feh and rv must be finite")
            if np.any(alpha_arr != 0.0):
                raise ValueError(
                    "YBC bolometric corrections do not take an [alpha/Fe] axis"
                )
            if np.any(~np.isclose(rv_arr, 3.1, rtol=0.0, atol=1.0e-8)):
                raise ValueError("YBC bolometric corrections use Rv = 3.1")
            if kind == "z":
                z_values = met
            else:
                z_values = z_sun_value * np.power(10.0, met)
            values = self.bc.bc(log_teff, log_g, z_values, av)
        else:
            if kind == "feh":
                feh_values = met
            else:
                feh_values = np.log10(met / z_sun_value)
            values = self.bc.bc(
                log_teff,
                log_g,
                feh_values,
                av,
                alpha_feh=alpha_feh,
                rv=rv,
            )

        values_arr = np.asarray(values, dtype=float)
        return values_arr[..., list(positions)]


@dataclass(frozen=True)
class PhotometryResult:
    """Synthetic magnitudes for one or more sets of surface properties.

    Parameters
    ----------
    bands : tuple[str, ...]
        Band names along the trailing ``bc`` dimension.
    bc : npt.NDArray[np.floating]
        Bolometric corrections with shape ``broadcast_shape + (n_bands,)``.
    m_bol : npt.NDArray[np.floating]
        Intrinsic bolometric magnitudes with shape ``broadcast_shape``.
    absolute_magnitudes : dict[str, npt.NDArray[np.floating]]
        Absolute band magnitudes keyed by band name.  Extinction from ``av``
        is included through the BC grid.
    distance_modulus : npt.NDArray[np.floating] | None, optional
        Distance modulus in magnitudes when ``distance_pc`` was supplied.
    apparent_magnitudes : dict[str, npt.NDArray[np.floating]] | None, optional
        Apparent band magnitudes when ``distance_pc`` was supplied.
    """

    bands: tuple[str, ...]
    bc: NDArrayFloat
    m_bol: NDArrayFloat
    absolute_magnitudes: dict[str, NDArrayFloat]
    distance_modulus: NDArrayFloat | None = None
    apparent_magnitudes: dict[str, NDArrayFloat] | None = None


def _jam_filter_names(path: Path) -> tuple[str, ...]:
    """Read the stored filter names from a jam BC archive."""
    if not path.is_file():
        raise FileNotFoundError(f"BC jam file not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        return tuple(str(name) for name in np.asarray(data["filter_names"]).tolist())


def list_bands(
    filter_set: str,
    *,
    source: Literal["ybc", "mist"] = "ybc",
    version: str | None = None,
    release: str = YBC_RELEASE,
    root: str | Path | None = None,
) -> tuple[str, ...]:
    """List the native bands stored for one BC filter set without loading it.

    Parameters
    ----------
    filter_set : str
        Filter system name, for example ``"CSST"`` or ``"LSST"``.
    source : {"ybc", "mist"}, optional
        BC family.
    version : str | None, optional
        MIST BC version; required when ``source="mist"``.
    release : str, optional
        YBC release label.
    root : str | Path | None, optional
        Explicit berliner data root.

    Returns
    -------
    tuple[str, ...]
        Native band names in the order stored by the jam product.

    Raises
    ------
    ValueError
        If ``source`` or ``version`` is invalid.
    FileNotFoundError
        If the jam archive does not exist.
    """
    if source == "ybc":
        path = ybc_jam_path(filter_set, release=release, root=root)
    elif source == "mist":
        if version is None:
            raise ValueError("version is required for MIST BC systems")
        path = mist_bc_jam_path(version, filter_set, root=root)
    else:
        raise ValueError("source must be 'ybc' or 'mist'")
    return _jam_filter_names(path)


def load_photometric_system(
    filter_set: str,
    *,
    source: Literal["ybc", "mist"] = "ybc",
    version: str | None = None,
    release: str = YBC_RELEASE,
    bands: Sequence[str] | None = None,
    root: str | Path | None = None,
    mode: Literal["default", "phoenix_only", "atlas9_only"] = "default",
) -> PhotometricSystem:
    """Load a jam bolometric-correction grid as a photometric system.

    Parameters
    ----------
    filter_set : str
        Filter system name, for example ``"CSST"`` or ``"LSST"``.
    source : {"ybc", "mist"}, optional
        Bolometric-correction family.
    version : str | None, optional
        MIST BC version (for example ``"2.5"``); required for ``source="mist"``.
    release : str, optional
        YBC release label (default ``20211014``).
    bands : Sequence[str] | None, optional
        Optional band subset to expose; defaults to all filters in the grid.
    root : str | Path | None, optional
        Explicit berliner data root.
    mode : {"default", "phoenix_only", "atlas9_only"}, optional
        YBC library-selection mode.

    Returns
    -------
    PhotometricSystem
        Descriptor carrying the BC interpolator and band metadata.

    Raises
    ------
    ValueError
        If the source, version, or requested bands are invalid.
    FileNotFoundError
        If the jam archive is missing.
    """
    if source == "ybc":
        path = ybc_jam_path(filter_set, release=release, root=root)
        bc = load_ybc_jam(path, mode=mode)
        mbol_sun = (
            float(bc.mbol_sun) if np.isfinite(bc.mbol_sun) else YBC_MBOL_SUN_FALLBACK
        )
        system_bands = (
            tuple(bc.filter_names)
            if bands is None
            else tuple(str(name) for name in bands)
        )
        return PhotometricSystem(
            name=filter_set,
            source="ybc",
            filter_set=filter_set,
            bands=system_bands,
            bc=bc,
            mbol_sun=mbol_sun,
            release=release,
        )
    if source == "mist":
        if version is None:
            raise ValueError("version is required for MIST BC systems")
        bc = load_mist_bc(version, filter_set, root=root, filters=bands)
        return PhotometricSystem(
            name=filter_set,
            source="mist",
            filter_set=filter_set,
            bands=tuple(bc.filter_names),
            bc=bc,
            mbol_sun=MIST_MBOL_SUN,
            version=bc.version,
        )
    raise ValueError("source must be 'ybc' or 'mist'")


def bolometric_magnitude(
    log_l: npt.ArrayLike,
    *,
    mbol_sun: float = DEFAULT_MBOL_SUN,
) -> NDArrayFloat:
    """Convert ``log10(L / Lsun)`` to an intrinsic bolometric magnitude.

    Parameters
    ----------
    log_l : npt.ArrayLike
        Logarithmic luminosity in solar units.
    mbol_sun : float, optional
        Solar bolometric magnitude.

    Returns
    -------
    npt.NDArray[np.floating]
        Bolometric magnitude with the shape of ``log_l``.

    Raises
    ------
    ValueError
        If ``mbol_sun`` is not finite.
    """
    if not np.isfinite(float(mbol_sun)):
        raise ValueError("mbol_sun must be finite")
    return float(mbol_sun) - 2.5 * np.asarray(log_l, dtype=float)


def distance_modulus(distance_pc: npt.ArrayLike) -> NDArrayFloat:
    """Compute the distance modulus for distances in parsec.

    Parameters
    ----------
    distance_pc : npt.ArrayLike
        Distance in parsec; must be finite and positive.

    Returns
    -------
    npt.NDArray[np.floating]
        Distance modulus with the shape of ``distance_pc``.

    Raises
    ------
    ValueError
        If any distance is non-finite or non-positive.
    """
    distances = np.asarray(distance_pc, dtype=float)
    if np.any(~np.isfinite(distances)) or np.any(distances <= 0.0):
        raise ValueError("distance_pc must be finite and positive")
    return 5.0 * np.log10(distances / 10.0)


def photometry(
    log_teff: npt.ArrayLike,
    log_g: npt.ArrayLike,
    log_l: npt.ArrayLike,
    metallicity: npt.ArrayLike,
    *,
    system: PhotometricSystem,
    metallicity_kind: MetallicityKind = "feh",
    av: npt.ArrayLike = 0.0,
    alpha_feh: npt.ArrayLike = 0.0,
    rv: npt.ArrayLike = 3.1,
    distance_pc: npt.ArrayLike | None = None,
    z_sun: float = DEFAULT_Z_SUN,
    bands: Sequence[str] | None = None,
) -> PhotometryResult:
    """Compute synthetic absolute and apparent magnitudes from BC grids.

    Parameters
    ----------
    log_teff : npt.ArrayLike
        Logarithmic effective temperature ``log10(Teff / K)``.
    log_g : npt.ArrayLike
        Logarithmic surface gravity ``log10(g / (cm s^-2))``.
    log_l : npt.ArrayLike
        Logarithmic luminosity in solar units.
    metallicity : npt.ArrayLike
        Metallicity as ``[Fe/H]`` or ``Z`` according to ``metallicity_kind``.
    system : PhotometricSystem
        Photometric system and BC grid used for the evaluation.
    metallicity_kind : {"feh", "z"}, optional
        Convention of ``metallicity``.
    av : npt.ArrayLike, optional
        V-band extinction in magnitudes.  Extinction is already encoded in the
        BC grid, so ``absolute_magnitudes`` include it.
    alpha_feh : npt.ArrayLike, optional
        Alpha-element enhancement ``[alpha/Fe]``; must be zero for YBC grids.
    rv : npt.ArrayLike, optional
        Total-to-selective extinction ratio (``3.1`` for YBC).
    distance_pc : npt.ArrayLike | None, optional
        Distance in parsec.  When supplied, apparent magnitudes and the
        distance modulus are returned.
    z_sun : float, optional
        Solar metallicity used for ``[Fe/H]`` <-> ``Z`` conversion.
    bands : Sequence[str] | None, optional
        Optional band subset; defaults to all system bands.

    Returns
    -------
    PhotometryResult
        Structured bolometric corrections and magnitudes.

    Raises
    ------
    ValueError
        If inputs are non-finite, metallicities/distances are non-positive
        where required, or requested bands are unknown.
    """
    selected, _ = system.resolve_bands(bands)
    log_teff_arr = np.asarray(log_teff, dtype=float)
    log_g_arr = np.asarray(log_g, dtype=float)
    log_l_arr = np.asarray(log_l, dtype=float)
    met_arr = np.asarray(metallicity, dtype=float)
    av_arr = np.asarray(av, dtype=float)
    alpha_arr = np.asarray(alpha_feh, dtype=float)
    rv_arr = np.asarray(rv, dtype=float)

    shape = np.broadcast_shapes(
        log_teff_arr.shape,
        log_g_arr.shape,
        log_l_arr.shape,
        met_arr.shape,
        av_arr.shape,
        alpha_arr.shape,
        rv_arr.shape,
    )
    if distance_pc is not None:
        distance_arr = np.asarray(distance_pc, dtype=float)
        shape = np.broadcast_shapes(shape, distance_arr.shape)
    else:
        distance_arr = None

    for name, values in (
        ("log_teff", log_teff_arr),
        ("log_g", log_g_arr),
        ("log_l", log_l_arr),
        ("metallicity", met_arr),
        ("av", av_arr),
        ("alpha_feh", alpha_arr),
        ("rv", rv_arr),
    ):
        if np.any(~np.isfinite(values)):
            raise ValueError(f"{name} must be finite")

    log_teff_b = np.broadcast_to(log_teff_arr, shape)
    log_g_b = np.broadcast_to(log_g_arr, shape)
    log_l_b = np.broadcast_to(log_l_arr, shape)
    met_b = np.broadcast_to(met_arr, shape)
    av_b = np.broadcast_to(av_arr, shape)
    alpha_b = np.broadcast_to(alpha_arr, shape)
    rv_b = np.broadcast_to(rv_arr, shape)

    bc = system.bolometric_corrections(
        log_teff_b,
        log_g_b,
        met_b,
        metallicity_kind=metallicity_kind,
        av=av_b,
        alpha_feh=alpha_b,
        rv=rv_b,
        z_sun=z_sun,
        bands=selected,
    )
    m_bol = bolometric_magnitude(log_l_b, mbol_sun=system.mbol_sun)
    absolute = m_bol[..., None] - bc
    absolute_magnitudes = {
        band: absolute[..., idx] for idx, band in enumerate(selected)
    }

    distance_modulus_values: NDArrayFloat | None = None
    apparent_magnitudes: dict[str, NDArrayFloat] | None = None
    if distance_arr is not None:
        mu = np.broadcast_to(distance_modulus(distance_arr), shape)
        distance_modulus_values = mu
        apparent = absolute + mu[..., None]
        apparent_magnitudes = {
            band: apparent[..., idx] for idx, band in enumerate(selected)
        }

    return PhotometryResult(
        bands=selected,
        bc=np.asarray(bc, dtype=float),
        m_bol=np.asarray(m_bol, dtype=float),
        absolute_magnitudes=absolute_magnitudes,
        distance_modulus=distance_modulus_values,
        apparent_magnitudes=apparent_magnitudes,
    )
