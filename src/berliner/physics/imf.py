"""Common stellar initial mass function (IMF) utilities.

The functions here treat :func:`imf` as the unnormalised number density
``xi(m) = dN/dm`` (up to an arbitrary overall constant).  By default the shape
is rescaled so that ``xi(1 M_sun) == 1``; use ``normalize=False`` for the raw
published shape, or :func:`imf_pdf` / :func:`sample_imf` for normalised
distributions over a mass interval.

Supported built-in IMFs:

* ``salpeter1955`` -- single power law, ``alpha = 2.35``
* ``kroupa2001`` -- continuous three-segment broken power law
* ``chabrier2003`` -- log-normal low-mass part + power-law high-mass tail
* ``broken_power_law`` -- generic continuous broken power law
* ``lognormal`` -- generic log-normal in mass
"""

from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = [
    "available_imfs",
    "imf",
    "imf_cdf",
    "imf_pdf",
    "integrate_imf",
    "sample_imf",
]


def _canonical_kind(kind: str) -> str:
    key = str(kind).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "salpeter": "salpeter1955",
        "salpeter55": "salpeter1955",
        "salpeter1955": "salpeter1955",
        "kroupa": "kroupa2001",
        "kroupa01": "kroupa2001",
        "kroupa2001": "kroupa2001",
        "chabrier": "chabrier2003",
        "chabrier03": "chabrier2003",
        "chabrier2003": "chabrier2003",
        "broken_power_law": "broken_power_law",
        "piecewise_power_law": "broken_power_law",
        "piecewise_powerlaw": "broken_power_law",
        "lognormal": "lognormal",
        "log_normal": "lognormal",
    }
    if key not in aliases:
        valid = ", ".join(sorted(set(aliases.values())))
        raise ValueError(f"unknown IMF kind {kind!r}; available: {valid}")
    return aliases[key]


def available_imfs() -> tuple[str, ...]:
    """Return canonical names of the built-in IMFs."""
    return (
        "salpeter1955",
        "kroupa2001",
        "chabrier2003",
        "broken_power_law",
        "lognormal",
    )


def _scalar_or_array(values: np.ndarray, scalar: bool):
    return values[0] if scalar else values


def _broken_power_law(
    mass: np.ndarray,
    breaks: tuple[float, ...] | list[float],
    alphas: tuple[float, ...] | list[float],
) -> np.ndarray:
    breaks_arr = np.asarray(breaks, dtype=float)
    alphas_arr = np.asarray(alphas, dtype=float)
    if breaks_arr.ndim != 1 or alphas_arr.ndim != 1:
        raise ValueError("breaks and alphas must be 1D sequences")
    if len(breaks_arr) != len(alphas_arr) - 1:
        raise ValueError("need len(breaks) == len(alphas) - 1")
    if np.any(breaks_arr <= 0.0) or np.any(np.diff(breaks_arr) <= 0.0):
        raise ValueError("breaks must be positive and strictly increasing")

    coeffs = [1.0]
    for i, break_mass in enumerate(breaks_arr):
        coeffs.append(
            coeffs[-1] * break_mass ** (alphas_arr[i + 1] - alphas_arr[i])
        )

    scalar = mass.ndim == 0
    values = np.atleast_1d(np.asarray(mass, dtype=float))
    out = np.zeros_like(values)
    edges = np.concatenate(([-np.inf], breaks_arr, [np.inf]))
    positive = values > 0.0
    for i, alpha in enumerate(alphas_arr):
        lo = edges[i]
        hi = edges[i + 1]
        if np.isneginf(lo):
            mask = values < hi
        elif np.isposinf(hi):
            mask = values >= lo
        else:
            mask = (values >= lo) & (values < hi)
        mask &= positive
        out[mask] = coeffs[i] * values[mask] ** (-alpha)
    return _scalar_or_array(out, scalar)


def _salpeter1955(mass: np.ndarray, **params) -> np.ndarray:
    alpha = float(params.pop("alpha", 2.35))
    if params:
        raise TypeError(f"unexpected IMF parameters: {sorted(params)}")
    scalar = mass.ndim == 0
    values = np.atleast_1d(np.asarray(mass, dtype=float))
    out = np.zeros_like(values)
    positive = values > 0.0
    out[positive] = values[positive] ** (-alpha)
    return _scalar_or_array(out, scalar)


def _kroupa2001(mass: np.ndarray, **params) -> np.ndarray:
    alphas = params.pop("alphas", (0.3, 1.3, 2.3))
    breaks = params.pop("breaks", (0.08, 0.5))
    if params:
        raise TypeError(f"unexpected IMF parameters: {sorted(params)}")
    return _broken_power_law(mass, breaks=breaks, alphas=alphas)


def _chabrier2003(mass: np.ndarray, **params) -> np.ndarray:
    m_c = float(params.pop("m_c", 0.08))
    sigma = float(params.pop("sigma", 0.69))
    alpha = float(params.pop("alpha", 2.3))
    m_break = float(params.pop("m_break", 1.0))
    if params:
        raise TypeError(f"unexpected IMF parameters: {sorted(params)}")
    if m_c <= 0.0 or sigma <= 0.0 or m_break <= 0.0:
        raise ValueError("m_c, sigma and m_break must be positive")

    scalar = mass.ndim == 0
    values = np.atleast_1d(np.asarray(mass, dtype=float))
    out = np.zeros_like(values)
    positive = values > 0.0
    vals = values[positive]
    low = 0.158 * np.exp(
        -0.5
        * ((np.log10(vals) - np.log10(m_c)) / sigma) ** 2
    )
    high = 4.43e-2 * vals ** (-alpha)
    out[positive] = np.where(vals <= m_break, low, high)
    return _scalar_or_array(out, scalar)


def _lognormal(mass: np.ndarray, **params) -> np.ndarray:
    m_c = float(params.pop("m_c", 0.22))
    sigma = float(params.pop("sigma", 0.57))
    if params:
        raise TypeError(f"unexpected IMF parameters: {sorted(params)}")
    if m_c <= 0.0 or sigma <= 0.0:
        raise ValueError("m_c and sigma must be positive")

    scalar = mass.ndim == 0
    values = np.atleast_1d(np.asarray(mass, dtype=float))
    out = np.zeros_like(values)
    positive = values > 0.0
    vals = values[positive]
    out[positive] = (
        1.0
        / vals
        * np.exp(-0.5 * ((np.log10(vals) - np.log10(m_c)) / sigma) ** 2)
    )
    return _scalar_or_array(out, scalar)


_IMF_FUNCTIONS: dict[str, Callable[..., np.ndarray]] = {
    "salpeter1955": _salpeter1955,
    "kroupa2001": _kroupa2001,
    "chabrier2003": _chabrier2003,
    "broken_power_law": _broken_power_law,
    "lognormal": _lognormal,
}


def _raw_imf(mass, kind: str, **params) -> np.ndarray:
    name = _canonical_kind(kind)
    arr = np.asarray(mass, dtype=float)
    if name == "broken_power_law":
        breaks = params.pop("breaks", (0.08, 0.5))
        alphas = params.pop("alphas", (0.3, 1.3, 2.3))
        if params:
            raise TypeError(f"unexpected IMF parameters: {sorted(params)}")
        return _broken_power_law(arr, breaks=breaks, alphas=alphas)
    return _IMF_FUNCTIONS[name](arr, **dict(params))


def imf(mass, kind: str = "kroupa2001", *, normalize: bool = True, **params):
    """Evaluate an IMF shape ``xi(m) = dN/dm``.

    Parameters
    ----------
    mass:
        Stellar mass (or array of masses) in solar masses.
    kind:
        IMF name or alias, e.g. ``"salpeter"``, ``"kroupa"``,
        ``"chabrier"``, ``"broken_power_law"``, ``"lognormal"``.
    normalize:
        If True, rescale the shape so that ``xi(1 M_sun) == 1``.
    **params:
        Model-specific parameters, e.g. ``alpha``, ``breaks``, ``alphas``,
        ``m_c``, ``sigma``.
    """
    arr = np.asarray(mass, dtype=float)
    scalar = arr.ndim == 0
    values = _raw_imf(arr, kind, **dict(params))
    if normalize:
        reference = _raw_imf(np.array(1.0), kind, **dict(params))
        if reference <= 0.0 or not np.isfinite(reference):
            raise ValueError("cannot normalize IMF at 1 M_sun")
        values = values / reference
    return _scalar_or_array(np.atleast_1d(values), scalar)


def _log_grid(mmin: float, mmax: float, n_grid: int):
    if mmin <= 0.0 or mmax <= mmin:
        raise ValueError("require 0 < mmin < mmax")
    if n_grid < 8:
        raise ValueError("n_grid must be at least 8")
    log_m = np.linspace(np.log10(mmin), np.log10(mmax), int(n_grid))
    return log_m, np.power(10.0, log_m)


def integrate_imf(
    mmin: float,
    mmax: float,
    kind: str = "kroupa2001",
    *,
    n_grid: int = 8192,
    **params,
) -> float:
    """Integrate ``xi(m) dm`` over ``[mmin, mmax]``."""
    log_m, mass = _log_grid(float(mmin), float(mmax), int(n_grid))
    xi = _raw_imf(mass, kind, **dict(params))
    # dm = ln(10) * m * dlog10(m)
    weights = xi * mass
    seg = 0.5 * (weights[:-1] + weights[1:]) * np.diff(log_m)
    return float(np.sum(seg) * np.log(10.0))


def imf_pdf(
    mass,
    mmin: float,
    mmax: float,
    kind: str = "kroupa2001",
    *,
    n_grid: int = 8192,
    **params,
):
    """Normalised IMF probability density ``xi(m) / integral xi dm``."""
    norm = integrate_imf(mmin, mmax, kind, n_grid=n_grid, **params)
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("IMF integral is not positive")
    values = _raw_imf(np.asarray(mass, dtype=float), kind, **dict(params))
    scalar = np.asarray(mass, dtype=float).ndim == 0
    values = np.atleast_1d(values) / norm
    return _scalar_or_array(values, scalar)


def _cdf_arrays(
    mmin: float,
    mmax: float,
    kind: str,
    n_grid: int,
    params: dict,
):
    log_m, mass = _log_grid(float(mmin), float(mmax), int(n_grid))
    xi = _raw_imf(mass, kind, **dict(params))
    weights = xi * mass
    seg = 0.5 * (weights[:-1] + weights[1:]) * np.diff(log_m)
    cdf = np.concatenate(([0.0], np.cumsum(seg)))
    if cdf[-1] <= 0.0 or not np.isfinite(cdf[-1]):
        raise ValueError("IMF integral is not positive")
    cdf /= cdf[-1]
    keep = np.concatenate(([True], np.diff(cdf) > 0.0))
    return log_m[keep], cdf[keep]


def imf_cdf(
    mass,
    mmin: float,
    mmax: float,
    kind: str = "kroupa2001",
    *,
    n_grid: int = 8192,
    **params,
):
    """Cumulative IMF probability up to ``mass`` over ``[mmin, mmax]``."""
    log_m, cdf = _cdf_arrays(float(mmin), float(mmax), kind, int(n_grid), params)
    arr = np.asarray(mass, dtype=float)
    scalar = arr.ndim == 0
    values = np.interp(
        np.log10(np.clip(np.atleast_1d(arr), mmin, mmax)),
        log_m,
        cdf,
    )
    return _scalar_or_array(values, scalar)


def sample_imf(
    n: int,
    mmin: float = 0.1,
    mmax: float = 100.0,
    kind: str = "kroupa2001",
    *,
    seed: int | np.random.Generator | None = None,
    n_grid: int = 8192,
    **params,
) -> np.ndarray:
    """Draw ``n`` stellar masses from an IMF over ``[mmin, mmax]``."""
    n = int(n)
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return np.empty(0, dtype=float)
    log_m, cdf = _cdf_arrays(float(mmin), float(mmax), kind, int(n_grid), params)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    u = rng.random(n)
    return np.power(10.0, np.interp(u, cdf, log_m))
