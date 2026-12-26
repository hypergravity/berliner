"""Versioned MIST-style EEP definition utilities.

The module separates the generic EEP algorithms (primary-anchor detection,
secondary-EEP spacing metric and resampling) from model/version-specific
knowledge (column names, primary-anchor layout, metric configuration).

The ``_bln`` suffix marks berliner canonical EEP definitions that berliner
itself derives or recalibrates; grids shipped with the released EEP rows
unchanged (MIST ``.track.eep`` and the Rosenfield et al. 2016 MATCH rows) keep
their native name without the suffix:

* ``mist_v1.2`` -- MIST v1.2 tracks (native header anchors)
* ``mist_v2.5`` -- MIST v2.5 tracks (native header anchors)
* ``parsec_v1.2s_r16`` -- Rosenfield et al. (2016) MATCH rows kept as shipped
  (EEP = 1-based row number ``1..N``)
* ``parsec_v1.2s_bln`` -- PARSEC v1.2s tracks (derived; degraded metric:
  no LOG_TC/LOG_RHC)
* ``parsec_v2.0_bln`` -- PARSEC v2.0 tracks (derived)
* ``parsec_v1.2s_r16_bln`` -- PARSEC v1.2S + COLIBRI PR16 tracks from
  Rosenfield et al. (2016), re-calibrated onto PARSEC anchors with the
  COLIBRI TP-AGB segment spanning TPAGB (808) to PostAGB (1409)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from berliner.interpolation import PchipCurve

STRICT_ORDER = (
    "PreMS",
    "ZAMS",
    "IAMS",
    "TAMS",
    "RGBTip",
    "ZACHeB",
    "TACHeB",
    "TPAGB",
    "PostAGB",
    "WDCS",
    "END",
)

# Primary anchors shared by the MIST-style conventions up to the tip of the AGB.
BASE_ANCHOR_INDEX = {
    "PreMS": 1,
    "ZAMS": 202,
    "IAMS": 353,
    "TAMS": 454,
    "RGBTip": 605,
    "ZACHeB": 631,
    "TACHeB": 707,
    "TPAGB": 808,
}

# Primary EEP anchor indices taken from MIST v1.2/v2.5 low-mass track headers.
MIST_V12_ANCHOR_INDEX = {
    **BASE_ANCHOR_INDEX,
    "PostAGB": 1409,
    "WDCS": 1710,
}
MIST_V25_ANCHOR_INDEX = {
    **BASE_ANCHOR_INDEX,
    "PostAGB": 1409,
    "WDCS": 1420,
    "END": 1721,
}

# Backward-compatible name: the original module only exposed the first eight
# anchors.  New code should use the versioned specs instead.
MIST_ANCHOR_INDEX = dict(BASE_ANCHOR_INDEX)

G_CM3_G_S2_MSUN = 6.67430e-8 * 1.98847e33


@dataclass(frozen=True)
class EEPMetricConfig:
    """MIST-style secondary-EEP spacing metric weights."""

    teff_scale: float = 2.0
    logl_scale: float = 0.125
    age_scale: float = 1.0
    tc_scale: float = 1.0
    rhoc_scale: float = 1.0
    weight_center_by_xc: bool = False


MIST_V25_METRIC = EEPMetricConfig()
PARSEC_V20_METRIC = MIST_V25_METRIC
# PARSEC v1.2s has no central temperature/density columns, so the metric uses
# only the available Teff/logL/age terms.
PARSEC_V12S_METRIC = EEPMetricConfig(tc_scale=0.0, rhoc_scale=0.0)


@dataclass(frozen=True)
class EEPSpec:
    """EEP convention for one model family/version."""

    name: str
    family: str
    version: str
    columns: Mapping[str, tuple[str, ...]]
    anchors: Mapping[str, int]
    metric: EEPMetricConfig
    iams_xc_threshold: float = 0.30
    hb_local_anchors: Mapping[str, int] | None = None
    hb_global_offset: int | None = None
    reads_header_anchors: bool = False


_MIST_COLUMNS = {
    "mass": ("star_mass",),
    "age": ("star_age",),
    "log_l": ("log_L",),
    "log_teff": ("log_Teff",),
    "log_tc": ("log_center_T",),
    "log_rhoc": ("log_center_Rho",),
    "center_h1": ("center_h1",),
    "center_he4": ("center_he4",),
    "log_g": ("log_g",),
    "he_core_mass": ("he_core_mass",),
    "c_core_mass": ("c_core_mass",),
    "o_core_mass": ("o_core_mass",),
    "center_gamma": ("center_gamma",),
    "phase": ("phase",),
}

_PARSEC_V20_COLUMNS = {
    "mass": ("MASS",),
    "age": ("AGE",),
    "log_l": ("LOG_L",),
    "log_teff": ("LOG_TE",),
    "log_tc": ("LOG_TC",),
    "log_rhoc": ("LOG_RHC",),
    "center_h1": ("XH1_CEN",),
    "center_he4": ("XHE4_CEN",),
    "radius": ("RSTAR",),
    "q_hel": ("QHEL",),
    "q_carox": ("QCAROX",),
}

_PARSEC_V12S_COLUMNS = {
    "mass": ("MASS",),
    "age": ("AGE",),
    "log_l": ("LOG_L",),
    "log_teff": ("LOG_TE",),
    "log_radius": ("LOG_R",),
    "center_h1": ("H_CEN",),
    "center_he4": ("HE_CEN",),
    "he_core_mass": ("M_CORE_HE",),
    "c_core_mass": ("M_CORE_C",),
    "phase": ("PHASE",),
}

_PARSEC_HB_LOCAL_ANCHORS = {"ZACHeB": 1, "TACHeB": 77, "TPAGB": 178}
HB_GLOBAL_EEP_OFFSET = 630  # local EEP 1 -> global MIST EEP 631

# Rosenfield et al. (2016) tracks add a COLIBRI TP-AGB segment after the
# PARSEC TPAGB anchor.  The released COLIBRI track ends at FIN in the same
# physical state as the MIST v2.5 PostAGB anchor, so the R16 convention keeps
# the standard primary anchors and extends TPAGB -> PostAGB (808 -> 1409).
_PARSEC_R16_ANCHORS = {**BASE_ANCHOR_INDEX, "PostAGB": 1409}
_PARSEC_R16_COLUMNS = {
    "mass": ("MASS", "Mass"),
    "age": ("AGE",),
    "log_l": ("LOG_L",),
    "log_teff": ("LOG_TE",),
    "log_g": ("LOG_G",),
    "log_radius": ("LOG_R",),
    "c_over_o": ("C_OVER_O", "C/O"),
}

# MIST tracks ship with their native EEP rows; berliner has not re-derived
# them yet, so the spec keeps the native name without the ``_bln`` suffix.
MIST_V12_SPEC = EEPSpec(
    name="mist_v1.2",
    family="mist",
    version="1.2",
    columns=_MIST_COLUMNS,
    anchors=MIST_V12_ANCHOR_INDEX,
    metric=MIST_V25_METRIC,
    iams_xc_threshold=0.35,
    reads_header_anchors=True,
)

MIST_V25_SPEC = EEPSpec(
    name="mist_v2.5",
    family="mist",
    version="2.5",
    columns=_MIST_COLUMNS,
    anchors=MIST_V25_ANCHOR_INDEX,
    metric=MIST_V25_METRIC,
    iams_xc_threshold=0.35,
    reads_header_anchors=True,
)

# Rosenfield et al. (2016) MATCH tracks ship as equally spaced EEP rows; the
# native grid keeps them unchanged with EEP = 1-based row number (1..N).
PARSEC_V12S_R16_NATIVE_ANCHORS = {
    "PreMS": 1,
    "ZAMS": 201,
    "IAMS": 401,
    "TAMS": 601,
    "RGBTip": 1101,
    "ZACHeB": 1131,
    "TACHeB": 1631,
    "TPAGB": 1731,
    "PostAGB": 1930,
}
PARSEC_V12S_R16_NATIVE_SPEC = EEPSpec(
    name="parsec_v1.2s_r16",
    family="parsec",
    version="1.2s_r16",
    columns=_PARSEC_R16_COLUMNS,
    anchors=PARSEC_V12S_R16_NATIVE_ANCHORS,
    metric=PARSEC_V12S_METRIC,
    iams_xc_threshold=0.30,
    hb_local_anchors=_PARSEC_HB_LOCAL_ANCHORS,
    hb_global_offset=HB_GLOBAL_EEP_OFFSET,
)

PARSEC_V12S_SPEC = EEPSpec(
    name="parsec_v1.2s_bln",
    family="parsec",
    version="1.2s",
    columns=_PARSEC_V12S_COLUMNS,
    anchors=BASE_ANCHOR_INDEX,
    metric=PARSEC_V12S_METRIC,
    iams_xc_threshold=0.30,
    hb_local_anchors=_PARSEC_HB_LOCAL_ANCHORS,
    hb_global_offset=HB_GLOBAL_EEP_OFFSET,
)

PARSEC_V20_SPEC = EEPSpec(
    name="parsec_v2.0_bln",
    family="parsec",
    version="2.0",
    columns=_PARSEC_V20_COLUMNS,
    anchors=BASE_ANCHOR_INDEX,
    metric=PARSEC_V20_METRIC,
    iams_xc_threshold=0.30,
    hb_local_anchors=_PARSEC_HB_LOCAL_ANCHORS,
    hb_global_offset=HB_GLOBAL_EEP_OFFSET,
)

PARSEC_V12S_R16_SPEC = EEPSpec(
    name="parsec_v1.2s_r16_bln",
    family="parsec",
    version="1.2s_r16",
    columns=_PARSEC_R16_COLUMNS,
    anchors=_PARSEC_R16_ANCHORS,
    metric=PARSEC_V12S_METRIC,
    iams_xc_threshold=0.30,
    hb_local_anchors=_PARSEC_HB_LOCAL_ANCHORS,
    hb_global_offset=HB_GLOBAL_EEP_OFFSET,
)

_EEP_SPECS = {
    spec.name: spec
    for spec in (
        MIST_V12_SPEC,
        MIST_V25_SPEC,
        PARSEC_V12S_R16_NATIVE_SPEC,
        PARSEC_V12S_SPEC,
        PARSEC_V20_SPEC,
        PARSEC_V12S_R16_SPEC,
    )
}

# Legacy alias spellings resolve to the native specs; canonical berliner
# outputs are the ``*_bln`` names, and the raw R16 grid keeps ``parsec_v1.2s_r16``.
_EEP_SPEC_ALIASES = {
    "mist_1.2": MIST_V12_SPEC,
    "mistv1.2": MIST_V12_SPEC,
    "mist_v1.2_bln": MIST_V12_SPEC,
    "mist_2.5": MIST_V25_SPEC,
    "mistv2.5": MIST_V25_SPEC,
    "mist_v2.5_bln": MIST_V25_SPEC,
    "parsec_v1.2s": PARSEC_V12S_SPEC,
    "parsec_1.2s": PARSEC_V12S_SPEC,
    "parsecv1.2s": PARSEC_V12S_SPEC,
    "parsec_v2.0": PARSEC_V20_SPEC,
    "parsec_2.0": PARSEC_V20_SPEC,
    "parsecv2.0": PARSEC_V20_SPEC,
    "parsec_v1.2s_r16_bln": PARSEC_V12S_R16_SPEC,
    "parsec_v12s_r16": PARSEC_V12S_R16_SPEC,
    "parsec_1.2s_r16": PARSEC_V12S_R16_SPEC,
    "parsec_r16": PARSEC_V12S_R16_SPEC,
    "rosenfield2016": PARSEC_V12S_R16_SPEC,
    "rosenfield2016_native": PARSEC_V12S_R16_NATIVE_SPEC,
    "parsec_v1.2s_r16_native": PARSEC_V12S_R16_NATIVE_SPEC,
    "parsec_v1.2s_r16": PARSEC_V12S_R16_NATIVE_SPEC,
}

# Raw column-name union used only for legacy calls that do not pass a spec.
_GENERIC_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {}
for _spec in _EEP_SPECS.values():
    for _key, _names in _spec.columns.items():
        _GENERIC_COLUMN_ALIASES[_key] = tuple(
            dict.fromkeys((*_GENERIC_COLUMN_ALIASES.get(_key, ()), *_names))
        )


def get_eep_spec(name: str) -> EEPSpec:
    """Return a versioned EEP convention by name or alias."""
    key = name.strip().lower().replace("-", "_")
    if key in _EEP_SPECS:
        return _EEP_SPECS[key]
    spec = _EEP_SPEC_ALIASES.get(key)
    if spec is None:
        valid = ", ".join(sorted(_EEP_SPECS))
        raise KeyError(f"unknown EEP spec {name!r}; available: {valid}")
    return spec


def get_mist_spec(version: str) -> EEPSpec:
    """Return the MIST EEP convention for a version string (e.g. ``"1.2"``)."""
    key = f"mist_v{str(version).strip().lstrip('vV')}"
    return get_eep_spec(key)


def _get_column(
    columns: Mapping[str, np.ndarray],
    key: str,
    spec: EEPSpec | None = None,
) -> np.ndarray | None:
    if key in columns:
        return np.asarray(columns[key], dtype=float)
    if spec is not None:
        names = spec.columns.get(key, ())
    else:
        names = _GENERIC_COLUMN_ALIASES.get(key, ())
    for alias in names:
        if alias in columns:
            return np.asarray(columns[alias], dtype=float)
    return None


def _require_column(
    columns: Mapping[str, np.ndarray],
    key: str,
    spec: EEPSpec | None = None,
) -> np.ndarray:
    value = _get_column(columns, key, spec)
    if value is None:
        raise KeyError(f"required track column {key!r} not found")
    return value


def _radius_cm(
    columns: Mapping[str, np.ndarray],
    spec: EEPSpec | None = None,
) -> np.ndarray | None:
    radius = _get_column(columns, "radius", spec)
    if radius is not None:
        return radius
    log_radius = _get_column(columns, "log_radius", spec)
    if log_radius is not None:
        return np.power(10.0, log_radius)
    return None


def _log_g(
    columns: Mapping[str, np.ndarray],
    spec: EEPSpec | None = None,
) -> np.ndarray:
    log_g = _get_column(columns, "log_g", spec)
    if log_g is not None:
        return log_g
    mass = _require_column(columns, "mass", spec)
    radius = _radius_cm(columns, spec)
    if radius is None:
        raise KeyError(
            "required track column 'log_g' or 'radius'/'log_radius' not found"
        )
    return np.log10(G_CM3_G_S2_MSUN * mass / (radius * radius))


def _he_core_mass(
    columns: Mapping[str, np.ndarray],
    spec: EEPSpec | None = None,
) -> np.ndarray | None:
    value = _get_column(columns, "he_core_mass", spec)
    if value is not None:
        return value
    q = _get_column(columns, "q_hel", spec)
    if q is None:
        return None
    return q * _require_column(columns, "mass", spec)


def _co_core_mass(
    columns: Mapping[str, np.ndarray],
    spec: EEPSpec | None = None,
) -> np.ndarray | None:
    c_core = _get_column(columns, "c_core_mass", spec)
    if c_core is not None:
        o_core = _get_column(columns, "o_core_mass", spec)
        return c_core + o_core if o_core is not None else c_core
    q = _get_column(columns, "q_carox", spec)
    if q is None:
        return None
    return q * _require_column(columns, "mass", spec)


def compute_metric_distance(
    columns: Mapping[str, np.ndarray],
    config: EEPMetricConfig | None = None,
    *,
    spec: EEPSpec | None = None,
) -> np.ndarray:
    """Cumulative MIST-style distance along a track.

    Terms whose scale is zero are skipped, which lets conventions without
    central temperature/density columns reuse the same metric code.
    """
    if config is None:
        config = spec.metric if spec is not None else MIST_V25_METRIC

    arrays: list[np.ndarray] = []
    log_teff = None
    log_l = None
    log_tc = None
    log_rhoc = None
    log_age = None

    if config.teff_scale != 0.0:
        log_teff = _require_column(columns, "log_teff", spec)
        arrays.append(log_teff)
    if config.logl_scale != 0.0:
        log_l = _require_column(columns, "log_l", spec)
        arrays.append(log_l)
    if config.age_scale != 0.0:
        age = _require_column(columns, "age", spec)
        log_age = np.log10(np.clip(age, 1.0, None))
        arrays.append(log_age)
    if config.tc_scale != 0.0:
        log_tc = _require_column(columns, "log_tc", spec)
        arrays.append(log_tc)
    if config.rhoc_scale != 0.0:
        log_rhoc = _require_column(columns, "log_rhoc", spec)
        arrays.append(log_rhoc)

    if arrays:
        n = arrays[0].shape[0]
    else:
        n = len(next(iter(columns.values())))
    if n < 2:
        return np.zeros(n, dtype=float)

    if config.weight_center_by_xc:
        xc = _require_column(columns, "center_h1", spec)
        xc_max = max(float(np.nanmax(xc)), 1.0e-300)
        weight = np.clip(xc[1:] / xc_max, 0.0, None)
    else:
        weight = np.ones(n - 1, dtype=float)

    terms = np.zeros(n - 1, dtype=float)
    if log_teff is not None:
        terms += config.teff_scale * np.diff(log_teff) ** 2
    if log_l is not None:
        terms += config.logl_scale * np.diff(log_l) ** 2
    if log_tc is not None:
        terms += weight * config.tc_scale * np.diff(log_tc) ** 2
    if log_rhoc is not None:
        terms += weight * config.rhoc_scale * np.diff(log_rhoc) ** 2
    if log_age is not None:
        terms += config.age_scale * np.diff(log_age) ** 2
    ds = np.sqrt(np.maximum(terms, 0.0))
    return np.concatenate(([0.0], np.cumsum(ds)))


def detect_primary_events(
    columns: Mapping[str, np.ndarray],
    *,
    spec: EEPSpec | None = None,
) -> dict[str, int]:
    """Detect MIST-style primary events on a single continuous track.

    Returns zero-based row indices.  Events that cannot be detected are set to
    ``-1`` so callers can decide whether to truncate or use an external anchor.
    """
    logtc = _get_column(columns, "log_tc", spec)
    xc = _require_column(columns, "center_h1", spec)
    yc = _require_column(columns, "center_he4", spec)
    logl = _require_column(columns, "log_l", spec)
    log_g = _log_g(columns, spec)
    n = log_g.shape[0]

    if logtc is not None:
        prems_candidates = np.flatnonzero(logtc >= 5.0)
        prems = int(prems_candidates[0]) if prems_candidates.size else 0
    else:
        prems = 0

    xmax = float(xc[prems])
    burned = np.flatnonzero(xc[prems:] < xmax - 1.0e-3)
    zams_end = prems + int(burned[0]) if burned.size else n - 1
    search_end = max(zams_end, prems + 1)
    zams = prems + int(np.argmax(log_g[prems:search_end]))

    iams_threshold = spec.iams_xc_threshold if spec is not None else 0.30
    iams_candidates = np.flatnonzero(xc[zams:] <= iams_threshold)
    iams = zams + int(iams_candidates[0]) if iams_candidates.size else -1
    tams_start = iams if iams >= 0 else zams
    tams_candidates = np.flatnonzero(xc[tams_start:] <= 1.0e-12)
    tams = tams_start + int(tams_candidates[0]) if tams_candidates.size else -1

    rgbtip = -1
    if tams >= 0:
        y_ref = float(np.nanmax(yc[tams:]))
        rgb_valid = np.flatnonzero(yc[tams:] >= y_ref - 0.01)
        if rgb_valid.size:
            rgbtip = tams + int(rgb_valid[np.argmax(logl[tams:][rgb_valid])])

    zacheb = -1
    tacheb = -1
    tpagb = -1
    postagb = -1
    wdcs = -1
    he_core = _he_core_mass(columns, spec)
    c_core = _co_core_mass(columns, spec)
    if rgbtip >= 0:
        if logtc is not None:
            valid = np.flatnonzero(yc[rgbtip:] >= yc[rgbtip] - 0.03)
            if valid.size:
                zacheb = rgbtip + int(valid[np.argmin(logtc[rgbtip:][valid])])
        else:
            drop = np.flatnonzero(yc[rgbtip:] <= yc[rgbtip] - 0.01)
            zacheb = rgbtip + int(drop[0]) if drop.size else -1
        if zacheb >= 0:
            he_candidates = np.flatnonzero(yc[zacheb:] <= 1.0e-4)
            tacheb = zacheb + int(he_candidates[0]) if he_candidates.size else -1
        if tacheb >= 0 and he_core is not None and c_core is not None:
            tpagb_candidates = np.flatnonzero(
                (he_core[tacheb:] - c_core[tacheb:]) <= 0.1
            )
            tpagb = (
                tacheb + int(tpagb_candidates[0])
                if tpagb_candidates.size
                else -1
            )
        if tpagb >= 0 and he_core is not None and c_core is not None:
            mass = _get_column(columns, "mass", spec)
            if mass is not None:
                co_frac = np.divide(
                    c_core, mass, out=np.zeros_like(c_core), where=mass > 0
                )
                post_candidates = np.flatnonzero(co_frac[tpagb:] >= 0.8)
                if post_candidates.size:
                    postagb = tpagb + int(post_candidates[0])
            gamma = _get_column(columns, "center_gamma", spec)
            if postagb >= 0 and gamma is not None:
                wd_candidates = np.flatnonzero(gamma[postagb:] >= 100.0)
                if wd_candidates.size:
                    wdcs = postagb + int(wd_candidates[0])

    return {
        "PreMS": prems,
        "ZAMS": zams,
        "IAMS": iams,
        "TAMS": tams,
        "RGBTip": rgbtip,
        "ZACHeB": zacheb,
        "TACHeB": tacheb,
        "TPAGB": tpagb,
        "PostAGB": postagb,
        "WDCS": wdcs,
        "END": -1,
    }


def detect_hb_events(
    columns: Mapping[str, np.ndarray],
    *,
    spec: EEPSpec | None = None,
) -> dict[str, int]:
    """Detect anchors on a PARSEC HB track (starts at ZAHB)."""
    yc = _require_column(columns, "center_he4", spec)
    zacheb = 0
    he_candidates = np.flatnonzero(yc <= 1.0e-4)
    tacheb = int(he_candidates[0]) if he_candidates.size else -1
    tpagb = -1
    if tacheb >= 0:
        he_core = _he_core_mass(columns, spec)
        c_core = _co_core_mass(columns, spec)
        if he_core is not None and c_core is not None:
            tp = np.flatnonzero((he_core[tacheb:] - c_core[tacheb:]) <= 0.1)
            tpagb = tacheb + int(tp[0]) if tp.size else -1
    return {
        "PreMS": -1,
        "ZAMS": -1,
        "IAMS": -1,
        "TAMS": -1,
        "RGBTip": -1,
        "ZACHeB": zacheb,
        "TACHeB": tacheb,
        "TPAGB": tpagb,
        "PostAGB": -1,
        "WDCS": -1,
        "END": -1,
    }


def resample_to_eep(
    columns: Mapping[str, np.ndarray],
    events: Mapping[str, int],
    *,
    anchor_index: Mapping[str, int] | None = None,
    metric: EEPMetricConfig | None = None,
    spec: EEPSpec | None = None,
) -> dict[str, np.ndarray]:
    """Resample track columns onto integer EEP coordinates.

    Segments are defined by consecutive available primary anchors.  Within each
    segment the secondary spacing metric fixes the fractional EEP coordinate,
    and all columns are interpolated linearly onto integer EEPs, matching the
    native MIST ``make_eep`` convention.
    """
    if anchor_index is None:
        anchor_index = spec.anchors if spec is not None else MIST_ANCHOR_INDEX
    if metric is None:
        metric = spec.metric if spec is not None else MIST_V25_METRIC

    ordered = []
    last_index = -1
    for name in STRICT_ORDER:
        idx = int(events.get(name, -1))
        anchor = anchor_index.get(name)
        if idx < 0 or anchor is None:
            continue
        if idx < last_index:
            continue
        ordered.append((name, idx, int(anchor)))
        last_index = idx

    if len(ordered) < 2:
        raise ValueError("at least two valid primary anchors are required")

    first_idx = ordered[0][1]

    out_parts: dict[str, list[np.ndarray]] = {key: [] for key in columns}
    if ordered[0][2] > 1:
        prefix_eep = np.arange(1, ordered[0][2], dtype=float)
        for key, values in columns.items():
            out_parts[key].append(
                np.full(prefix_eep.shape[0], values[first_idx], dtype=float)
            )
    out_eep_parts: list[np.ndarray] = []

    for i, (left, right) in enumerate(zip(ordered[:-1], ordered[1:])):
        lo_idx = left[1]
        hi_idx = right[1]
        lo_eep = left[2]
        hi_eep = right[2]
        if lo_eep == hi_eep:
            continue
        grid = np.arange(lo_eep, hi_eep + 1, dtype=float)
        if i > 0:
            grid = grid[1:]
        out_eep_parts.append(grid)

        if hi_idx == lo_idx:
            for key, values in columns.items():
                out_parts[key].append(
                    np.full(grid.shape[0], np.asarray(values)[lo_idx], dtype=float)
                )
            continue

        seg = {}
        for key, values in columns.items():
            seg[key] = np.asarray(values[lo_idx : hi_idx + 1], dtype=float)

        dist = compute_metric_distance(seg, metric, spec=spec)
        if not np.isfinite(dist[-1]) or dist[-1] <= dist[0]:
            u = np.linspace(0.0, 1.0, hi_idx - lo_idx + 1)
        else:
            u = (dist - dist[0]) / (dist[-1] - dist[0])

        eep_coord = lo_eep + (hi_eep - lo_eep) * u
        for key, values in seg.items():
            out_parts[key].append(np.interp(grid, eep_coord, values))

    result = {key: np.concatenate(parts) for key, parts in out_parts.items()}
    result["eep"] = np.concatenate(out_eep_parts)
    return result


def age_to_eep(
    eep: npt.ArrayLike,
    age: npt.ArrayLike,
    target_age: npt.ArrayLike,
    *,
    age_coordinate: Literal["log_age", "age"] = "log_age",
    interpolation: Literal["pchip", "linear"] = "pchip",
    bounds_error: bool = False,
    fill_value: float = np.nan,
) -> npt.NDArray[np.float64]:
    """Invert a track ``age(eep)`` relation at one or more target ages.

    Parameters
    ----------
    eep : npt.ArrayLike
        Monotonically increasing EEP coordinates with shape ``(..., n_eep)``.
    age : npt.ArrayLike
        Non-negative, non-decreasing ages in years, broadcastable to ``eep``.
    target_age : npt.ArrayLike
        Target ages in years, broadcastable to ``eep.shape[:-1]``.
    age_coordinate : {"log_age", "age"}, optional
        Interpolate in ``log10(age / yr)`` (default) or linearly in age.
    interpolation : {"pchip", "linear"}, optional
        Interpolation scheme.  ``"pchip"`` (default) gives a smooth,
        shape-preserving inverse; ``"linear"`` reproduces the piecewise-linear
        convention.
    bounds_error : bool, optional
        If ``True``, raise ``ValueError`` for target ages outside the track
        age range.  Otherwise those entries are set to ``fill_value``.
    fill_value : float, optional
        Value used for out-of-range target ages when ``bounds_error`` is
        ``False``.

    Returns
    -------
    npt.NDArray[np.float64]
        EEP coordinates at ``target_age`` with shape
        ``broadcast(eep.shape[:-1], np.shape(target_age))``.

    Raises
    ------
    ValueError
        If arrays are malformed, ages or EEPs are non-monotonic, or a target
        age is outside the track range with ``bounds_error=True``.

    Notes
    -----
    Duplicate ages along a track (for example the nearly constant-age
    post-main-sequence segments) are allowed; an exact match selects the first
    EEP with that age.  For ``age_coordinate="log_age"``, track ages at or
    below one year are clipped to ``log10(1) = 0`` before inverting, matching
    the isochrone synthesis convention.
    """
    if age_coordinate not in ("log_age", "age"):
        raise ValueError("age_coordinate must be 'log_age' or 'age'")
    if interpolation not in ("pchip", "linear"):
        raise ValueError("interpolation must be 'pchip' or 'linear'")

    eep_arr = np.asarray(eep, dtype=float)
    age_arr = np.asarray(age, dtype=float)
    if eep_arr.ndim < 1 or age_arr.ndim < 1:
        raise ValueError("eep and age must have at least one dimension")
    try:
        eep_arr, age_arr = np.broadcast_arrays(eep_arr, age_arr)
    except ValueError as exc:
        raise ValueError("eep and age must be broadcastable to the same shape") from exc
    if np.any(~np.isfinite(eep_arr)) or np.any(~np.isfinite(age_arr)):
        raise ValueError("eep and age must be finite")
    if np.any(np.diff(eep_arr, axis=-1) <= 0.0):
        raise ValueError("eep must be strictly increasing along the last axis")
    if np.any(age_arr < 0.0):
        raise ValueError("age must be non-negative")
    if np.any(np.diff(age_arr, axis=-1) < 0.0):
        raise ValueError("age must be non-decreasing along the last axis")

    target_arr = np.asarray(target_age, dtype=float)
    if np.any(~np.isfinite(target_arr)):
        raise ValueError("target_age must be finite")
    if age_coordinate == "log_age" and np.any(target_arr <= 0.0):
        raise ValueError("target_age must be positive for log_age interpolation")
    if age_coordinate == "age" and np.any(target_arr < 0.0):
        raise ValueError("target_age must be non-negative")

    if age_coordinate == "log_age":
        coord = np.log10(np.clip(age_arr, 1.0, None))
        target_coord = np.log10(target_arr)
    else:
        coord = age_arr
        target_coord = target_arr

    lead_shape = np.broadcast_shapes(eep_arr.shape[:-1], target_arr.shape)
    n_eep = int(eep_arr.shape[-1])
    coord_b = np.broadcast_to(coord, lead_shape + (n_eep,))
    eep_b = np.broadcast_to(eep_arr, lead_shape + (n_eep,))
    age_b = np.broadcast_to(age_arr, lead_shape + (n_eep,))
    target_b = np.broadcast_to(target_coord, lead_shape)

    n_rows = int(np.prod(lead_shape, dtype=int)) if lead_shape else 1
    coord_flat = coord_b.reshape(n_rows, n_eep)
    eep_flat = eep_b.reshape(n_rows, n_eep)
    age_flat = age_b.reshape(n_rows, n_eep)
    target_flat = target_b.reshape(n_rows)
    out = np.full(n_rows, float(fill_value), dtype=float)

    for row_idx in range(n_rows):
        row_coord = coord_flat[row_idx]
        target = float(target_flat[row_idx])
        if target < row_coord[0] or target > row_coord[-1]:
            if bounds_error:
                raise ValueError(
                    "target_age outside track age range "
                    f"[{age_flat[row_idx, 0]:g}, {age_flat[row_idx, -1]:g}] yr"
                )
            continue
        if interpolation == "pchip":
            curve = PchipCurve(eep_flat[row_idx], row_coord)
            out[row_idx] = float(curve.invert(target))
            continue
        hi = int(np.searchsorted(row_coord, target, side="left"))
        if hi < n_eep and row_coord[hi] == target:
            lo = hi
            fraction = 0.0
        else:
            lo = hi - 1
            span = row_coord[hi] - row_coord[lo]
            fraction = 0.0 if span <= 0.0 else (target - row_coord[lo]) / span
        out[row_idx] = eep_flat[row_idx, lo] + fraction * (
            eep_flat[row_idx, hi] - eep_flat[row_idx, lo]
        )
    return out.reshape(lead_shape)


def parse_mist_header_anchors(line: str) -> list[int]:
    """Parse the 1-based anchor list from a MIST ``# EEPs:`` header line."""
    text = line.split("EEPs:", 1)[1] if "EEPs:" in line else line
    return [int(token) for token in text.replace("#", "").split()]


def events_from_header_anchors(anchor_indices: Sequence[int]) -> dict[str, int]:
    """Map MIST header EEP positions to zero-based primary event rows.

    MIST track headers list anchors in ``STRICT_ORDER`` order and truncate the
    list when a track stops early (e.g. four anchors for VLMS tracks, eight for
    high-mass tracks).
    """
    anchors = [int(v) for v in anchor_indices]
    if len(anchors) > len(STRICT_ORDER):
        raise ValueError(
            f"header provides {len(anchors)} anchors; expected <= {len(STRICT_ORDER)}"
        )
    events = {name: -1 for name in STRICT_ORDER}
    previous = 0
    for i, anchor in enumerate(anchors):
        if anchor <= previous:
            raise ValueError("header EEP anchors must be strictly increasing")
        events[STRICT_ORDER[i]] = anchor - 1
        previous = anchor
    return events


def validate_primary_events(
    columns: Mapping[str, np.ndarray],
    events: Mapping[str, int],
    *,
    spec: EEPSpec | None = None,
) -> list[str]:
    """Return physical-consistency warnings for a set of primary anchors."""
    issues: list[str] = []
    n = len(next(iter(columns.values())))
    previous = -1
    for name in STRICT_ORDER:
        idx = int(events.get(name, -1))
        if idx < -1:
            issues.append(f"{name}: invalid negative index {idx}")
            continue
        if idx < 0:
            continue
        if idx >= n:
            issues.append(f"{name}: row {idx + 1} outside track ({n} rows)")
            continue
        if idx <= previous:
            issues.append(f"{name}: not strictly after previous anchor")
        previous = idx

    def _row(name: str, key: str) -> tuple[int, np.ndarray] | None:
        idx = int(events.get(name, -1))
        if idx < 0 or idx >= n:
            return None
        values = _get_column(columns, key, spec)
        if values is None or idx >= len(values):
            return None
        return idx, values

    item = _row("IAMS", "center_h1")
    if item is not None:
        idx, values = item
        if not 0.10 <= float(values[idx]) <= 0.60:
            issues.append(
                f"IAMS: center_h1={float(values[idx]):.3g} outside [0.1, 0.6]"
            )

    item = _row("TAMS", "center_h1")
    if item is not None and int(events.get("RGBTip", -1)) >= 0:
        idx, values = item
        if float(values[idx]) > 1.0e-6:
            issues.append(
                f"TAMS: center_h1={float(values[idx]):.3g} is not exhausted"
            )

    item = _row("ZACHeB", "center_he4")
    if item is not None:
        idx, values = item
        if float(values[idx]) < 0.5:
            issues.append(
                f"ZACHeB: center_he4={float(values[idx]):.3g} is too low"
            )

    for name in ("TACHeB", "TPAGB"):
        item = _row(name, "center_he4")
        if item is not None:
            idx, values = item
            if float(values[idx]) > 0.05:
                issues.append(
                    f"{name}: center_he4={float(values[idx]):.3g} is not low"
                )

    return issues
