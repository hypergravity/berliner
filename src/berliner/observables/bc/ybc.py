"""YBC bolometric-correction tables as a multi-patch interpolator.

This module loads the publicly distributed YBC normal (non-rotating) tables
(Chen et al. 2019, A&A 632, A105) and organises them into a
:class:`~berliner.interpolation.patch_grid.PatchGridInterpolator`.

Each FITS table of a filter set becomes one :class:`Patch` with local axes
``(logTeff, logg, Av)`` (``logRt`` replaces ``logg`` for PoWR tables) and a
trailing filter axis.  A :class:`YBCWeightPolicy` implements the library
selection and blending rules from the YBC interpolation code, including
metallicity and Av interpolation, and is attached to the overall patch grid.

Notes
-----
The public YBC C implementation contains a few known defects (for example the
PoWR WN/WC and Koester hard-coded table offsets and the inverted WM-basic
``Mdot`` ramp direction).  The default policy here uses explicit label lookups
and the physically intended ramp directions; it is not bug-for-bug compatible
with that code snapshot.
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
from astropy.io import fits

from berliner.interpolation import Patch, PatchGridInterpolator

NDArrayFloat = npt.NDArray[np.floating]
NDArrayInt = npt.NDArray[np.int64]

YBC_DEFAULT_LIST = "Avodonnell94Rv3.1YBC.list"
YBC_JAM_SCHEMA_VERSION = 1

# Global query coordinate columns shared by all YBC patches and the policy.
YBC_COORDINATES = (
    "log_teff",
    "log_g",
    "log_rt",
    "av",
    "log_z",
    "log_mdot",
    "x",
    "y",
    "xc",
    "xo",
    "xn",
)
(
    LOG_TEFF_INDEX,
    LOG_G_INDEX,
    LOG_RT_INDEX,
    AV_INDEX,
    LOG_Z_INDEX,
    LOG_MDOT_INDEX,
    X_INDEX,
    Y_INDEX,
    XC_INDEX,
    XO_INDEX,
    XN_INDEX,
) = range(len(YBC_COORDINATES))
YBC_INPUT_NDIM = len(YBC_COORDINATES)

# Library labels used by the YBC list files.
LABEL_COMARCS_C = -2
LABEL_COMARCS_M = -1
LABEL_PHOENIX = 0
LABEL_ATLAS9 = 1
LABEL_WM_1E7 = 2
LABEL_WM_1E6 = 3
LABEL_WM_1E5 = 4
LABEL_POWR_WN = 5
LABEL_POWR_WC = 6
LABEL_KOESTER = 10
LABEL_UNUSED = -99

# Transition-region boundaries (temperatures in K, logg in dex).
TEFF_PHOENIX_KURUCZ_SUB = 5500.0
TEFF_PHOENIX_KURUCZ_UP = 6500.0
TEFF_PHOENIX_COMARCS_SUB = 4550.0
TEFF_PHOENIX_COMARCS_UP = 4850.0
LOGG_PHOENIX_COMARCS_SUB = 1.5
LOGG_PHOENIX_COMARCS_UP = 2.0
LOG_TEFF_PHOENIX_KURUCZ_SUB = float(np.log10(TEFF_PHOENIX_KURUCZ_SUB))
LOG_TEFF_PHOENIX_KURUCZ_UP = float(np.log10(TEFF_PHOENIX_KURUCZ_UP))
LOG_TEFF_PHOENIX_COMARCS_SUB = float(np.log10(TEFF_PHOENIX_COMARCS_SUB))
LOG_TEFF_PHOENIX_COMARCS_UP = float(np.log10(TEFF_PHOENIX_COMARCS_UP))

# Solar-scaled PARSEC abundance defaults for missing chemistry columns.
Y_SOLAR_PHOT = 0.2485
DY_DZ = 1.78
XC_OVER_Z = 2.774e-3 / 0.01524
XO_OVER_Z = 6.721e-3 / 0.01524
XN_OVER_Z = 7.407e-4 / 0.01524

POWR_Z_BOUNDARIES = (0.001, 0.002, 0.005, 0.02)

_EXPECTED_PARAM_COUNTS = {
    LABEL_COMARCS_C: 4,
    LABEL_COMARCS_M: 3,
    LABEL_PHOENIX: 3,
    LABEL_ATLAS9: 3,
    LABEL_WM_1E7: 3,
    LABEL_WM_1E6: 3,
    LABEL_WM_1E5: 3,
    LABEL_POWR_WN: 7,
    LABEL_POWR_WC: 7,
    LABEL_KOESTER: 3,
}
_NORMAL_Z_LABELS = (
    LABEL_COMARCS_M,
    LABEL_PHOENIX,
    LABEL_ATLAS9,
    LABEL_WM_1E7,
    LABEL_WM_1E6,
    LABEL_WM_1E5,
)


@dataclass(frozen=True)
class YBCTableInfo:
    """Metadata parsed from one entry of a YBC ``.list`` file.

    Parameters
    ----------
    patch_id : int
        Position of the table in the list file; also the patch ID used by
        the weight policy.
    block_id : int
        Zero-based index of the library block in the list file.
    label : int
        YBC library label (``-2`` C stars, ``-1`` COMARCS M, ``0`` Phoenix,
        ``1`` ATLAS9, ``2``/``3``/``4`` WM-basic with
        ``Mdot=1e-7/1e-6/1e-5``, ``5`` PoWR WN, ``6`` PoWR WC,
        ``10`` Koester).
    filename : str
        FITS file name relative to the filter's ``regrid`` directory.
    tstep : float
        Nominal logTeff grid step listed in the block header.
    gstep : float
        Nominal logg or logRt grid step listed in the block header.
    params : tuple[float, ...]
        Chemical/grid parameters stored after the filename.  For ordinary
        libraries this is ``(Z, [M/H], [alpha/Fe])``; for C stars
        ``(Z, [M/H], C/O, Cex)``; for PoWR ``(X, Y, C, N, O, Ne, Fe)``.
    """

    patch_id: int
    block_id: int
    label: int
    filename: str
    tstep: float
    gstep: float
    params: tuple[float, ...]


@dataclass(frozen=True)
class _ZLabelIndex:
    """Tables of one ordinary label sorted by metallicity."""

    patch_ids: NDArrayInt
    log_z: NDArrayFloat


@dataclass(frozen=True)
class _CStarGroup:
    """C-star tables at one metallicity sorted by Cex."""

    z: float
    patch_ids: NDArrayInt
    cex: NDArrayFloat


@dataclass(frozen=True)
class _CStarIndex:
    """C-star table groups sorted by metallicity."""

    groups: tuple[_CStarGroup, ...]


@dataclass(frozen=True)
class _PowrGroup:
    """PoWR WN tables for one metallicity block sorted by X_H."""

    patch_ids: NDArrayInt
    x_h: NDArrayFloat


@dataclass(frozen=True)
class _PowrIndex:
    """PoWR WN tables grouped by the four YBC metallicity blocks."""

    groups: tuple[_PowrGroup, ...]


@dataclass(frozen=True)
class YBCWeightPolicy:
    """Patch-selection and blending policy for YBC tables.

    Parameters
    ----------
    normal_indices : dict[int, _ZLabelIndex]
        Metallicity-sorted tables for ordinary labels.
    cstar_index : _CStarIndex | None, optional
        C-star table groups.
    powr_index : _PowrIndex | None, optional
        PoWR WN table groups in the order subsmc, smc, lmc, sol.
    wc_patch_id : int | None, optional
        Table used for PoWR WC stars.
    mode : {"default", "phoenix_only", "atlas9_only"}, optional
        Library-selection mode.  ``"default"`` applies the multi-library YBC
        transition rules; the other two restrict all stars to one library.
    teff_pk_sub, teff_pk_up : float, optional
        Phoenix/ATLAS9 transition boundaries in Kelvin.
    """

    normal_indices: dict[int, _ZLabelIndex]
    cstar_index: _CStarIndex | None = None
    powr_index: _PowrIndex | None = None
    wc_patch_id: int | None = None
    mode: Literal["default", "phoenix_only", "atlas9_only"] = "default"
    teff_pk_sub: float = TEFF_PHOENIX_KURUCZ_SUB
    teff_pk_up: float = TEFF_PHOENIX_KURUCZ_UP

    def __post_init__(self) -> None:
        if self.mode not in ("default", "phoenix_only", "atlas9_only"):
            raise ValueError("mode must be 'default', 'phoenix_only', or 'atlas9_only'")
        if self.teff_pk_sub <= 0.0 or self.teff_pk_up <= self.teff_pk_sub:
            raise ValueError("require 0 < teff_pk_sub < teff_pk_up")

    def select(self, points: NDArrayFloat) -> tuple[NDArrayInt, NDArrayFloat]:
        """Compute patch IDs and weights for YBC query points.

        Parameters
        ----------
        points : NDArrayFloat
            Array with shape ``(n_points, 11)`` in the column order given by
            ``YBC_COORDINATES``.

        Returns
        -------
        patch_ids : NDArrayInt
            Patch IDs with shape ``(n_points, 4)``; unused slots are ``-1``.
        weights : NDArrayFloat
            Non-negative weights with shape ``(n_points, 4)``.
        """
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != YBC_INPUT_NDIM:
            raise ValueError(f"points must have shape (n_points, {YBC_INPUT_NDIM})")
        n_points = pts.shape[0]

        lt = pts[:, LOG_TEFF_INDEX]
        lg = pts[:, LOG_G_INDEX]
        lz = pts[:, LOG_Z_INDEX]
        lm = pts[:, LOG_MDOT_INDEX]
        x = pts[:, X_INDEX]
        xc = pts[:, XC_INDEX]
        xo = pts[:, XO_INDEX]
        xn = pts[:, XN_INDEX]
        z = np.power(10.0, lz)

        lab_a = np.full(n_points, LABEL_UNUSED, dtype=np.int64)
        lab_b = np.full(n_points, LABEL_UNUSED, dtype=np.int64)
        w_a = np.zeros(n_points, dtype=float)
        w_b = np.zeros(n_points, dtype=float)
        remaining = np.ones(n_points, dtype=bool)

        def _place(
            mask: npt.NDArray[np.bool_],
            a: int,
            wa: npt.ArrayLike,
            b: int = LABEL_UNUSED,
            wb: npt.ArrayLike = 0.0,
        ) -> None:
            if not np.any(mask):
                return
            wa_arr = np.broadcast_to(np.asarray(wa, dtype=float), mask.shape)
            wb_arr = np.broadcast_to(np.asarray(wb, dtype=float), mask.shape)
            lab_a[mask] = a
            w_a[mask] = wa_arr[mask]
            lab_b[mask] = b
            w_b[mask] = wb_arr[mask]
            remaining[mask] = False

        # Forced single-library modes.
        if self.mode == "phoenix_only":
            _place(remaining, LABEL_PHOENIX, 1.0)
        elif self.mode == "atlas9_only":
            _place(remaining, LABEL_ATLAS9, 1.0)

        # 1. White dwarf regime.
        if np.any(remaining & (lg > 6.1)):
            m = remaining & (lg > 6.1) & (lt > 3.8)
            _place(m, LABEL_KOESTER, 1.0)
            m = remaining & (lg > 6.1) & (lt > 3.7)
            w_ph = (3.8 - lt) / 0.1
            _place(m, LABEL_PHOENIX, w_ph, LABEL_KOESTER, 1.0 - w_ph)
            m = remaining & (lg > 6.1)
            _place(m, LABEL_PHOENIX, 1.0)

        # 2. Carbon stars: number ratio C/O >= 1.
        c_over_o = np.zeros(n_points, dtype=float)
        pos_xo = xo > 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            c_over_o[pos_xo] = (xc[pos_xo] / 12.0) / (xo[pos_xo] / 16.0)
        c_over_o[~pos_xo] = np.where(xc[~pos_xo] > 0.0, np.inf, 0.0)
        m = remaining & (lg < 2.5) & (lt <= 3.65) & (c_over_o >= 1.0)
        _place(m, LABEL_COMARCS_C, 1.0)

        # 3. Low-temperature Phoenix / COMARCS M regimes.
        lt_sub = float(np.log10(self.teff_pk_sub))
        lt_up = float(np.log10(self.teff_pk_up))
        if np.any(remaining & (lt <= lt_sub)):
            m = (
                remaining
                & (lt <= lt_sub)
                & ((lt > LOG_TEFF_PHOENIX_COMARCS_UP) | (lg > LOGG_PHOENIX_COMARCS_UP))
            )
            _place(m, LABEL_PHOENIX, 1.0)

            m = (
                remaining
                & (lt <= lt_sub)
                & (lt < LOG_TEFF_PHOENIX_COMARCS_SUB)
                & (lg < LOGG_PHOENIX_COMARCS_SUB)
            )
            _place(m, LABEL_COMARCS_M, 1.0)

            m = (
                remaining
                & (lt <= lt_sub)
                & (lg < LOGG_PHOENIX_COMARCS_UP)
                & (lt < LOG_TEFF_PHOENIX_COMARCS_SUB)
            )
            w_m = (LOGG_PHOENIX_COMARCS_UP - lg) / (
                LOGG_PHOENIX_COMARCS_UP - LOGG_PHOENIX_COMARCS_SUB
            )
            _place(m, LABEL_COMARCS_M, w_m, LABEL_PHOENIX, 1.0 - w_m)

            m = (
                remaining
                & (lt <= lt_sub)
                & (lt < LOG_TEFF_PHOENIX_COMARCS_UP)
                & (lg < LOGG_PHOENIX_COMARCS_SUB)
            )
            w_t = (LOG_TEFF_PHOENIX_COMARCS_UP - lt) / (
                LOG_TEFF_PHOENIX_COMARCS_UP - LOG_TEFF_PHOENIX_COMARCS_SUB
            )
            _place(m, LABEL_COMARCS_M, w_t, LABEL_PHOENIX, 1.0 - w_t)

            m = remaining & (lt <= lt_sub)
            w_g = (LOGG_PHOENIX_COMARCS_UP - lg) / (
                LOGG_PHOENIX_COMARCS_UP - LOGG_PHOENIX_COMARCS_SUB
            )
            w_t = (LOG_TEFF_PHOENIX_COMARCS_UP - lt) / (
                LOG_TEFF_PHOENIX_COMARCS_UP - LOG_TEFF_PHOENIX_COMARCS_SUB
            )
            w_m = np.minimum(w_g, w_t)
            _place(m, LABEL_COMARCS_M, w_m, LABEL_PHOENIX, 1.0 - w_m)

        # 4. Phoenix/ATLAS9 transition.
        m = remaining & (lt <= lt_sub)
        # Remaining points for lt <= lt_sub are already handled above (a
        # custom teff_pk_sub below 5500 would otherwise fall into this path).
        if np.any(m):
            _place(m, LABEL_PHOENIX, 1.0)
        m = remaining & (lt > lt_sub) & (lt < lt_up)
        w_ph = (lt_up - lt) / (lt_up - lt_sub)
        _place(m, LABEL_PHOENIX, w_ph, LABEL_ATLAS9, 1.0 - w_ph)

        # 5. Hot-star ATLAS9 / WM-basic regimes.
        hot_mask = remaining.copy()
        m_atlas = hot_mask & ((lt < 4.3) | ((lt < 4.4) & (lm < -8.0)))
        _place(m_atlas, LABEL_ATLAS9, 1.0)

        m = remaining & (lm < -7.0) & (lt > 4.4)
        _place(m, LABEL_WM_1E7, 1.0)
        m = remaining & (lm < -7.0)
        w_atlas = np.clip(lm + 8.0, 0.0, 1.0)
        _place(m, LABEL_ATLAS9, w_atlas, LABEL_WM_1E7, 1.0 - w_atlas)
        m = remaining & (lm < -6.0)
        w_wm7 = np.clip(-6.0 - lm, 0.0, 1.0)
        _place(m, LABEL_WM_1E7, w_wm7, LABEL_WM_1E6, 1.0 - w_wm7)
        m = remaining & (lm < -5.0)
        w_wm6 = np.clip(-5.0 - lm, 0.0, 1.0)
        _place(m, LABEL_WM_1E6, w_wm6, LABEL_WM_1E5, 1.0 - w_wm6)
        _place(remaining, LABEL_WM_1E5, 1.0)

        # 6. Wolf-Rayet override among hot stars that were not forced to
        # ATLAS9 by the low-temperature gate.
        if np.any(hot_mask):
            wr_mask = (
                hot_mask
                & ~m_atlas
                & (
                    (lt > 5.0)
                    | (x < 0.8 * (1.0 - z - (Y_SOLAR_PHOT + DY_DZ * z)))
                    | (x < 0.65)
                )
            )
            if np.any(wr_mask):
                wn_mask = wr_mask & ((xc / 12.0 < xn / 14.0) | (xc < 0.05))
                wc_mask = wr_mask & ~wn_mask
                lab_a[wn_mask] = LABEL_POWR_WN
                w_a[wn_mask] = 1.0
                lab_b[wn_mask] = LABEL_UNUSED
                w_b[wn_mask] = 0.0
                lab_a[wc_mask] = LABEL_POWR_WC
                w_a[wc_mask] = 1.0
                lab_b[wc_mask] = LABEL_UNUSED
                w_b[wc_mask] = 0.0

        # Expand library-level label terms to (table patch, weight) terms.
        entries_rows = np.repeat(np.arange(n_points, dtype=np.int64), 2)
        entries_labels = np.stack([lab_a, lab_b], axis=1).ravel()
        entries_weights = np.stack([w_a, w_b], axis=1).ravel()
        keep = entries_labels != LABEL_UNUSED
        keep &= entries_weights > 0.0
        rows_e = entries_rows[keep]
        labels_e = entries_labels[keep]
        base_w = entries_weights[keep]

        patch_ids = np.full((n_points, 4), -1, dtype=np.int64)
        patch_w = np.zeros((n_points, 4), dtype=float)
        used = np.zeros(n_points, dtype=np.int64)

        def _emit(
            rows: NDArrayInt,
            pid_terms: Sequence[npt.ArrayLike],
            w_terms: Sequence[npt.ArrayLike],
        ) -> None:
            if rows.size == 0:
                return
            n_terms = len(pid_terms)
            for term_idx in range(n_terms):
                pid = np.broadcast_to(
                    np.asarray(pid_terms[term_idx], dtype=np.int64), rows.shape
                )
                wt = np.broadcast_to(
                    np.asarray(w_terms[term_idx], dtype=float), rows.shape
                )
                slot = used[rows] + term_idx
                if np.any(slot >= patch_ids.shape[1]):
                    raise ValueError("policy produced more than 4 patch terms")
                patch_ids[rows, slot] = pid
                patch_w[rows, slot] = wt
            used[rows] += n_terms

        lrt = pts[:, LOG_RT_INDEX]
        for label in np.unique(labels_e):
            label_int = int(label)
            sel = labels_e == label
            rows = rows_e[sel]
            w0 = base_w[sel]

            if label_int in _NORMAL_Z_LABELS or label_int == LABEL_KOESTER:
                self._emit_normal_terms(label_int, rows, w0, lz, _emit)
            elif label_int == LABEL_COMARCS_C:
                self._emit_cstar_terms(rows, w0, z, x, xc, xo, _emit)
            elif label_int == LABEL_POWR_WN:
                if np.any(~np.isfinite(lrt[rows])):
                    raise ValueError("log_rt is required for PoWR WN stars")
                self._emit_powr_terms(rows, w0, z, x, _emit)
            elif label_int == LABEL_POWR_WC:
                if np.any(~np.isfinite(lrt[rows])):
                    raise ValueError("log_rt is required for PoWR WC stars")
                if self.wc_patch_id is None:
                    raise ValueError("no PoWR WC table available")
                _emit(rows, [self.wc_patch_id], [w0])
            else:
                raise ValueError(f"unsupported YBC label: {label_int}")

        return patch_ids, patch_w

    def _emit_normal_terms(
        self,
        label: int,
        rows: NDArrayInt,
        base_w: NDArrayFloat,
        lz: NDArrayFloat,
        emit: Callable[[NDArrayInt, Sequence[np.ndarray], Sequence[np.ndarray]], None],
    ) -> None:
        index = self.normal_indices.get(label)
        if index is None:
            raise ValueError(f"YBC label {label} is not present in the tables")
        if index.patch_ids.size == 1 or label == LABEL_KOESTER:
            emit(rows, [int(index.patch_ids[0])], [base_w])
            return
        lz_e = lz[rows]
        hi = np.searchsorted(index.log_z, lz_e, side="right")
        hi = np.clip(hi, 1, index.log_z.size - 1)
        lo = hi - 1
        z_lo = index.log_z[lo]
        z_hi = index.log_z[hi]
        w_hi = np.clip((lz_e - z_lo) / (z_hi - z_lo), 0.0, 1.0)
        emit(
            rows,
            [index.patch_ids[lo], index.patch_ids[hi]],
            [base_w * (1.0 - w_hi), base_w * w_hi],
        )

    def _emit_cstar_terms(
        self,
        rows: NDArrayInt,
        base_w: NDArrayFloat,
        z: NDArrayFloat,
        x: NDArrayFloat,
        xc: NDArrayFloat,
        xo: NDArrayFloat,
        emit: Callable[[NDArrayInt, Sequence[np.ndarray], Sequence[np.ndarray]], None],
    ) -> None:
        if self.cstar_index is None or not self.cstar_index.groups:
            raise ValueError("C-star tables are not present in the dataset")
        groups = self.cstar_index.groups
        z_e = z[rows]
        z_nodes = np.array([g.z for g in groups], dtype=float)

        numerator = xc[rows] / 12.0 - xo[rows] / 16.0
        x_e = x[rows]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = numerator / x_e
            cex = np.log10(np.where(ratio > 0.0, ratio, np.nan)) + 12.0
        cex = np.where(np.isfinite(cex), cex, -1.0e30)

        if len(groups) == 1:
            self._emit_cstar_group_terms(groups[0], cex, base_w, rows, emit)
            return

        hi = np.searchsorted(z_nodes, z_e, side="right")
        hi = np.clip(hi, 1, len(groups) - 1)
        lo = hi - 1
        z_lo = z_nodes[lo]
        z_hi = z_nodes[hi]
        with np.errstate(divide="ignore", invalid="ignore"):
            w_hi = np.log10(z_e / z_lo) / np.log10(z_hi / z_lo)
        w_hi = np.clip(w_hi, 0.0, 1.0)

        for group_idx, group in enumerate(groups):
            zw = np.where(lo == group_idx, 1.0 - w_hi, 0.0)
            zw += np.where(hi == group_idx, w_hi, 0.0)
            mask = zw > 0.0
            if not np.any(mask):
                continue
            self._emit_cstar_group_terms(
                group,
                cex[mask],
                base_w[mask] * zw[mask],
                rows[mask],
                emit,
            )

    def _emit_cstar_group_terms(
        self,
        group: _CStarGroup,
        cex: NDArrayFloat,
        base_w: NDArrayFloat,
        rows: NDArrayInt,
        emit: Callable[[NDArrayInt, Sequence[np.ndarray], Sequence[np.ndarray]], None],
    ) -> None:
        if group.patch_ids.size == 1:
            emit(rows, [int(group.patch_ids[0])], [base_w])
            return
        cex_c = np.clip(cex, group.cex[0], group.cex[-1])
        hi = np.searchsorted(group.cex, cex_c, side="right")
        hi = np.clip(hi, 1, group.cex.size - 1)
        lo = hi - 1
        c_lo = group.cex[lo]
        c_hi = group.cex[hi]
        w_hi = np.clip((cex_c - c_lo) / (c_hi - c_lo), 0.0, 1.0)
        emit(
            rows,
            [group.patch_ids[lo], group.patch_ids[hi]],
            [base_w * (1.0 - w_hi), base_w * w_hi],
        )

    def _emit_powr_terms(
        self,
        rows: NDArrayInt,
        base_w: NDArrayFloat,
        z: NDArrayFloat,
        x: NDArrayFloat,
        emit: Callable[[NDArrayInt, Sequence[np.ndarray], Sequence[np.ndarray]], None],
    ) -> None:
        if self.powr_index is None or len(self.powr_index.groups) != 4:
            raise ValueError("PoWR WN tables with four Z groups are required")
        z_e = z[rows]
        groups = self.powr_index.groups
        z_weights = np.zeros((rows.size, 4), dtype=float)
        b0, b1, b2, _ = POWR_Z_BOUNDARIES

        m = z_e <= b0
        z_weights[m, 0] = 1.0
        m = (z_e > b0) & (z_e <= b1)
        if np.any(m):
            f = np.log10(z_e[m] / b0) / np.log10(b1 / b0)
            z_weights[m, 0] = 1.0 - f
            z_weights[m, 1] = f
        m = (z_e > b1) & (z_e <= b2)
        if np.any(m):
            f = np.log10(z_e[m] / b1) / np.log10(b2 / b1)
            z_weights[m, 1] = 1.0 - f
            z_weights[m, 2] = f
        m = (z_e > b2) & (z_e < POWR_Z_BOUNDARIES[3])
        if np.any(m):
            f = np.log10(z_e[m] / b2) / np.log10(POWR_Z_BOUNDARIES[3] / b2)
            z_weights[m, 2] = 1.0 - f
            z_weights[m, 3] = f
        m = z_e >= POWR_Z_BOUNDARIES[3]
        z_weights[m, 3] = 1.0

        x_e = x[rows]
        for group_idx, group in enumerate(groups):
            zw = z_weights[:, group_idx]
            mask = zw > 0.0
            if not np.any(mask):
                continue
            if group.patch_ids.size == 1:
                emit(rows[mask], [int(group.patch_ids[0])], [base_w[mask] * zw[mask]])
                continue
            x_c = np.clip(x_e[mask], group.x_h[0], group.x_h[-1])
            hi = np.searchsorted(group.x_h, x_c, side="right")
            hi = np.clip(hi, 1, group.x_h.size - 1)
            lo = hi - 1
            x_lo = group.x_h[lo]
            x_hi = group.x_h[hi]
            valid_log = x_lo > 0.0
            w_hi = np.empty_like(x_c)
            if np.any(valid_log):
                w_hi[valid_log] = np.log10(x_c[valid_log] / x_lo[valid_log]) / (
                    np.log10(x_hi[valid_log] / x_lo[valid_log])
                )
            if np.any(~valid_log):
                w_hi[~valid_log] = (x_c[~valid_log] - x_lo[~valid_log]) / (
                    x_hi[~valid_log] - x_lo[~valid_log]
                )
            w_hi = np.clip(w_hi, 0.0, 1.0)
            w_base = base_w[mask] * zw[mask]
            emit(
                rows[mask],
                [group.patch_ids[lo], group.patch_ids[hi]],
                [w_base * (1.0 - w_hi), w_base * w_hi],
            )


@dataclass(frozen=True)
class YBCInterpolator:
    """Patch-grid interpolator for one YBC filter set.

    Parameters
    ----------
    grid : PatchGridInterpolator
        Mosaic interpolator over all YBC tables with the policy attached.
    policy : YBCWeightPolicy
        Weight policy used by ``grid``.
    filter_names : tuple[str, ...]
        Filter names in the trailing output dimension.
    av_nodes : NDArrayFloat
        Av grid nodes stored in the tables.
    mbol_sun, lum_sun : float
        Solar constants read from the FITS headers.
    version : str
        Table version string from the FITS headers.
    """

    grid: PatchGridInterpolator
    policy: YBCWeightPolicy
    filter_names: tuple[str, ...]
    av_nodes: NDArrayFloat
    mbol_sun: float
    lum_sun: float
    version: str

    @property
    def n_filters(self) -> int:
        """Number of filters in the trailing output dimension."""
        return len(self.filter_names)

    @property
    def patches(self) -> tuple[Patch, ...]:
        """Patches making up the mosaic grid."""
        return self.grid.patches

    def __call__(
        self,
        teff: npt.ArrayLike,
        logg: npt.ArrayLike,
        z: npt.ArrayLike,
        av: npt.ArrayLike = 0.0,
        *,
        mdot: npt.ArrayLike | None = None,
        x: npt.ArrayLike | None = None,
        y: npt.ArrayLike | None = None,
        xc: npt.ArrayLike | None = None,
        xo: npt.ArrayLike | None = None,
        xn: npt.ArrayLike | None = None,
        log_rt: npt.ArrayLike | None = None,
    ) -> NDArrayFloat:
        return self.bc(
            teff,
            logg,
            z,
            av,
            mdot=mdot,
            x=x,
            y=y,
            xc=xc,
            xo=xo,
            xn=xn,
            log_rt=log_rt,
        )

    def bc(
        self,
        teff: npt.ArrayLike,
        logg: npt.ArrayLike,
        z: npt.ArrayLike,
        av: npt.ArrayLike = 0.0,
        *,
        mdot: npt.ArrayLike | None = None,
        x: npt.ArrayLike | None = None,
        y: npt.ArrayLike | None = None,
        xc: npt.ArrayLike | None = None,
        xo: npt.ArrayLike | None = None,
        xn: npt.ArrayLike | None = None,
        log_rt: npt.ArrayLike | None = None,
    ) -> NDArrayFloat:
        """Evaluate bolometric corrections.

        Parameters
        ----------
        teff : npt.ArrayLike
            Effective temperature in Kelvin.
        logg : npt.ArrayLike
            Surface gravity in dex.
        z : npt.ArrayLike
            Total metallicity mass fraction.
        av : npt.ArrayLike, optional
            V-band extinction in magnitudes.  Values outside the tabulated Av
            range are clipped with a warning.
        mdot : npt.ArrayLike | None, optional
            Mass-loss rate in solar masses per year.  Non-positive or missing
            values are treated as no wind.
        x, y : npt.ArrayLike | None, optional
            Hydrogen and helium mass fractions.  Defaults follow the
            solar-scaled PARSEC relation from ``z``.
        xc, xo, xn : npt.ArrayLike | None, optional
            Carbon, oxygen, and nitrogen mass fractions.  Defaults are scaled
            from ``z`` using the YBC C-code solar ratios.
        log_rt : npt.ArrayLike | None, optional
            ``log10`` transformed radius for PoWR stars.  Required only for
            points routed to the PoWR libraries.

        Returns
        -------
        npt.NDArray[np.floating]
            Bolometric corrections with shape
            ``broadcast_shape + (n_filters,)``.
        """
        teff_arr = np.asarray(teff, dtype=float)
        logg_arr = np.asarray(logg, dtype=float)
        z_arr = np.asarray(z, dtype=float)
        av_arr = np.asarray(av, dtype=float)

        shape = np.broadcast_shapes(
            teff_arr.shape, logg_arr.shape, z_arr.shape, av_arr.shape
        )
        teff_b = np.broadcast_to(teff_arr, shape).astype(float, copy=False)
        logg_b = np.broadcast_to(logg_arr, shape).astype(float, copy=False)
        z_b = np.broadcast_to(z_arr, shape).astype(float, copy=False)
        av_b = np.broadcast_to(av_arr, shape).astype(float, copy=False)

        if np.any(~np.isfinite(teff_b)) or np.any(teff_b <= 0.0):
            raise ValueError("teff must be finite and positive")
        if np.any(~np.isfinite(logg_b)):
            raise ValueError("logg must be finite")
        if np.any(~np.isfinite(z_b)) or np.any(z_b <= 0.0):
            raise ValueError("z must be finite and positive")
        if np.any(~np.isfinite(av_b)):
            raise ValueError("av must be finite")

        # Default chemistry columns.
        if x is None and y is None:
            y_b = Y_SOLAR_PHOT + DY_DZ * z_b
            x_b = 1.0 - y_b - z_b
        elif x is None:
            y_b = _broadcast_optional(y, shape)
            x_b = 1.0 - y_b - z_b
        elif y is None:
            x_b = _broadcast_optional(x, shape)
            y_b = 1.0 - x_b - z_b
        else:
            x_b = _broadcast_optional(x, shape)
            y_b = _broadcast_optional(y, shape)
        xc_b = z_b * XC_OVER_Z if xc is None else _broadcast_optional(xc, shape)
        xo_b = z_b * XO_OVER_Z if xo is None else _broadcast_optional(xo, shape)
        xn_b = z_b * XN_OVER_Z if xn is None else _broadcast_optional(xn, shape)

        for name, arr in (
            ("x", x_b),
            ("y", y_b),
            ("xc", xc_b),
            ("xo", xo_b),
            ("xn", xn_b),
        ):
            if np.any(~np.isfinite(arr)):
                raise ValueError(f"{name} must be finite")

        if mdot is None:
            log_mdot_b = np.full(shape, -np.inf, dtype=float)
        else:
            mdot_b = _broadcast_optional(mdot, shape)
            if np.any(~np.isfinite(mdot_b)) or np.any(mdot_b < 0.0):
                raise ValueError("mdot must be finite and non-negative")
            with np.errstate(divide="ignore"):
                log_mdot_b = np.where(
                    mdot_b > 0.0, np.log10(np.where(mdot_b > 0.0, mdot_b, 1.0)), -np.inf
                )

        if log_rt is None:
            lrt_b = np.full(shape, np.nan, dtype=float)
        else:
            lrt_b = _broadcast_optional(log_rt, shape)

        av_min = float(self.av_nodes[0])
        av_max = float(self.av_nodes[-1])
        if np.any(av_b < av_min) or np.any(av_b > av_max):
            warnings.warn(
                f"av outside tabulated range [{av_min}, {av_max}]; clipping",
                UserWarning,
                stacklevel=2,
            )
            av_b = np.clip(av_b, av_min, av_max)

        with np.errstate(divide="ignore", invalid="ignore"):
            log_teff_b = np.log10(teff_b)
            log_z_b = np.log10(z_b)

        cols = (
            log_teff_b,
            logg_b,
            lrt_b,
            av_b,
            log_z_b,
            log_mdot_b,
            x_b,
            y_b,
            xc_b,
            xo_b,
            xn_b,
        )
        points = np.column_stack([np.ravel(c) for c in cols])
        values_flat = self.grid.evaluate(points)
        return values_flat.reshape(shape + (self.n_filters,))


def _broadcast_optional(value: npt.ArrayLike, shape: tuple[int, ...]) -> NDArrayFloat:
    """Broadcast an optional parameter array to ``shape`` as float64."""
    return np.broadcast_to(np.asarray(value, dtype=float), shape).astype(
        float, copy=False
    )


def _read_ybc_list(list_file: Path) -> tuple[YBCTableInfo, ...]:
    """Parse a YBC non-rotating ``.list`` file into table metadata."""
    lines = [
        line.strip() for line in list_file.read_text().splitlines() if line.strip()
    ]
    if not lines:
        raise ValueError(f"empty YBC list file: {list_file}")
    first = lines[0]
    if first[0] in ("r", "R"):
        raise ValueError("rotating YBC lists are not supported")
    try:
        n_kinds = int(first)
    except ValueError as exc:
        raise ValueError(f"invalid YBC list header: {first!r}") from exc

    infos: list[YBCTableInfo] = []
    cursor = 1
    for block_id in range(n_kinds):
        if cursor >= len(lines):
            raise ValueError(f"truncated YBC list file: {list_file}")
        header = lines[cursor].split()
        cursor += 1
        if len(header) < 4:
            raise ValueError(
                f"invalid block header in {list_file}: {lines[cursor - 1]!r}"
            )
        n_files = int(header[0])
        label = int(float(header[1]))
        tstep = float(header[2])
        gstep = float(header[3])
        if label not in _EXPECTED_PARAM_COUNTS:
            raise ValueError(f"unsupported YBC label {label} in {list_file}")
        expected = _EXPECTED_PARAM_COUNTS[label]
        for _ in range(n_files):
            if cursor >= len(lines):
                raise ValueError(f"truncated YBC list file: {list_file}")
            parts = lines[cursor].split()
            cursor += 1
            filename = parts[0]
            params = tuple(float(v) for v in parts[1:])
            if len(params) != expected:
                raise ValueError(
                    f"expected {expected} parameters for label {label} in "
                    f"{list_file}, got {len(params)} for {filename}"
                )
            infos.append(
                YBCTableInfo(
                    patch_id=len(infos),
                    block_id=block_id,
                    label=label,
                    filename=filename,
                    tstep=tstep,
                    gstep=gstep,
                    params=params,
                )
            )
    if cursor != len(lines):
        raise ValueError(f"trailing content in YBC list file: {list_file}")
    return tuple(infos)


def _read_ybc_fits(
    path: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[str, ...],
    np.ndarray,
    dict[str, float | str],
]:
    """Read one YBC FITS table and reshape it onto its rectilinear grid."""
    with fits.open(path, memmap=False) as hdul:
        if len(hdul) < 2 or hdul[1].data is None:
            raise ValueError(f"missing table HDU in {path}")
        data = hdul[1].data
        header = hdul[1].header
        names = [col.name for col in hdul[1].columns]
        if len(names) < 2 or names[0] != "logTeff":
            raise ValueError(f"unexpected YBC FITS columns in {path}: {names[:3]}")

        n_filters = int(header["NFILTERS"])
        n_avs = int(header["NAVS"])
        av_str = str(header["AVS"])
        av_nodes = np.array([float(v) for v in av_str.split()], dtype=float)
        if av_nodes.size != n_avs:
            raise ValueError(f"AVS/NAVS mismatch in {path}")

        if len(names) != 2 + n_avs * n_filters:
            raise ValueError(f"unexpected number of BC columns in {path}")
        filter_names = tuple(names[2 : 2 + n_filters])

        teff = np.asarray(data[names[0]], dtype=float)
        second_name = names[1]
        second = np.asarray(data[second_name], dtype=float)
        bc_cols = [np.asarray(data[name], dtype=float) for name in names[2:]]
        bc = np.column_stack(bc_cols)
        bc = bc.reshape(bc.shape[0], n_avs, n_filters)

        teff_axis, t_idx = np.unique(teff, return_inverse=True)
        second_axis, g_idx = np.unique(second, return_inverse=True)
        n_t, n_g = teff_axis.size, second_axis.size
        if n_t * n_g != teff.size:
            raise ValueError(f"YBC table does not form a full grid: {path}")
        if np.unique(t_idx * n_g + g_idx).size != teff.size:
            raise ValueError(f"duplicate YBC grid point in {path}")

        values = np.empty((n_t, n_g, n_avs, n_filters), dtype=float)
        values[t_idx, g_idx] = bc

        info: dict[str, float | str] = {
            "mbol_sun": float(header.get("MBOL_SUN", np.nan)),
            "lum_sun": float(header.get("LUM_SUN", np.nan)),
            "version": str(header.get("VERSION", "")),
            "second_axis": second_name,
        }
    return teff_axis, second_axis, av_nodes, filter_names, values, info


def build_ybc_policy(
    infos: Sequence[YBCTableInfo],
    *,
    mode: Literal["default", "phoenix_only", "atlas9_only"] = "default",
    teff_pk_sub: float = TEFF_PHOENIX_KURUCZ_SUB,
    teff_pk_up: float = TEFF_PHOENIX_KURUCZ_UP,
) -> YBCWeightPolicy:
    """Build a YBC weight policy from parsed table metadata.

    Parameters
    ----------
    infos : Sequence[YBCTableInfo]
        Table metadata parsed from a YBC ``.list`` file.  Patch IDs must be
        unique non-negative integers and should match the patches supplied to
        :class:`PatchGridInterpolator`.
    mode : {"default", "phoenix_only", "atlas9_only"}, optional
        Library-selection mode.
    teff_pk_sub, teff_pk_up : float, optional
        Phoenix/ATLAS9 transition boundaries in Kelvin.

    Returns
    -------
    YBCWeightPolicy
        Policy with precomputed metallicity, C-star, and PoWR lookup tables.

    Raises
    ------
    ValueError
        If unsupported labels occur, required parameters are malformed, or
        PoWR tables cannot be grouped into four metallicity blocks.
    """
    normal: dict[int, list[tuple[float, int]]] = {}
    cstar: dict[float, list[tuple[float, int]]] = {}
    powr: dict[int, list[tuple[float, int]]] = {}
    wc_candidates: list[tuple[str, int]] = []

    for info in infos:
        if info.label in _NORMAL_Z_LABELS or info.label == LABEL_KOESTER:
            normal.setdefault(info.label, []).append(
                (float(info.params[0]), info.patch_id)
            )
        elif info.label == LABEL_COMARCS_C:
            cstar.setdefault(float(info.params[0]), []).append(
                (float(info.params[3]), info.patch_id)
            )
        elif info.label == LABEL_POWR_WN:
            powr.setdefault(info.block_id, []).append(
                (float(info.params[0]), info.patch_id)
            )
        elif info.label == LABEL_POWR_WC:
            wc_candidates.append((info.filename, info.patch_id))
        else:
            raise ValueError(f"unsupported YBC label: {info.label}")

    normal_indices: dict[int, _ZLabelIndex] = {}
    for label, items in normal.items():
        items_sorted = sorted(items, key=lambda item: item[0])
        z = np.array([item[0] for item in items_sorted], dtype=float)
        ids = np.array([item[1] for item in items_sorted], dtype=np.int64)
        if np.any(z <= 0.0):
            raise ValueError(f"non-positive metallicity in YBC label {label}")
        normal_indices[label] = _ZLabelIndex(patch_ids=ids, log_z=np.log10(z))

    cstar_index = None
    if cstar:
        groups = []
        for z_value, items in sorted(cstar.items()):
            items_sorted = sorted(items, key=lambda item: item[0])
            groups.append(
                _CStarGroup(
                    z=z_value,
                    patch_ids=np.array(
                        [item[1] for item in items_sorted], dtype=np.int64
                    ),
                    cex=np.array([item[0] for item in items_sorted], dtype=float),
                )
            )
        cstar_index = _CStarIndex(groups=tuple(groups))

    powr_index = None
    if powr:
        ordered_blocks = sorted(powr)
        if len(ordered_blocks) != 4:
            raise ValueError(
                f"expected 4 PoWR WN metallicity blocks, got {len(ordered_blocks)}"
            )
        groups = []
        for block_id in ordered_blocks:
            items_sorted = sorted(powr[block_id], key=lambda item: item[0])
            groups.append(
                _PowrGroup(
                    patch_ids=np.array(
                        [item[1] for item in items_sorted], dtype=np.int64
                    ),
                    x_h=np.array([item[0] for item in items_sorted], dtype=float),
                )
            )
        powr_index = _PowrIndex(groups=tuple(groups))

    wc_patch_id = None
    if wc_candidates:
        sol = [pid for fname, pid in wc_candidates if "sol-wcgrid" in fname]
        wc_patch_id = sol[0] if sol else wc_candidates[-1][1]

    return YBCWeightPolicy(
        normal_indices=normal_indices,
        cstar_index=cstar_index,
        powr_index=powr_index,
        wc_patch_id=wc_patch_id,
        mode=mode,
        teff_pk_sub=teff_pk_sub,
        teff_pk_up=teff_pk_up,
    )


def _build_ybc_interpolator(
    infos: Sequence[YBCTableInfo],
    filter_dir: Path,
    *,
    mode: Literal["default", "phoenix_only", "atlas9_only"],
    teff_pk_sub: float,
    teff_pk_up: float,
) -> YBCInterpolator:
    """Load all tables for one filter set and build the mosaic interpolator."""
    patches: list[Patch] = []
    ref_filter_names: tuple[str, ...] | None = None
    ref_av_nodes: np.ndarray | None = None
    header_info: dict[str, float | str] = {}

    for info in infos:
        path = filter_dir / "regrid" / info.filename
        if not path.is_file():
            raise FileNotFoundError(f"YBC table not found: {path}")
        (
            teff_axis,
            second_grid,
            av_nodes,
            filter_names,
            values,
            fits_info,
        ) = _read_ybc_fits(path)
        if ref_filter_names is None:
            ref_filter_names = filter_names
            ref_av_nodes = av_nodes
            header_info = dict(fits_info)
        else:
            if filter_names != ref_filter_names:
                raise ValueError(f"filter mismatch in YBC table {path}")
            if not np.allclose(av_nodes, ref_av_nodes):
                raise ValueError(f"Av grid mismatch in YBC table {path}")
        second_name = str(fits_info["second_axis"])
        if second_name == "logRt" or info.label in (
            LABEL_POWR_WN,
            LABEL_POWR_WC,
        ):
            coord_indices = (LOG_TEFF_INDEX, LOG_RT_INDEX, AV_INDEX)
        elif second_name == "logg":
            coord_indices = (LOG_TEFF_INDEX, LOG_G_INDEX, AV_INDEX)
        else:
            raise ValueError(
                f"unsupported second grid column {second_name!r} in {path}"
            )
        patches.append(
            Patch(
                axes=(teff_axis, second_grid, av_nodes),
                values=values,
                patch_id=info.patch_id,
                coord_indices=coord_indices,
                clamp=True,
            )
        )

    if ref_filter_names is None or ref_av_nodes is None:
        raise ValueError("no YBC tables loaded")

    policy = build_ybc_policy(
        infos,
        mode=mode,
        teff_pk_sub=teff_pk_sub,
        teff_pk_up=teff_pk_up,
    )
    grid = PatchGridInterpolator(
        patches=tuple(patches),
        policy=policy,
        input_ndim=YBC_INPUT_NDIM,
    )
    return YBCInterpolator(
        grid=grid,
        policy=policy,
        filter_names=ref_filter_names,
        av_nodes=ref_av_nodes,
        mbol_sun=float(header_info.get("mbol_sun", np.nan)),
        lum_sun=float(header_info.get("lum_sun", np.nan)),
        version=str(header_info.get("version", "")),
    )


def load_ybc(
    root: str | Path,
    filter_set: str,
    *,
    list_name: str = YBC_DEFAULT_LIST,
    mode: Literal["default", "phoenix_only", "atlas9_only"] = "default",
    teff_pk_sub: float = TEFF_PHOENIX_KURUCZ_SUB,
    teff_pk_up: float = TEFF_PHOENIX_KURUCZ_UP,
) -> YBCInterpolator:
    """Load a YBC filter set into a multi-patch interpolator.

    Parameters
    ----------
    root : str | Path
        Directory containing the YBC tables.  It may be either the directory
        that directly holds ``<filter_set>/`` and the ``.list`` file, or a
        parent containing a ``YBC/`` directory with that layout.
    filter_set : str
        Filter system name, e.g. ``"ubvrijhklm"`` or ``"CSST"``.
    list_name : str, optional
        Relative path of the YBC list file inside the YBC directory.
    mode : {"default", "phoenix_only", "atlas9_only"}, optional
        Library selection mode passed to :class:`YBCWeightPolicy`.
    teff_pk_sub, teff_pk_up : float, optional
        Phoenix/ATLAS9 transition boundaries in Kelvin.

    Returns
    -------
    YBCInterpolator
        Overall interpolator with all YBC patches and the weight policy.
    """
    list_path, filter_dir = _resolve_ybc_paths(root, filter_set, list_name)
    infos = _read_ybc_list(list_path)
    return _build_ybc_interpolator(
        infos,
        filter_dir,
        mode=mode,
        teff_pk_sub=teff_pk_sub,
        teff_pk_up=teff_pk_up,
    )


def _resolve_ybc_paths(
    root: str | Path, filter_set: str, list_name: str
) -> tuple[Path, Path]:
    """Resolve the YBC list file and filter directory under ``root``."""
    root_path = Path(root)
    list_path = root_path / list_name
    filter_dir = root_path / filter_set
    if not (list_path.is_file() and filter_dir.is_dir()):
        list_path = root_path / "YBC" / list_name
        filter_dir = root_path / "YBC" / filter_set
    if not list_path.is_file():
        raise FileNotFoundError(f"YBC list file not found: {root_path / list_name}")
    if not (filter_dir / "regrid").is_dir():
        raise FileNotFoundError(
            f"YBC filter regrid directory not found: {filter_dir / 'regrid'}"
        )
    return list_path, filter_dir


def save_ybc_jam(
    root: str | Path,
    filter_set: str,
    output_path: str | Path,
    *,
    list_name: str = YBC_DEFAULT_LIST,
    release: str = "20211014",
) -> Path:
    """Convert raw YBC tables into one jam ``.npz`` product.

    Parameters
    ----------
    root : str | Path
        Raw YBC directory, either containing ``YBC/`` or being that
        directory itself.
    filter_set : str
        Filter system name, e.g. ``"CSST"``.
    output_path : str | Path
        Destination ``.npz`` path; parent directories are created.
    list_name : str, optional
        Relative name of the YBC list file.
    release : str, optional
        Release label stored in the file metadata.

    Returns
    -------
    Path
        The written jam file path.
    """
    list_path, filter_dir = _resolve_ybc_paths(root, filter_set, list_name)
    infos = _read_ybc_list(list_path)

    teff_parts: list[np.ndarray] = []
    grid_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    axis_teff_offsets = [0]
    axis_grid_offsets = [0]
    row_offsets = [0]
    shape_teff: list[int] = []
    shape_grid: list[int] = []
    table_meta: list[dict[str, object]] = []
    ref_filter_names: tuple[str, ...] | None = None
    ref_av_nodes: np.ndarray | None = None
    header_info: dict[str, float | str] = {}

    for info in infos:
        path = filter_dir / "regrid" / info.filename
        if not path.is_file():
            raise FileNotFoundError(f"YBC table not found: {path}")
        (
            teff_axis,
            second_grid,
            av_nodes,
            filter_names,
            values,
            fits_info,
        ) = _read_ybc_fits(path)
        if ref_filter_names is None:
            ref_filter_names = filter_names
            ref_av_nodes = av_nodes
            header_info = dict(fits_info)
        else:
            if filter_names != ref_filter_names:
                raise ValueError(f"filter mismatch in YBC table {path}")
            if ref_av_nodes is None or not np.allclose(av_nodes, ref_av_nodes):
                raise ValueError(f"Av grid mismatch in YBC table {path}")
        n_t, n_g, n_av, n_f = values.shape
        teff_parts.append(teff_axis.astype(np.float32))
        grid_parts.append(second_grid.astype(np.float32))
        value_parts.append(values.reshape(n_t * n_g, n_av, n_f).astype(np.float32))
        axis_teff_offsets.append(axis_teff_offsets[-1] + n_t)
        axis_grid_offsets.append(axis_grid_offsets[-1] + n_g)
        row_offsets.append(row_offsets[-1] + n_t * n_g)
        shape_teff.append(n_t)
        shape_grid.append(n_g)
        table_meta.append(
            {
                "patch_id": info.patch_id,
                "block_id": info.block_id,
                "label": info.label,
                "filename": info.filename,
                "tstep": info.tstep,
                "gstep": info.gstep,
                "params": list(info.params),
                "second_axis": str(fits_info["second_axis"]),
            }
        )

    if ref_filter_names is None or ref_av_nodes is None:
        raise ValueError("no YBC tables loaded")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.", suffix=".npz", dir=out_path.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_path,
            schema_version=np.int64(YBC_JAM_SCHEMA_VERSION),
            source=np.array("ybc"),
            release=np.array(release),
            filter_set=np.array(filter_set),
            list_name=np.array(list_name),
            filter_names=np.array(ref_filter_names),
            av_nodes=ref_av_nodes.astype(np.float64),
            mbol_sun=np.float64(header_info.get("mbol_sun", np.nan)),
            lum_sun=np.float64(header_info.get("lum_sun", np.nan)),
            header_version=np.array(str(header_info.get("version", ""))),
            table_meta=np.array(json.dumps(table_meta)),
            axis_teff=np.concatenate(teff_parts).astype(np.float32),
            axis_teff_offsets=np.array(axis_teff_offsets, dtype=np.int64),
            axis_grid=np.concatenate(grid_parts).astype(np.float32),
            axis_grid_offsets=np.array(axis_grid_offsets, dtype=np.int64),
            shape_teff=np.array(shape_teff, dtype=np.int32),
            shape_grid=np.array(shape_grid, dtype=np.int32),
            row_offsets=np.array(row_offsets, dtype=np.int64),
            values=np.concatenate(value_parts, axis=0).astype(np.float32),
        )
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def _npz_text(value: np.ndarray) -> str:
    """Return a scalar string stored in a ``.npz`` archive."""
    arr = np.asarray(value)
    if arr.ndim == 0:
        return str(arr.item())
    return str(arr.reshape(-1)[0])


def load_ybc_jam(
    path: str | Path,
    *,
    mode: Literal["default", "phoenix_only", "atlas9_only"] = "default",
    teff_pk_sub: float = TEFF_PHOENIX_KURUCZ_SUB,
    teff_pk_up: float = TEFF_PHOENIX_KURUCZ_UP,
) -> YBCInterpolator:
    """Load a jam YBC ``.npz`` product.

    Parameters
    ----------
    path : str | Path
        Jam ``.npz`` file produced by :func:`save_ybc_jam`.
    mode : {"default", "phoenix_only", "atlas9_only"}, optional
        Library-selection mode for the weight policy.
    teff_pk_sub, teff_pk_up : float, optional
        Phoenix/ATLAS9 transition boundaries in Kelvin.

    Returns
    -------
    YBCInterpolator
        Overall interpolator with patches and policy reconstructed.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file schema or content is invalid.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"YBC jam file not found: {file_path}")
    with np.load(file_path, allow_pickle=False) as data:
        schema = int(np.asarray(data["schema_version"]).item())
        if schema != YBC_JAM_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported YBC jam schema {schema}; "
                f"expected {YBC_JAM_SCHEMA_VERSION}"
            )
        if _npz_text(data["source"]) != "ybc":
            raise ValueError("not a YBC jam file")
        filter_names = tuple(str(v) for v in data["filter_names"].tolist())
        av_nodes = np.asarray(data["av_nodes"], dtype=float)
        mbol_sun = float(np.asarray(data["mbol_sun"]).item())
        lum_sun = float(np.asarray(data["lum_sun"]).item())
        header_version = _npz_text(data["header_version"])
        table_meta = json.loads(_npz_text(data["table_meta"]))
        axis_teff = np.asarray(data["axis_teff"], dtype=float)
        axis_teff_offsets = np.asarray(data["axis_teff_offsets"], dtype=np.int64)
        axis_grid = np.asarray(data["axis_grid"], dtype=float)
        axis_grid_offsets = np.asarray(data["axis_grid_offsets"], dtype=np.int64)
        shape_teff = np.asarray(data["shape_teff"], dtype=np.int64)
        shape_grid = np.asarray(data["shape_grid"], dtype=np.int64)
        row_offsets = np.asarray(data["row_offsets"], dtype=np.int64)
        values = np.asarray(data["values"])

    infos: list[YBCTableInfo] = []
    second_names: list[str] = []
    for meta in table_meta:
        infos.append(
            YBCTableInfo(
                patch_id=int(meta["patch_id"]),
                block_id=int(meta["block_id"]),
                label=int(meta["label"]),
                filename=str(meta["filename"]),
                tstep=float(meta["tstep"]),
                gstep=float(meta["gstep"]),
                params=tuple(float(v) for v in meta["params"]),
            )
        )
        second_names.append(str(meta["second_axis"]))

    patches: list[Patch] = []
    n_av, n_f = len(av_nodes), len(filter_names)
    for idx, info in enumerate(infos):
        nt, ng = int(shape_teff[idx]), int(shape_grid[idx])
        t_slice = slice(axis_teff_offsets[idx], axis_teff_offsets[idx + 1])
        g_slice = slice(axis_grid_offsets[idx], axis_grid_offsets[idx + 1])
        r_slice = slice(row_offsets[idx], row_offsets[idx + 1])
        local_values = values[r_slice].reshape(nt, ng, n_av, n_f)
        second_name = second_names[idx]
        if second_name == "logRt":
            coord_indices = (LOG_TEFF_INDEX, LOG_RT_INDEX, AV_INDEX)
        elif second_name == "logg":
            coord_indices = (LOG_TEFF_INDEX, LOG_G_INDEX, AV_INDEX)
        else:
            raise ValueError(f"unsupported second axis {second_name!r}")
        patches.append(
            Patch(
                axes=(axis_teff[t_slice], axis_grid[g_slice], av_nodes),
                values=local_values,
                patch_id=info.patch_id,
                coord_indices=coord_indices,
                clamp=True,
            )
        )

    policy = build_ybc_policy(
        infos,
        mode=mode,
        teff_pk_sub=teff_pk_sub,
        teff_pk_up=teff_pk_up,
    )
    grid = PatchGridInterpolator(
        patches=tuple(patches),
        policy=policy,
        input_ndim=YBC_INPUT_NDIM,
    )
    return YBCInterpolator(
        grid=grid,
        policy=policy,
        filter_names=filter_names,
        av_nodes=av_nodes,
        mbol_sun=mbol_sun,
        lum_sun=lum_sun,
        version=header_version,
    )
