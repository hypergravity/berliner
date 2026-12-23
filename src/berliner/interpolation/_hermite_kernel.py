"""PCHIP 与 cubic Hermite 共用的局部 stencil Numba 内核。"""

from __future__ import annotations

import numpy as np
from numba import njit

from ._numba_common import linear_ignore_fallback


@njit(cache=True)
def _pchip_endpoint(h_near: float, h_far: float, delta_near: float, delta_far: float) -> float:
    if delta_near == 0.0:
        return 0.0
    d = ((2.0 * h_near + h_far) * delta_near - h_near * delta_far) / (h_near + h_far)
    if d == 0.0:
        return 0.0
    if (d > 0.0) != (delta_near > 0.0):
        return 0.0
    if (delta_near > 0.0) != (delta_far > 0.0) and abs(d) > 3.0 * abs(delta_near):
        return 3.0 * delta_near
    return d


@njit(cache=True)
def _pchip_interior(h_left: float, h_right: float, delta_left: float, delta_right: float) -> float:
    if delta_left == 0.0 or delta_right == 0.0:
        return 0.0
    if (delta_left > 0.0) != (delta_right > 0.0):
        return 0.0
    w1 = 2.0 * h_right + h_left
    w2 = h_right + 2.0 * h_left
    return (w1 + w2) / (w1 / delta_left + w2 / delta_right)


@njit(cache=True)
def _pchip_slopes(
    axis: np.ndarray,
    i: int,
    n: int,
    v0: float,
    v1: float,
    v2: float,
    v3: float,
):
    if n == 2:
        d = (v2 - v1) / (axis[1] - axis[0])
        return d, d

    if i == 0:
        h0 = axis[1] - axis[0]
        h1 = axis[2] - axis[1]
        delta0 = (v2 - v1) / h0
        delta1 = (v3 - v2) / h1
        d0 = _pchip_endpoint(h0, h1, delta0, delta1)
    else:
        h_left = axis[i] - axis[i - 1]
        h_right = axis[i + 1] - axis[i]
        delta_left = (v1 - v0) / h_left
        delta_right = (v2 - v1) / h_right
        d0 = _pchip_interior(h_left, h_right, delta_left, delta_right)

    if i + 1 == n - 1:
        h_last = axis[i + 1] - axis[i]
        h_prev = axis[i] - axis[i - 1]
        delta_last = (v2 - v1) / h_last
        delta_prev = (v1 - v0) / h_prev
        d1 = _pchip_endpoint(h_last, h_prev, delta_last, delta_prev)
    else:
        h_left = axis[i + 1] - axis[i]
        h_right = axis[i + 2] - axis[i + 1]
        delta_left = (v2 - v1) / h_left
        delta_right = (v3 - v2) / h_right
        d1 = _pchip_interior(h_left, h_right, delta_left, delta_right)

    return d0, d1


@njit(cache=True)
def _cubic_hermite_slopes(
    axis: np.ndarray,
    i: int,
    n: int,
    v0: float,
    v1: float,
    v2: float,
    v3: float,
):
    if n == 2:
        d = (v2 - v1) / (axis[1] - axis[0])
        return d, d

    if i == 0:
        d0 = (v2 - v1) / (axis[1] - axis[0])
    else:
        d0 = (v2 - v0) / (axis[i + 1] - axis[i - 1])

    if i + 1 == n - 1:
        d1 = (v2 - v1) / (axis[i + 1] - axis[i])
    else:
        d1 = (v3 - v1) / (axis[i + 2] - axis[i])

    return d0, d1


@njit(cache=True)
def _hermite_eval(t: float, h: float, y0: float, y1: float, d0: float, d1: float) -> float:
    t2 = t * t
    t3 = t2 * t
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * h * d0
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * h * d1
    )


@njit(cache=True)
def _evaluate_hermite(
    axes,
    values_flat: np.ndarray,
    strides: np.ndarray,
    points: np.ndarray,
    fill_value: float,
    nan_ignore: bool,
    slope_mode: int,
) -> np.ndarray:
    n_point = points.shape[0]
    ndim = len(axes)
    value_size = values_flat.shape[1]
    out = np.empty((n_point, value_size), dtype=np.float64)
    lo_buf = np.empty(ndim, dtype=np.int64)
    t_buf = np.empty(ndim, dtype=np.float64)
    wsum_buf = np.empty(value_size, dtype=np.float64)

    n_stencil = 1
    for _ in range(ndim):
        n_stencil *= 4
    work = np.empty((n_stencil, value_size), dtype=np.float64)

    for i in range(n_point):
        in_bounds = True
        for d in range(ndim):
            axis = axes[d]
            x = points[i, d]
            if x != x or x < axis[0] or x > axis[-1]:
                in_bounds = False
                break

            n = axis.size
            lo = np.searchsorted(axis, x, side="right") - 1
            if lo < 0:
                lo = 0
            if lo > n - 2:
                lo = n - 2

            if x == axis[-1]:
                lo = n - 2
                t = 1.0
            else:
                x0 = axis[lo]
                x1 = axis[lo + 1]
                t = (x - x0) / (x1 - x0)

            lo_buf[d] = lo
            t_buf[d] = t

        if not in_bounds:
            for k in range(value_size):
                out[i, k] = fill_value
            continue

        for c in range(n_stencil):
            tmp = c
            flat_idx = 0
            for d in range(ndim - 1, -1, -1):
                kpos = tmp % 4
                tmp //= 4
                axis = axes[d]
                n = axis.size
                idx = lo_buf[d] - 1 + kpos
                if idx < 0:
                    idx = 0
                if idx > n - 1:
                    idx = n - 1
                flat_idx += idx * strides[d]
            for k in range(value_size):
                work[c, k] = values_flat[flat_idx, k]

        if nan_ignore:
            has_nan = False
            for c in range(n_stencil):
                for k in range(value_size):
                    val = work[c, k]
                    if val != val:
                        has_nan = True
                        break
                if has_nan:
                    break
            if has_nan:
                linear_ignore_fallback(
                    values_flat,
                    strides,
                    lo_buf,
                    t_buf,
                    ndim,
                    value_size,
                    fill_value,
                    out,
                    i,
                    wsum_buf,
                )
                continue

        n_rows = n_stencil
        current = ndim
        while current > 0:
            d = current - 1
            n_lines = n_rows // 4
            axis = axes[d]
            n = axis.size
            lo = lo_buf[d]
            t = t_buf[d]
            h = axis[lo + 1] - axis[lo]
            for line in range(n_lines):
                base = line * 4
                for k in range(value_size):
                    v0 = work[base, k]
                    v1 = work[base + 1, k]
                    v2 = work[base + 2, k]
                    v3 = work[base + 3, k]
                    if slope_mode == 0:
                        d0, d1 = _pchip_slopes(axis, lo, n, v0, v1, v2, v3)
                    else:
                        d0, d1 = _cubic_hermite_slopes(axis, lo, n, v0, v1, v2, v3)
                    work[line, k] = _hermite_eval(t, h, v1, v2, d0, d1)
            n_rows = n_lines
            current -= 1

        for k in range(value_size):
            out[i, k] = work[0, k]

    return out
