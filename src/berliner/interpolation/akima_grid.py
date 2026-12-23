"""Akima 分段三次网格插值器（局部 stencil + Numba）。"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import numpy.typing as npt
from numba import njit

from ._grid_common import check_bounds, normalize_points, reshape_output
from ._hermite_base import _HermiteGridInterpolatorBase
from ._hermite_kernel import _hermite_eval
from ._numba_common import linear_ignore_fallback

NDArrayFloat = npt.NDArray[np.floating]


@njit(cache=True)
def _akima_slope_ms(ms: np.ndarray, offset: int) -> float:
    a = ms[offset]
    b = ms[offset + 1]
    c = ms[offset + 2]
    d = ms[offset + 3]
    w1 = abs(d - c)
    w2 = abs(b - a)
    denom = w1 + w2
    if denom == 0.0:
        return 0.5 * (b + c)
    return (w1 * b + w2 * c) / denom


@njit(cache=True)
def _akima_slopes(
    axis: np.ndarray,
    i: int,
    n: int,
    vals: np.ndarray,
    ms: np.ndarray,
):
    if n < 4:
        h = axis[i + 1] - axis[i]
        d = (vals[3] - vals[2]) / h
        return d, d

    # vals 对应偏移 [-2, -1, 0, 1, 2, 3]，ms[0..4] 对应
    # m_{i-2}, m_{i-1}, m_i, m_{i+1}, m_{i+2}。
    for t in range(5):
        j = i - 2 + t
        if j >= 0 and j <= n - 2:
            h = axis[j + 1] - axis[j]
            ms[t] = (vals[t + 1] - vals[t]) / h
        else:
            ms[t] = 0.0

    if i == 0:
        ms[1] = 2.0 * ms[2] - ms[3]
        ms[0] = 2.0 * ms[1] - ms[2]
    elif i == 1:
        ms[0] = 2.0 * ms[1] - ms[2]

    if i == n - 2:
        ms[3] = 2.0 * ms[2] - ms[1]
        ms[4] = 2.0 * ms[3] - ms[2]
    elif i == n - 3:
        ms[4] = 2.0 * ms[3] - ms[2]

    d0 = _akima_slope_ms(ms, 0)
    d1 = _akima_slope_ms(ms, 1)
    return d0, d1


@njit(cache=True)
def _evaluate_akima(
    axes,
    values_flat: np.ndarray,
    strides: np.ndarray,
    points: np.ndarray,
    fill_value: float,
    nan_ignore: bool,
) -> np.ndarray:
    n_point = points.shape[0]
    ndim = len(axes)
    value_size = values_flat.shape[1]
    out = np.empty((n_point, value_size), dtype=np.float64)
    lo_buf = np.empty(ndim, dtype=np.int64)
    t_buf = np.empty(ndim, dtype=np.float64)
    wsum_buf = np.empty(value_size, dtype=np.float64)
    vals_buf = np.empty(6, dtype=np.float64)
    ms_buf = np.empty(5, dtype=np.float64)

    n_stencil = 1
    for _ in range(ndim):
        n_stencil *= 6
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
                kpos = tmp % 6
                tmp //= 6
                axis = axes[d]
                n = axis.size
                idx = lo_buf[d] - 2 + kpos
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
            n_lines = n_rows // 6
            axis = axes[d]
            n = axis.size
            lo = lo_buf[d]
            t = t_buf[d]
            h = axis[lo + 1] - axis[lo]
            for line in range(n_lines):
                base = line * 6
                for k in range(value_size):
                    for p in range(6):
                        vals_buf[p] = work[base + p, k]
                    d0, d1 = _akima_slopes(axis, lo, n, vals_buf, ms_buf)
                    work[line, k] = _hermite_eval(
                        t, h, vals_buf[2], vals_buf[3], d0, d1
                    )
            n_rows = n_lines
            current -= 1

        for k in range(value_size):
            out[i, k] = work[0, k]

    return out


class AkimaGridInterpolator(_HermiteGridInterpolatorBase):
    """tensor-product Akima 分段三次插值器。

    Akima 斜率使用局部 6 点 stencil（对应原网格偏移 [-2, -1, 0, 1, 2, 3]），
    在维度上顺序降维；对长度小于 4 的轴退化为线性插值。
    """

    method: ClassVar[str] = "akima"

    def __call__(self, points: npt.ArrayLike) -> NDArrayFloat:
        points_2d, leading_shape = normalize_points(points, self.ndim)
        check_bounds(points_2d, self.axes, self.bounds_error)

        out_2d = _evaluate_akima(
            self.axes,
            self.values_flat,
            self.strides,
            points_2d,
            self.fill_value,
            self.nan_policy == "ignore",
        )

        if self.value_shape:
            out = out_2d.reshape((out_2d.shape[0],) + self.value_shape)
        else:
            out = out_2d[:, 0]
        return reshape_output(out, leading_shape, self.value_shape)
