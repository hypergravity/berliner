"""Numba 插值内核共用的底层辅助函数。"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def linear_ignore_fallback(
    values_flat: np.ndarray,
    strides: np.ndarray,
    lo_buf: np.ndarray,
    t_buf: np.ndarray,
    ndim: int,
    value_size: int,
    fill_value: float,
    out: np.ndarray,
    row: int,
    wsum_buf: np.ndarray,
) -> None:
    """在缺失值策略为 ignore 时，用有限角点做线性回退。"""
    for k in range(value_size):
        out[row, k] = 0.0
        wsum_buf[k] = 0.0

    n_corner = 1 << ndim
    for corner in range(n_corner):
        tmp = corner
        flat_idx = 0
        weight = 1.0
        for d in range(ndim - 1, -1, -1):
            bit = tmp % 2
            tmp //= 2
            idx = lo_buf[d] + bit
            flat_idx += idx * strides[d]
            if bit == 1:
                weight *= t_buf[d]
            else:
                weight *= 1.0 - t_buf[d]

        if weight != 0.0:
            for k in range(value_size):
                val = values_flat[flat_idx, k]
                if val == val:
                    out[row, k] += weight * val
                    wsum_buf[k] += weight

    for k in range(value_size):
        if wsum_buf[k] > 0.0:
            out[row, k] /= wsum_buf[k]
        else:
            out[row, k] = fill_value
