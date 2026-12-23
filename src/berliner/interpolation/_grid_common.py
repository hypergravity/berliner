"""网格插值器共享的校验、shape 规范与缺失值策略。"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import numpy.typing as npt

NDArrayFloat = npt.NDArray[np.floating]

NAN_POLICIES = ("propagate", "ignore", "raise")


def normalize_axes(axes: Sequence[npt.ArrayLike]) -> tuple[NDArrayFloat, ...]:
    """校验并规范化单调递增的一维坐标轴。

    正式协议是 ``axes = (axis_0, ..., axis_{D-1})``，每个 ``axis`` 是一维严格
    递增数组。为避免把二维数组误当作多个轴，这里显式拒绝 ndim > 1 的 ndarray。
    """
    if isinstance(axes, np.ndarray) and axes.ndim > 1:
        raise ValueError(
            "axes must be a sequence of 1D arrays; pass a tuple of 1D arrays "
            "instead of a multi-dimensional ndarray"
        )
    normalized = []
    for axis in axes:
        arr = np.asarray(axis, dtype=float)
        if arr.ndim != 1:
            raise ValueError("each axis must be one-dimensional")
        if arr.size < 2:
            raise ValueError("each axis must contain at least two grid points")
        if not np.all(np.diff(arr) > 0):
            raise ValueError("axes must be strictly increasing")
        normalized.append(arr)
    return tuple(normalized)


def normalize_values(
    axes: tuple[NDArrayFloat, ...], values: npt.ArrayLike, *, dtype: type = float
) -> NDArrayFloat:
    """校验 values 的前导维度与 axes 一致。

    ``values.shape == (N_0, ..., N_{D-1}) + value_shape``，其中前 D 维是
    grid shape，剩余维度是输出值的 trailing shape。
    """
    array_values = np.asarray(values, dtype=dtype)
    if array_values.ndim < len(axes):
        raise ValueError(
            "values must have at least as many dimensions as there are axes"
        )
    expected_shape = tuple(axis.size for axis in axes)
    if array_values.shape[: len(axes)] != expected_shape:
        raise ValueError(
            "leading dimensions of values must match the lengths of axes"
        )
    return array_values


def normalize_points(
    points: npt.ArrayLike, ndim: int, *, dtype: type = float
) -> tuple[NDArrayFloat, tuple[int, ...]]:
    """把查询点规范化为 ``(n_total, ndim)``，并返回其前导 shape。

    输入 shape 统一为 ``(..., ndim)``：

    - 单点：``(ndim,)`` -> 前导 shape 为 ``()``
    - 平坦 batch：``(n_points, ndim)`` -> 前导 shape 为 ``(n_points,)``
    - 任意前导维度：``(a, b, ndim)`` -> 前导 shape 为 ``(a, b)``

    对 1D 网格（``ndim == 1``），输入应为 ``(..., 1)``；这避免了把一维数组
    ``(n,)`` 同时解释为“单点”和“batch”的歧义。
    """
    arr = np.asarray(points, dtype=dtype)
    if arr.ndim == 0 or arr.shape[-1] != ndim:
        raise ValueError(
            f"points must have shape (..., {ndim}); got {arr.shape}"
        )
    leading_shape = tuple(arr.shape[:-1])
    return arr.reshape(-1, ndim), leading_shape


def reshape_output(
    out_shaped: NDArrayFloat,
    leading_shape: tuple[int, ...],
    value_shape: tuple[int, ...],
) -> NDArrayFloat:
    """把 ``(n_total,) + value_shape`` 输出恢复为目标 shape。"""
    if leading_shape == ():
        return out_shaped[0]
    return out_shaped.reshape(leading_shape + tuple(value_shape))


def validate_nan_policy(nan_policy: str) -> str:
    if nan_policy not in NAN_POLICIES:
        raise ValueError(
            f"nan_policy must be one of {NAN_POLICIES}, got {nan_policy!r}"
        )
    return nan_policy


def check_values_for_nan_policy(values: NDArrayFloat, nan_policy: str) -> None:
    """对 'raise' 策略，在构造阶段直接拒绝含 NaN 的数据。"""
    if nan_policy == "raise" and np.isnan(values).any():
        raise ValueError(
            "values contain NaN but nan_policy='raise'; fill missing values "
            "first or choose nan_policy='propagate'/'ignore'"
        )


def check_bounds(
    points: NDArrayFloat,
    axes: tuple[NDArrayFloat, ...],
    bounds_error: bool,
) -> None:
    """在需要时报错越界查询；NaN 查询点也视为越界。"""
    if not bounds_error:
        return
    bad_mask = np.zeros(points.shape[0], dtype=bool)
    for dim, axis in enumerate(axes):
        x = points[:, dim]
        bad_mask |= np.isnan(x) | (x < axis[0]) | (x > axis[-1])
    if np.any(bad_mask):
        bad = np.flatnonzero(bad_mask)[:5]
        raise ValueError(f"query points out of bounds at rows {bad.tolist()}")


def compute_strides(axes: tuple[NDArrayFloat, ...]) -> npt.NDArray[np.int64]:
    strides = np.empty(len(axes), dtype=np.int64)
    running = 1
    for i in range(len(axes) - 1, -1, -1):
        strides[i] = running
        running *= axes[i].size
    return strides


def grid_from_flatten_array(
    flat_points: npt.ArrayLike,
    values: npt.ArrayLike | None = None,
    *,
    n_dim: int | None = None,
) -> tuple[tuple[NDArrayFloat, ...], np.ndarray]:
    """从平坦的网格点数组还原 ``(axes, dense_values)``。

    支持两种调用方式：

    1. ``flat_points`` 形状 ``(n_points, n_dim)``，``values`` 形状
       ``(n_points, *value_shape)``；
    2. ``flat_points`` 形状 ``(n_points, n_dim + n_value_cols)``，只传
       ``n_dim``，把前 ``n_dim`` 列解释为坐标、剩余列解释为值。

    该函数假设这些行可以组成一个完整的 rectilinear grid；如果不是完整
    张量网格（有缺失组合或重复点），会抛出清晰的 ``ValueError``。
    """
    raw = np.asarray(flat_points)
    if raw.ndim != 2:
        raise ValueError(
            f"flat_points must be a 2D array with shape (n_points, n_dim); got {raw.shape}"
        )
    n_points, n_cols = raw.shape
    if n_points == 0:
        raise ValueError("flat_points must contain at least one point")

    if values is None:
        if n_dim is None:
            raise ValueError(
                "values must be provided, or pass n_dim to split trailing "
                "value columns from flat_points"
            )
        if not (1 <= n_dim < n_cols):
            raise ValueError(
                f"n_dim must satisfy 1 <= n_dim < {n_cols}; got {n_dim}"
            )
        coords = raw[:, :n_dim]
        vals = raw[:, n_dim:]
        ndim = n_dim
    else:
        if n_dim is not None and n_dim != n_cols:
            raise ValueError(
                f"n_dim={n_dim} does not match flat_points.shape[1]={n_cols}"
            )
        coords = raw
        vals = np.asarray(values)
        if vals.ndim < 1 or vals.shape[0] != n_points:
            raise ValueError(
                "values first dimension must match the number of flat points"
            )
        ndim = n_cols

    coords = np.asarray(coords, dtype=float)
    axes_list = []
    for d in range(ndim):
        axis = np.unique(coords[:, d])
        if axis.size < 2:
            raise ValueError(
                f"axis {d} has fewer than two unique coordinates; cannot form a grid"
            )
        axes_list.append(axis)
    axes = tuple(axes_list)

    grid_shape = tuple(axis.size for axis in axes)
    if int(np.prod(grid_shape, dtype=np.int64)) != n_points:
        raise ValueError(
            "flat_points do not form a complete rectilinear grid: "
            f"n_points={n_points} != prod({grid_shape})"
        )

    indices = np.empty((n_points, ndim), dtype=np.int64)
    for d, axis in enumerate(axes):
        idx = np.searchsorted(axis, coords[:, d])
        if np.any(idx >= axis.size) or not np.all(axis[idx] == coords[:, d]):
            raise ValueError(
                "flat_points coordinates are inconsistent with reconstructed axes"
            )
        indices[:, d] = idx

    strides = compute_strides(axes)
    flat_indices = indices @ strides
    if np.unique(flat_indices).size != n_points:
        raise ValueError("flat_points contain duplicate grid coordinates")

    value_shape = vals.shape[1:]
    out_dtype = vals.dtype if np.issubdtype(vals.dtype, np.floating) else float
    dense = np.empty(grid_shape + value_shape, dtype=out_dtype)
    if value_shape:
        dense.reshape((-1,) + value_shape)[flat_indices] = vals
    else:
        dense.reshape(-1)[flat_indices] = vals
    return axes, dense


class FlattenArrayInitMixin:
    """提供从平坦网格点数组构造 interpolator 的 classmethod。"""

    @classmethod
    def init_from_flatten_array(
        cls,
        flat_points: npt.ArrayLike,
        values: npt.ArrayLike | None = None,
        *,
        n_dim: int | None = None,
        **kwargs,
    ):
        axes, dense_values = grid_from_flatten_array(
            flat_points, values, n_dim=n_dim
        )
        return cls(axes, dense_values, **kwargs)
