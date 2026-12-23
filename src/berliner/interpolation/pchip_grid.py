"""PCHIP（保形单调分段三次 Hermite）网格插值器。"""

from __future__ import annotations

from typing import ClassVar

from ._hermite_base import _HermiteGridInterpolatorBase


class PchipGridInterpolator(_HermiteGridInterpolatorBase):
    """tensor-product PCHIP 插值器。

    与 ``scipy.interpolate.PchipInterpolator`` 的斜率规则一致，但只在查询点
    附近的 4^ndim 局部 stencil 上计算，因而不会像 SciPy 的
    ``RegularGridInterpolator(method='pchip')`` 那样在 25M 级网格上构造
    全量中间数组。``nan_policy`` 支持 ``propagate`` / ``ignore`` / ``raise``；
    ``ignore`` 在局部 stencil 含 NaN 时退化为有限角点上的线性插值。
    """

    _slope_mode: ClassVar[int] = 0
    method: ClassVar[str] = "pchip"
