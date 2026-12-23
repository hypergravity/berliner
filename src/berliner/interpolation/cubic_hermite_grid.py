"""局部三次 Hermite（Catmull-Rom 型有限差分斜率）网格插值器。"""

from __future__ import annotations

from typing import ClassVar

from ._hermite_base import _HermiteGridInterpolatorBase


class CubicHermiteGridInterpolator(_HermiteGridInterpolatorBase):
    """基于局部 4 点 stencil 的 C1 三次 Hermite 插值器。

    斜率使用中心差分，边界处使用单侧差分；与 PCHIP 相比不保单调性，
    可能出现过冲，但计算量相同，适合作为“非保形三次插值”的对照方案。
    """

    _slope_mode: ClassVar[int] = 1
    method: ClassVar[str] = "cubic_hermite"
