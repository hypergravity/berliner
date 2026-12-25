"""One-dimensional shape-preserving cubic Hermite (PCHIP) curves."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

NDArrayFloat = npt.NDArray[np.floating]


def _edge_slope(
    h0: NDArrayFloat | float,
    h1: NDArrayFloat | float,
    m0: NDArrayFloat | float,
    m1: NDArrayFloat | float,
) -> NDArrayFloat:
    """Return the Fritsch--Carlson one-sided endpoint slope."""
    slope = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    slope = np.where(np.sign(slope) != np.sign(m0), 0.0, slope)
    clip = (np.sign(m0) != np.sign(m1)) & (np.abs(slope) > 3.0 * np.abs(m0))
    return np.where(clip, 3.0 * m0, slope)


def _pchip_slopes(x: NDArrayFloat, y: NDArrayFloat) -> NDArrayFloat:
    """Compute Fritsch--Carlson derivatives along axis 0."""
    n_points = x.size
    if y.shape[0] != n_points:
        raise ValueError("x and y must have the same length along axis 0")
    if n_points == 2:
        delta = (y[1] - y[0]) / (x[1] - x[0])
        return np.stack([delta, delta], axis=0)

    h = np.diff(x)
    broadcast_shape = (-1,) + (1,) * (y.ndim - 1)
    h_b = h.reshape(broadcast_shape)
    delta = np.diff(y, axis=0) / h_b
    slopes = np.zeros_like(y, dtype=float)

    h_prev = h_b[:-1]
    h_next = h_b[1:]
    delta_prev = delta[:-1]
    delta_next = delta[1:]
    w1 = 2.0 * h_next + h_prev
    w2 = h_next + 2.0 * h_prev
    same_sign = delta_prev * delta_next > 0.0
    weighted = np.divide(
        w1,
        delta_prev,
        out=np.zeros_like(delta_prev),
        where=np.abs(delta_prev) > 0.0,
    ) + np.divide(
        w2,
        delta_next,
        out=np.zeros_like(delta_next),
        where=np.abs(delta_next) > 0.0,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        interior = np.where(same_sign, (w1 + w2) / weighted, 0.0)
    slopes[1:-1] = interior
    slopes[0] = _edge_slope(h[0], h[1], delta[0], delta[1])
    slopes[-1] = _edge_slope(h[-1], h[-2], delta[-1], delta[-2])
    return slopes


def _hermite_value(
    h: NDArrayFloat | float,
    t: NDArrayFloat | float,
    y0: NDArrayFloat | float,
    y1: NDArrayFloat | float,
    d0: NDArrayFloat | float,
    d1: NDArrayFloat | float,
) -> NDArrayFloat:
    """Evaluate a cubic Hermite segment."""
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1


def _hermite_derivative(
    h: NDArrayFloat | float,
    t: NDArrayFloat | float,
    y0: NDArrayFloat | float,
    y1: NDArrayFloat | float,
    d0: NDArrayFloat | float,
    d1: NDArrayFloat | float,
) -> NDArrayFloat:
    """Return the derivative of a cubic Hermite segment with respect to x."""
    t2 = t * t
    c00 = 6.0 * t2 - 6.0 * t
    c10 = 3.0 * t2 - 4.0 * t + 1.0
    c01 = -6.0 * t2 + 6.0 * t
    c11 = 3.0 * t2 - 2.0 * t
    return (c00 * y0 + c01 * y1) / h + c10 * d0 + c11 * d1


class PchipCurve:
    """One-dimensional PCHIP interpolant with analytic derivatives.

    The curve is built along the first axis of ``y`` and preserves monotonicity
    of monotone data, so it is suitable for smooth forward models and
    derivative-based inference.

    Parameters
    ----------
    x : npt.ArrayLike
        Strictly increasing coordinates with shape ``(n,)``.
    y : npt.ArrayLike
        Values with shape ``(n, ...)``; interpolation is along the first axis.
    bounds_error : bool, optional
        If ``True``, raise ``ValueError`` for out-of-range queries; otherwise
        return ``fill_value``.
    fill_value : float, optional
        Fill value for out-of-range queries.

    Raises
    ------
    ValueError
        If ``x`` is not a finite strictly increasing 1-D array, if ``y`` does
        not have compatible length, or if ``bounds_error`` is requested and a
        query is out of range.
    """

    def __init__(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        *,
        bounds_error: bool = False,
        fill_value: float = np.nan,
    ) -> None:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if x_arr.ndim != 1 or x_arr.size < 2:
            raise ValueError("x must be a one-dimensional array with at least two points")
        if y_arr.ndim < 1 or y_arr.shape[0] != x_arr.size:
            raise ValueError("y must have length len(x) along axis 0")
        if np.any(~np.isfinite(x_arr)):
            raise ValueError("x must be finite")
        if np.any(np.diff(x_arr) <= 0.0):
            raise ValueError("x must be strictly increasing")
        self.x = x_arr
        self.y = y_arr
        self.bounds_error = bool(bounds_error)
        self.fill_value = float(fill_value)
        self.slopes = _pchip_slopes(x_arr, y_arr)

    @property
    def ndim(self) -> int:
        """Dimensionality of the interpolated value array."""
        return self.y.ndim - 1

    def __call__(self, x_new: npt.ArrayLike) -> NDArrayFloat:
        """Evaluate the curve at one or more coordinates.

        Parameters
        ----------
        x_new : npt.ArrayLike
            Query coordinates.

        Returns
        -------
        npt.NDArray[np.floating]
            Interpolated values with shape ``np.shape(x_new) + y.shape[1:]``.
        """
        query = np.asarray(x_new, dtype=float)
        lead_shape = query.shape
        flat = query.reshape(-1)
        inside = (flat >= self.x[0]) & (flat <= self.x[-1])
        if np.any(~inside) and self.bounds_error:
            raise ValueError(
                f"x_new outside curve range [{self.x[0]:g}, {self.x[-1]:g}]"
            )
        out = np.full(
            (flat.size,) + self.y.shape[1:],
            self.fill_value,
            dtype=float,
        )
        if np.any(inside):
            points = flat[inside]
            index = np.clip(
                np.searchsorted(self.x, points, side="right") - 1,
                0,
                self.x.size - 2,
            )
            h = self.x[index + 1] - self.x[index]
            fraction = (points - self.x[index]) / h
            expand: tuple[int, ...] = (index.size,) + (1,) * self.ndim
            h_b = h.reshape(expand)
            t_b = fraction.reshape(expand)
            out[inside] = _hermite_value(
                h_b,
                t_b,
                self.y[index],
                self.y[index + 1],
                self.slopes[index],
                self.slopes[index + 1],
            )
        return out.reshape(lead_shape + self.y.shape[1:])

    def derivative(self, x_new: npt.ArrayLike) -> NDArrayFloat:
        """Evaluate the analytic derivative of the curve.

        Parameters
        ----------
        x_new : npt.ArrayLike
            Query coordinates.

        Returns
        -------
        npt.NDArray[np.floating]
            Derivatives with shape ``np.shape(x_new) + y.shape[1:]``.
        """
        query = np.asarray(x_new, dtype=float)
        lead_shape = query.shape
        flat = query.reshape(-1)
        inside = (flat >= self.x[0]) & (flat <= self.x[-1])
        if np.any(~inside) and self.bounds_error:
            raise ValueError(
                f"x_new outside curve range [{self.x[0]:g}, {self.x[-1]:g}]"
            )
        out = np.full(
            (flat.size,) + self.y.shape[1:],
            self.fill_value,
            dtype=float,
        )
        if np.any(inside):
            points = flat[inside]
            index = np.clip(
                np.searchsorted(self.x, points, side="right") - 1,
                0,
                self.x.size - 2,
            )
            h = self.x[index + 1] - self.x[index]
            fraction = (points - self.x[index]) / h
            expand: tuple[int, ...] = (index.size,) + (1,) * self.ndim
            h_b = h.reshape(expand)
            t_b = fraction.reshape(expand)
            out[inside] = _hermite_derivative(
                h_b,
                t_b,
                self.y[index],
                self.y[index + 1],
                self.slopes[index],
                self.slopes[index + 1],
            )
        return out.reshape(lead_shape + self.y.shape[1:])

    def invert_roots(self, y_new: float) -> NDArrayFloat:
        """Return all roots of ``curve(x) = y_new`` sorted by ``x``.

        Parameters
        ----------
        y_new : float
            Target value.

        Returns
        -------
        npt.NDArray[np.floating]
            Sorted root coordinates; empty when the target is not reached.

        Raises
        ------
        ValueError
            If the curve is not one-dimensional or ``y_new`` is not finite.
        """
        if self.y.ndim != 1:
            raise ValueError("invert_roots requires a one-dimensional y array")
        target = float(y_new)
        if not np.isfinite(target):
            raise ValueError("y_new must be finite")
        roots: list[float] = []
        exact = np.flatnonzero(
            np.isclose(self.y, target, rtol=0.0, atol=1.0e-12)
        )
        if exact.size:
            roots.append(float(self.x[exact[0]]))
        for index in range(self.x.size - 1):
            y0 = float(self.y[index])
            y1 = float(self.y[index + 1])
            if y0 == y1 or (y0 - target) * (y1 - target) >= 0.0:
                continue
            h = float(self.x[index + 1] - self.x[index])
            d0 = float(self.slopes[index])
            d1 = float(self.slopes[index + 1])
            f0 = y0 - target
            t_lo = 0.0
            t_hi = 1.0
            for _ in range(48):
                midpoint = 0.5 * (t_lo + t_hi)
                value = (
                    float(_hermite_value(h, midpoint, y0, y1, d0, d1))
                    - target
                )
                if (value < 0.0) == (f0 < 0.0):
                    t_lo = midpoint
                else:
                    t_hi = midpoint
            t_root = 0.5 * (t_lo + t_hi)
            roots.append(float(self.x[index] + t_root * h))
        roots.sort()
        deduplicated: list[float] = []
        for root in roots:
            if not deduplicated or abs(root - deduplicated[-1]) > 1.0e-10:
                deduplicated.append(root)
        return np.asarray(deduplicated, dtype=float)

    def invert(self, y_new: npt.ArrayLike) -> NDArrayFloat:
        """Invert a monotone one-dimensional curve.

        Parameters
        ----------
        y_new : npt.ArrayLike
            Target values.

        Returns
        -------
        npt.NDArray[np.floating]
            Coordinates with shape ``np.shape(y_new)``.

        Raises
        ------
        ValueError
            If ``y`` is not one-dimensional monotone data, or if
            ``bounds_error`` is set and a target lies outside the curve.
        """
        if self.y.ndim != 1:
            raise ValueError("invert requires a one-dimensional y array")
        values = self.y
        steps = np.diff(values)
        if not (np.all(steps >= 0.0) or np.all(steps <= 0.0)):
            raise ValueError("invert requires monotone y values")
        orientation = 1.0 if np.all(steps >= 0.0) else -1.0
        ordered = orientation * values
        slopes = orientation * self.slopes
        targets = np.asarray(y_new, dtype=float)
        lead_shape = targets.shape
        flat = targets.reshape(-1)
        ordered_targets = orientation * flat
        inside = (ordered_targets >= ordered[0]) & (ordered_targets <= ordered[-1])
        if np.any(~inside) and self.bounds_error:
            raise ValueError(
                f"y_new outside curve range [{values.min():g}, {values.max():g}]"
            )
        out = np.full(flat.size, self.fill_value, dtype=float)
        if np.any(inside):
            query = ordered_targets[inside]
            index = np.searchsorted(ordered, query, side="left")
            exact = (index < ordered.size) & (
                ordered[np.minimum(index, ordered.size - 1)] == query
            )
            result = np.empty(query.size, dtype=float)
            if np.any(exact):
                result[exact] = self.x[index[exact]]
            if np.any(~exact):
                points = query[~exact]
                upper = index[~exact]
                lower = upper - 1
                h = self.x[lower + 1] - self.x[lower]
                y0 = ordered[lower]
                y1 = ordered[lower + 1]
                d0 = slopes[lower]
                d1 = slopes[lower + 1]
                t_lo = np.zeros(points.size, dtype=float)
                t_hi = np.ones(points.size, dtype=float)
                for _ in range(48):
                    midpoint = 0.5 * (t_lo + t_hi)
                    predicted = _hermite_value(h, midpoint, y0, y1, d0, d1)
                    below = predicted < points
                    t_lo = np.where(below, midpoint, t_lo)
                    t_hi = np.where(below, t_hi, midpoint)
                fraction = 0.5 * (t_lo + t_hi)
                result[~exact] = self.x[lower] + fraction * h
            out[inside] = result
        return out.reshape(lead_shape)
