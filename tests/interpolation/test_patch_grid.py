"""Tests for the multi-patch mosaic grid interpolator."""

from __future__ import annotations

import joblib
import numpy as np
import pytest

from berliner.interpolation import Patch, PatchGridInterpolator


class _LinearBlendPolicy:
    """Toy policy: two patches with a linear weight between x=0.5 and x=1.5."""

    def select(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = points[:, 0]
        w1 = np.clip((x - 0.5) / 1.0, 0.0, 1.0)
        ids = np.stack(
            [np.zeros(x.size, dtype=np.int64), np.ones(x.size, dtype=np.int64)], axis=1
        )
        weights = np.stack([1.0 - w1, w1], axis=1)
        return ids, weights


def _constant_patch(patch_id: int, value: float, x_lo: float, x_hi: float) -> Patch:
    axes = (np.array([x_lo, x_hi], dtype=float), np.array([0.0, 1.0], dtype=float))
    values = np.full((2, 2, 1), value, dtype=float)
    return Patch(axes=axes, values=values, patch_id=patch_id)


def test_single_patch_bilinear_and_batch_shape() -> None:
    axes = (np.array([0.0, 1.0, 2.0]), np.array([0.0, 2.0]))
    values = np.array([[0.0, 2.0], [1.0, 3.0], [2.0, 4.0]])[:, :, None]
    grid = PatchGridInterpolator(patches=(Patch(axes=axes, values=values),))
    points = np.array([[[0.5, 1.0], [1.25, 0.5]], [[2.0, 2.0], [1.0, 1.0]]])
    out = grid(points)
    assert out.shape == (2, 2, 1)
    np.testing.assert_allclose(out[0, 0, 0], 1.5)
    np.testing.assert_allclose(out[0, 1, 0], 1.75)
    np.testing.assert_allclose(out[1, 0, 0], 4.0)
    np.testing.assert_allclose(out[1, 1, 0], 2.0)


def test_mosaic_non_overlapping_and_out_of_domain() -> None:
    p0 = _constant_patch(10, 1.0, 0.0, 1.0)
    p1 = _constant_patch(20, 2.0, 2.0, 3.0)
    grid = PatchGridInterpolator(patches=(p0, p1), fill_value=-99.0)
    points = np.array([[0.5, 0.5], [2.5, 0.5], [1.5, 0.5]])
    out = grid(points)
    np.testing.assert_allclose(out[:, 0], [1.0, 2.0, -99.0])
    with pytest.raises(ValueError):
        PatchGridInterpolator(patches=(p0, p1), bounds_error=True)(points)


def test_policy_weighted_blend_and_extra_coordinate_columns() -> None:
    # Points have three columns: (blend_x, unused, y).
    p0 = Patch(
        axes=(np.array([0.0, 2.0]), np.array([0.0, 1.0])),
        values=np.full((2, 2, 1), 1.0),
        patch_id=0,
        coord_indices=(0, 2),
    )
    p1 = Patch(
        axes=(np.array([0.0, 2.0]), np.array([0.0, 1.0])),
        values=np.full((2, 2, 1), 3.0),
        patch_id=1,
        coord_indices=(0, 2),
    )

    class _Policy:
        def select(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            x = points[:, 0]
            w = np.clip((x - 0.5) / 1.0, 0.0, 1.0)
            ids = np.stack(
                [np.zeros(x.size, dtype=np.int64), np.ones(x.size, dtype=np.int64)],
                axis=1,
            )
            weights = np.stack([1.0 - w, w], axis=1)
            return ids, weights

    grid = PatchGridInterpolator(patches=(p0, p1), policy=_Policy(), input_ndim=3)
    points = np.array([[0.5, 123.0, 0.5], [1.0, -7.0, 0.5], [1.5, 0.0, 0.5]])
    out = grid(points)
    np.testing.assert_allclose(out[:, 0], [1.0, 2.0, 3.0])


def test_evaluate_weighted_normalizes_weights() -> None:
    p0 = _constant_patch(0, 1.0, 0.0, 2.0)
    p1 = _constant_patch(1, 4.0, 0.0, 2.0)
    grid = PatchGridInterpolator(patches=(p0, p1))
    points = np.array([[0.5, 0.5], [1.5, 0.5]])
    ids = np.array([[0, 1], [0, 1]])
    weights = np.array([[1.0, 3.0], [0.0, 0.0]])
    out = grid.evaluate_weighted(points, ids, weights)
    np.testing.assert_allclose(out[:, 0], [3.25, np.nan])


def test_clamp_and_no_clamp() -> None:
    p = _constant_patch(0, 5.0, 0.0, 1.0)
    p_clamp = Patch(axes=p.axes, values=p.values, patch_id=0, clamp=True)
    pts = np.array([[-1.0, 0.5], [2.0, 0.5]])
    ids = np.zeros((2, 1), dtype=np.int64)
    weights = np.ones((2, 1))
    np.testing.assert_allclose(
        PatchGridInterpolator((p_clamp,)).evaluate_weighted(pts, ids, weights)[:, 0],
        [5.0, 5.0],
    )
    np.testing.assert_allclose(
        PatchGridInterpolator((p,)).evaluate_weighted(pts, ids, weights)[:, 0],
        [np.nan, np.nan],
    )


def test_overlap_without_policy_uses_first_patch() -> None:
    p0 = _constant_patch(0, 1.0, 0.0, 2.0)
    p1 = _constant_patch(1, 2.0, 0.0, 2.0)
    grid = PatchGridInterpolator(patches=(p0, p1))
    np.testing.assert_allclose(grid(np.array([[1.0, 0.5]]))[0, 0], 1.0)


def test_invalid_policy_outputs_raise() -> None:
    p = _constant_patch(0, 1.0, 0.0, 2.0)
    points = np.array([[1.0, 0.5]])

    class _BadShape:
        def select(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return np.zeros((2, 1), dtype=np.int64), np.ones((2, 1))

    with pytest.raises(ValueError):
        PatchGridInterpolator(patches=(p,), policy=_BadShape())(points)

    grid = PatchGridInterpolator(patches=(p,))
    with pytest.raises(ValueError):
        grid.evaluate_weighted(points, [[0]], [[-1.0]])
    with pytest.raises(ValueError):
        grid.evaluate_weighted(points, [[99]], [[1.0]])


def test_joblib_roundtrip(tmp_path) -> None:
    p0 = _constant_patch(0, 1.0, 0.0, 1.0)
    p1 = _constant_patch(1, 2.0, 2.0, 3.0)
    grid = PatchGridInterpolator(patches=(p0, p1))
    path = tmp_path / "patch_grid.joblib"
    joblib.dump(grid, path)
    loaded = joblib.load(path)
    points = np.array([[0.5, 0.5], [2.5, 0.5]])
    np.testing.assert_allclose(loaded(points), grid(points))
