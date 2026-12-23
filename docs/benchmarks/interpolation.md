# Interpolation benchmark

## Setup

- Realistic 4D and 5D MIST-scale grids, arbitrary non-uniform spacing.
- 10 observables per grid point, all interpolated together.
- Single-threaded runs.
- Compared methods: berliner linear (NumPy, uniform, rectified, Numba,
  float32), berliner nonlinear (PCHIP, cubic Hermite, cubic spline, Akima,
  nearest), and SciPy `RegularGridInterpolator` linear/cubic.

## Results

The full table is in `benchmark/results/regular_grid_latest.md`. Key points:

- `NumbaRegularGridInterpolator` is the fastest general linear path and
  outperforms SciPy by a wide margin in batch mode.
- `PchipGridInterpolator` is roughly 20–25x slower than the Numba linear path
  in batch, but shape-preserving and accurate; construction cost is negligible.
- `CubicHermiteGridInterpolator` sits between the two in both speed and
  accuracy.
- The float32 Numba variant is only about 1.02x faster on the tested workload,
  so float64 remains the default.

## Recommendations

| Priority | Class |
| --- | --- |
| Default high performance | `NumbaRegularGridInterpolator` |
| Accuracy first | `PchipGridInterpolator` |
| Speed/accuracy balance | `CubicHermiteGridInterpolator` |

## Reproduce

```bash
python benchmark/benchmark_regular_grid.py
```
