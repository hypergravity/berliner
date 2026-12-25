# Interpolation

## Shape contract

All grid interpolators in `berliner.interpolation` share the same interface
and data layout:

```text
axes   = (axis_0, ..., axis_{D-1})       # strictly increasing 1D arrays
values.shape = (N_0, ..., N_{D-1}) + value_shape
points.shape = (..., D)
output.shape = points.shape[:-1] + value_shape
```

The trailing `value_shape` lets a single grid store many observables at once
(for example 10 magnitudes) and interpolate them together.

Flat scatter input is accepted through a constructor classmethod:

```python
interp = NumbaRegularGridInterpolator.init_from_flatten_array(
    flat_points,   # (n_points, n_dim)
    flat_values,   # (n_points, ...)
)
```

This is the natural entry point after concatenating track tables into one
array.

## Implementations

| Class | Method | Notes |
| --- | --- | --- |
| `RegularGridInterpolator` | linear | pure NumPy reference / SciPy-compatible |
| `UniformGridInterpolator` | linear | optimized uniform spacing |
| `RectifiedGridInterpolator` | linear | rectified index space |
| `NumbaRegularGridInterpolator` | linear | Numba-compiled, default high-performance path |
| `NumbaRegularGridInterpolatorFloat32` | linear | float32 variant |
| `NearestGridInterpolator` | nearest | fast but discontinuous |
| `PchipGridInterpolator` | PCHIP | shape-preserving nonlinear, accuracy-first |
| `CubicHermiteGridInterpolator` | cubic Hermite | speed/accuracy compromise |
| `CubicSplineGridInterpolator` | cubic spline | smooth, global support |
| `AkimaGridInterpolator` | Akima | piecewise cubic, robust to local outliers |

All grid interpolators accept a `nan_policy` for missing grid values and
`bounds_error` / `fill_value` for out-of-bounds queries.

### One-dimensional PCHIP curve

`PchipCurve(x, y)` is a standalone 1D shape-preserving cubic Hermite curve for
evolutionary relations such as `log_age(eep)`, `EEP(log_age)`, or column
values along a synthetic track. It provides:

- `curve(x_new)` and `curve.derivative(x_new)` with analytic derivatives,
  sharing SciPy's PCHIP slopes;
- `curve.invert(y_new)` for monotone relations (used by `age_to_eep`,
  `forward_star`, and `synthesize_isochrone`);
- `curve.invert_roots(y_new)` for non-monotone mass relations where a single
  age contour can cross a track more than once.

`PchipCurve` also accepts a trailing value axis, so one curve can interpolate
several columns together. `age_to_eep`, `synthesize_isochrone`, and
`forward_star` use it by default (`interpolation="pchip"`) and keep
`interpolation="linear"` as an explicit fallback.

## Recommended choices

Based on the benchmark in `benchmark/results/regular_grid_latest.md`:

- **Default high-performance path**: `NumbaRegularGridInterpolator`
  (`berliner_linear_numba`).
- **Accuracy-first**: `PchipGridInterpolator` — shape-preserving, about
  20–25x slower in batch than the linear Numba path, but still microseconds
  per point for small batches and essentially zero construction cost.
- **Speed/accuracy compromise**: `CubicHermiteGridInterpolator`.

The float32 variant provides only about a 1.02x speedup on the tested
workload, so float64 remains the default.

## Benchmarks

The interpolation benchmark uses realistic 4D/5D MIST-scale grids with ten
observables, single-threaded, and compares berliner implementations with SciPy
interpolators. See {doc}`../benchmarks/interpolation`.
