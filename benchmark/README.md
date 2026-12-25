# Benchmarks

This directory stores development-time benchmark scripts and saved results.

Current focus:

- compare multiple interpolation schemes under fixed single-core settings
- cover linear, nearest, and higher-order/local schemes:
  - `scipy.interpolate.RegularGridInterpolator` (linear reference)
  - `berliner.interpolation.NumbaRegularGridInterpolator` (linear, float64)
  - `berliner.interpolation.NumbaRegularGridInterpolatorFloat32` (linear, float32 storage/compute)
  - `berliner.interpolation.RectifiedGridInterpolator` (linear index-space fast path)
  - `berliner.interpolation.NearestGridInterpolator`
  - `berliner.interpolation.PchipGridInterpolator`
  - `berliner.interpolation.CubicHermiteGridInterpolator`
  - `berliner.interpolation.CubicSplineGridInterpolator`
  - `berliner.interpolation.AkimaGridInterpolator`
- use realistic MIST-like grid sizes (4D `171 x 17 x 5 x 1721`, a 10-observable batch case such as 10 magnitudes, and 5D rotation-like cases)
- report query time, build time, analytical accuracy, and missing-value behavior
- all timing runs pin common threaded BLAS/OpenMP runtimes to 1 core

Recommendations:

- default high-performance path: `berliner_linear_numba`
- accuracy-first: `berliner_pchip` (best RMS in the 4D analytic benchmark, ~9 us single query, near-zero build cost, ~20-25x batch query cost vs linear)
- speed/accuracy trade-off: `berliner_cubic_hermite` (faster than PCHIP, lower accuracy)
- memory/float32 variant: `berliner_linear_numba_f32` (`NumbaRegularGridInterpolatorFloat32`) when float32 precision is acceptable

Usage:

```bash
PYTHONPATH=src python benchmark/benchmark_regular_grid.py
```

To save results:

```bash
PYTHONPATH=src python benchmark/benchmark_regular_grid.py \
  --json-out benchmark/results/regular_grid_latest.json \
  --md-out benchmark/results/regular_grid_latest.md
```

Important notes:

- Numba JIT compilation is excluded from query timing by warming up before measurement.
- `CubicSplineGridInterpolator` build time includes `scipy.ndimage.spline_filter` preprocessing.
- Linear / nearest / PCHIP / cubic Hermite / Akima support `nan_policy` in `propagate`, `ignore`, `raise`.
- Global cubic B-spline supports `propagate` and `raise`; it cannot locally ignore NaNs because spline coefficients are global.

## Sampler benchmark

Samplers are benchmarked with a standardised sampler API on:

- 4D standard-normal Gaussian target (accuracy, ESS, timing)
- Multinest eggbox target on `[0,1]^2` (13 equal modes, mode coverage, TV mode mass)

Report and posterior plots:

- `results/sampler_latest.md`
- `results/sampler_latest.json`
- `results/sampler_gaussian_posterior.png`
- `results/sampler_eggbox_posterior.png`

Usage:

```bash
PYTHONPATH=src python benchmark/benchmark_samplers.py
```

Optional external backends are declared under `pyproject.toml` extra `sampling`
(`emcee==3.1.6`, `dynesty==2.1.5`).

## EEP convention and published-isochrone benchmark

`benchmark/benchmark_eep_isochrones.py` audits the versioned EEP conventions
(MIST v1.2/v2.5, PARSEC v1.2s/v2.0) against the published tracks and compares
the synthesized isochrone at `log_age=9` with the corresponding official
published isochrone. Results:

- `results/eep_isochrone_latest.md`
- `results/eep_isochrone_latest.json`
- `results/eep_isochrone_validation.png`

Usage:

```bash
PYTHONPATH=src python benchmark/benchmark_eep_isochrones.py --n-jobs auto \
  --iso-cache-dir /path/to/pre-extracted-mist-isos
```

`--n-jobs auto` sizes the joblib worker pool from the currently idle CPUs;
`--interpolation` selects `pchip` (default) or `linear`. The optional
`--iso-cache-dir` avoids re-extracting the large MIST published isochrone
archives (`<version>_solar.iso`).

## Shape contract

- `axes = (axis_0, ..., axis_{D-1})`, each axis is 1D strictly increasing, length >= 2.
- `values.shape == (N_0, ..., N_{D-1}) + value_shape`.
- `points.shape == (..., D)`; result shape is `points.shape[:-1] + value_shape`.
- For 1D grids, queries are `(..., 1)` to avoid `(n,)` ambiguity.

## Flattened grid input

All grid interpolators expose:

```python
interp = Interpolator.init_from_flatten_array(flat_points, flat_values)
# or, if coordinates and values are packed into one 2D array:
interp = Interpolator.init_from_flatten_array(flat_array, n_dim=4)
```

where `flat_points` has shape `(n_points, n_dim)` with rows as grid points and
columns as coordinates. The rows may be in arbitrary order; the helper reconstructs
the rectilinear axes and dense values, and rejects incomplete grids.

For flattened query points, simply pass a `(n_points, n_dim)` array to `interp(...)`.

## Float32 notes

`NumbaRegularGridInterpolatorFloat32` stores axes/values and computes in float32.
In the realistic benchmark and paired-median measurements:

- speedup vs float64 is modest and workload-dependent (often ~1.05–1.10x on batch cases, no stable gain on single-point queries; some 5D measurements are slower)
- memory footprint is halved (e.g. 200 MB -> 100 MB for 4D scalar, 2 GB -> 1 GB for 10-observable 4D)
- on O(1) analytic fields, max absolute difference vs float64 is ~1e-6; for large-magnitude values the absolute error scales with float32 relative precision
- construction from float64 values incurs a one-time conversion cost

Use float32 only when the memory saving matters and the precision trade-off is acceptable, ideally with data stored in float32 from the start.

