# Realistic Stellar-Grid Interpolation Benchmark

## 结论速览

按单核查询耗时，`berliner_nearest` 赢 3 个 case；`berliner_linear_numba_f32` 赢 1 个 case。其中 `berliner_nearest` 是最近邻基线；若只看连续插值方案，`berliner_linear_numba_f32` 赢 3 个 case；`berliner_linear_numba` 赢 1 个 case。

按 4D 解析函数精度，RMS 误差最小的是 `berliner_pchip`（RMS=4.422e-02）。

float32 相对 float64 的查询加速：4D scalar single 1.730x；4D scalar batch 1.076x；4D vector10 batch 1.067x；5D scalar batch 0.803x。

说明：构建时间包含把 float64 输入转换为 float32 的成本；真实流程中若直接加载 float32 网格，这部分成本会小很多。

Thread settings used for this run:

- `OMP_NUM_THREADS=1`
- `OPENBLAS_NUM_THREADS=1`
- `MKL_NUM_THREADS=1`
- `NUMEXPR_NUM_THREADS=1`
- `VECLIB_MAXIMUM_THREADS=1`
- `BLIS_NUM_THREADS=1`

## 方案说明

- `scipy_rgi_linear`: SciPy native physical-axis linear interpolator (reference)
- `berliner_linear_numba`: Berliner native-axis multilinear kernel, Numba JIT (float64)
- `berliner_linear_numba_f32`: Berliner native-axis multilinear kernel, Numba JIT (float32 storage/compute)
- `berliner_linear_rectified`: Berliner native queries mapped to fractional index space, then map_coordinates(order=1)
- `berliner_nearest`: Berliner nearest-neighbour grid interpolator
- `berliner_pchip`: Berliner tensor-product PCHIP via local 4-point stencil
- `berliner_cubic_hermite`: Berliner local C1 cubic Hermite (central-difference slopes)
- `berliner_cubic_spline`: Berliner prefiltered cubic B-spline on rectified index space
- `berliner_akima`: Berliner tensor-product Akima via local 6-point stencil

## Workload 与耗时

- `mist_nonrot_4d_scalar`: Current local nonrot shape: mass x feh x afe x EEP = 171 x 17 x 5 x 1721. Value tensor size: 200,117,880 bytes (0.19 GiB).
- `mist_nonrot_4d_vector10`: 10-observable batch case (e.g. 10 magnitudes) on the native nonrot grid. Value tensor size: 2,001,178,800 bytes (1.86 GiB).
- `mist_rotlike_5d_scalar`: Rotation currently has one published local knot; this benchmark uses two knots to keep the 5D path honest. Value tensor size: 400,235,760 bytes (0.37 GiB).

说明：查询时间已排除首次调用的 Numba JIT 编译/warm-up；每次计时前会先 warm-up。

**查询时间（ms）**

| scheme | 4D scalar single | 4D scalar batch | 4D vector10 batch | 5D scalar batch |
| --- | ---: | ---: | ---: | ---: |
| `scipy_rgi_linear` | 0.139 | 4.586 | 2.644 | 2.137 |
| `berliner_linear_numba` | 0.010 | 2.853 | 0.918 | 1.728 |
| `berliner_linear_numba_f32` | **0.006** | 2.651 | 0.860 | 2.150 |
| `berliner_linear_rectified` | 0.124 | 3.852 | 4.374 | 1.824 |
| `berliner_nearest` | 0.008 | **1.565** | **0.400** | **1.136** |
| `berliner_pchip` | 0.010 | 67.472 | 88.979 | 62.519 |
| `berliner_cubic_hermite` | 0.008 | 50.702 | 35.857 | 43.754 |
| `berliner_cubic_spline` | 0.119 | 27.477 | 96.988 | 26.020 |
| `berliner_akima` | 0.053 | 401.798 | 489.694 | 523.124 |

**构建时间（ms，包含 spline 预处理；不含 Numba JIT 编译）**

| scheme | 4D scalar | 4D vector10 | 5D scalar |
| --- | ---: | ---: | ---: |
| `scipy_rgi_linear` | 0.870 | 0.147 | 0.110 |
| `berliner_linear_numba` | 0.369 | 0.109 | 0.086 |
| `berliner_linear_numba_f32` | 47.406 | 462.100 | 93.719 |
| `berliner_linear_rectified` | 0.123 | 0.087 | 0.100 |
| `berliner_nearest` | 0.064 | 0.047 | 0.041 |
| `berliner_pchip` | 0.096 | 0.044 | 0.040 |
| `berliner_cubic_hermite` | 0.063 | 0.042 | 0.045 |
| `berliner_cubic_spline` | 1213.751 | 16439.890 | 3641.055 |
| `berliner_akima` | 0.155 | 0.193 | 0.142 |

**Case 定义**

- `4D scalar single`: grid=`171x17x5x1721`, value_dim=`1`, n_query=`1`, winner=`berliner_linear_numba_f32`
- `4D scalar batch`: grid=`171x17x5x1721`, value_dim=`1`, n_query=`8192`, winner=`berliner_nearest`
- `4D vector10 batch`: grid=`171x17x5x1721`, value_dim=`10`, n_query=`2048`, winner=`berliner_nearest`
- `5D scalar batch`: grid=`171x17x5x2x1721`, value_dim=`1`, n_query=`2048`, winner=`berliner_nearest`

## 精度：4D 解析函数

Workload: grid=`171x17x5x1721`, n_query=`4096`。解析函数为各轴独立的平滑 sin/cos 组合。

| scheme | RMS error | max abs error | relative RMS |
| --- | ---: | ---: | ---: |
| `scipy_rgi_linear` | 1.695e-01 | 3.222e-01 | 1.004e-01 |
| `berliner_linear_numba` | 1.695e-01 | 3.222e-01 | 1.004e-01 |
| `berliner_linear_numba_f32` | 1.695e-01 | 3.222e-01 | 1.004e-01 |
| `berliner_linear_rectified` | 1.695e-01 | 3.222e-01 | 1.004e-01 |
| `berliner_nearest` | 3.922e-01 | 1.240e+00 | 2.325e-01 |
| `berliner_pchip` | **4.422e-02** | 1.279e-01 | 2.621e-02 |
| `berliner_cubic_hermite` | 6.975e-02 | 1.213e-01 | 4.135e-02 |
| `berliner_cubic_spline` | 1.455e-01 | 4.256e-01 | 8.626e-02 |
| `berliner_akima` | 1.368e-01 | 2.404e-01 | 8.107e-02 |

## 缺失值策略压力测试

4D scalar grid `171x17x5x1721`，随机注入 `0.10%` NaN（25146 个格点），查询 `2048` 个点。

| scheme | propagate (ms) | propagate NaN 输出比例 | ignore (ms) | ignore NaN 输出比例 |
| --- | ---: | ---: | ---: | ---: |
| `berliner_linear_numba` | 1.213 | 0.013 | 1.076 | 0.000 |
| `berliner_linear_numba_f32` | 0.779 | 0.013 | 2.567 | 0.000 |
| `berliner_nearest` | 1.407 | 0.002 | 0.664 | 0.000 |
| `berliner_pchip` | 21.735 | 0.013 | 14.704 | 0.000 |
| `berliner_cubic_hermite` | 10.276 | 0.187 | 10.844 | 0.000 |
| `berliner_akima` | 97.213 | 0.585 | 91.990 | 0.000 |

## 缺失值策略

| scheme | 支持的 `nan_policy` |
| --- | --- |
| `scipy_rgi_linear` | SciPy NaN semantics (propagate) |
| `berliner_linear_numba` | propagate / ignore / raise |
| `berliner_linear_numba_f32` | propagate / ignore / raise |
| `berliner_linear_rectified` | propagate |
| `berliner_nearest` | propagate / ignore / raise |
| `berliner_pchip` | propagate / ignore / raise |
| `berliner_cubic_hermite` | propagate / ignore / raise |
| `berliner_cubic_spline` | propagate / raise (global spline cannot locally ignore NaNs) |
| `berliner_akima` | propagate / ignore / raise |

- `propagate`: 缺失值参与插值，结果按 IEEE NaN 传播。
- `ignore`: 线性类方案跳过缺失角点并重新归一化权重；局部非线性方案在 stencil 含 NaN 时退化为有限角点上的线性插值。
- `raise`: 构造阶段发现 NaN 即报错，避免 silent corruption。
- 全局 cubic B-spline 的系数会受 NaN 全局影响，因此不支持局部 ignore。
