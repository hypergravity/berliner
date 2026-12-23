from __future__ import annotations

import argparse
import json
import os
import re
import tarfile
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

# Pin common threaded numerical runtimes to 1 core for fair comparisons.
for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_key, "1")

import numpy as np
from scipy.interpolate import RegularGridInterpolator as SciPyRegularGridInterpolator

from berliner.interpolation import (
    AkimaGridInterpolator,
    CubicHermiteGridInterpolator,
    CubicSplineGridInterpolator,
    NearestGridInterpolator,
    NumbaRegularGridInterpolator,
    NumbaRegularGridInterpolatorFloat32,
    PchipGridInterpolator,
    RectifiedGridInterpolator,
)


@dataclass(frozen=True)
class QueryCase:
    name: str
    n_query: int
    repeat: int


@dataclass(frozen=True)
class Workload:
    name: str
    axes: tuple[np.ndarray, ...]
    value_dim: int
    cases: tuple[QueryCase, ...]
    note: str
    axis_labels: tuple[str, ...]


@dataclass(frozen=True)
class SchemeSpec:
    name: str
    builder: Callable[[tuple[np.ndarray, ...], np.ndarray], object]
    description: str
    nan_policy_support: str


MIST_ARCHIVE = Path(
    "/nfsdata/users/cham/trae/MIST/eep_age_jacobian/"
    "MIST_v2.5_feh_p000_afe_p0_vvcrit0.0_EEPS.txz"
)

ANALYTIC_FREQS = (1.5, 2.0, 1.0, 2.5, 1.0)

SCHEMES: tuple[SchemeSpec, ...] = (
    SchemeSpec(
        "scipy_rgi_linear",
        lambda axes, values: SciPyRegularGridInterpolator(
            axes, values, method="linear", bounds_error=False, fill_value=np.nan
        ),
        "SciPy native physical-axis linear interpolator (reference)",
        "SciPy NaN semantics (propagate)",
    ),
    SchemeSpec(
        "berliner_linear_numba",
        lambda axes, values: NumbaRegularGridInterpolator(axes, values),
        "Berliner native-axis multilinear kernel, Numba JIT (float64)",
        "propagate / ignore / raise",
    ),
    SchemeSpec(
        "berliner_linear_numba_f32",
        lambda axes, values: NumbaRegularGridInterpolatorFloat32(axes, values),
        "Berliner native-axis multilinear kernel, Numba JIT (float32 storage/compute)",
        "propagate / ignore / raise",
    ),
    SchemeSpec(
        "berliner_linear_rectified",
        lambda axes, values: RectifiedGridInterpolator(axes, values),
        "Berliner native queries mapped to fractional index space, then map_coordinates(order=1)",
        "propagate",
    ),
    SchemeSpec(
        "berliner_nearest",
        lambda axes, values: NearestGridInterpolator(axes, values),
        "Berliner nearest-neighbour grid interpolator",
        "propagate / ignore / raise",
    ),
    SchemeSpec(
        "berliner_pchip",
        lambda axes, values: PchipGridInterpolator(axes, values),
        "Berliner tensor-product PCHIP via local 4-point stencil",
        "propagate / ignore / raise",
    ),
    SchemeSpec(
        "berliner_cubic_hermite",
        lambda axes, values: CubicHermiteGridInterpolator(axes, values),
        "Berliner local C1 cubic Hermite (central-difference slopes)",
        "propagate / ignore / raise",
    ),
    SchemeSpec(
        "berliner_cubic_spline",
        lambda axes, values: CubicSplineGridInterpolator(axes, values),
        "Berliner prefiltered cubic B-spline on rectified index space",
        "propagate / raise (global spline cannot locally ignore NaNs)",
    ),
    SchemeSpec(
        "berliner_akima",
        lambda axes, values: AkimaGridInterpolator(axes, values),
        "Berliner tensor-product Akima via local 6-point stencil",
        "propagate / ignore / raise",
    ),
)

SCHEME_BY_NAME = {spec.name: spec for spec in SCHEMES}


def fallback_mass_axis() -> np.ndarray:
    low = np.arange(10, 300, 5, dtype=float)
    mid = np.arange(300, 800, 10, dtype=float)
    upper_ms = np.arange(800, 2000, 25, dtype=float)
    high = np.arange(2000, 30001, 1000, dtype=float)
    codes = np.unique(np.concatenate((low, mid, upper_ms, high)))
    if codes.size >= 171:
        codes = codes[:171]
    else:
        extra = np.linspace(codes[-1] + 250.0, 30000.0, 171 - codes.size)
        codes = np.concatenate((codes, extra))
    return codes / 100.0


@lru_cache(maxsize=1)
def load_mass_axis() -> np.ndarray:
    if not MIST_ARCHIVE.exists():
        return fallback_mass_axis()

    pat = re.compile(r"/eeps/(\d+)M\.track\.eep$")
    masses: list[float] = []
    with tarfile.open(MIST_ARCHIVE, "r:*") as tf:
        for member in tf.getmembers():
            match = pat.search(member.name)
            if match:
                masses.append(int(match.group(1)) / 100.0)
    masses = sorted(set(masses))
    if len(masses) < 2:
        return fallback_mass_axis()
    return np.asarray(masses, dtype=float)


def make_nonrot_axes() -> tuple[np.ndarray, ...]:
    mass = load_mass_axis()
    feh = np.linspace(-4.0, 0.5, 17)
    afe = np.linspace(-0.2, 0.8, 5)
    eep = np.arange(1.0, 1722.0)
    return mass, feh, afe, eep


def make_rotlike_axes() -> tuple[np.ndarray, ...]:
    mass, feh, afe, eep = make_nonrot_axes()
    rotation = np.array([0.0, 0.4], dtype=float)
    return mass, feh, afe, rotation, eep


def make_values(axes: tuple[np.ndarray, ...], value_dim: int) -> np.ndarray:
    grid_shape = tuple(axis.size for axis in axes)
    base = np.zeros(grid_shape, dtype=float)
    ndim = len(axes)
    for i, axis in enumerate(axes):
        reshape = (1,) * i + (axis.size,) + (1,) * (ndim - i - 1)
        term = axis.reshape(reshape)
        # Keep the synthetic field mildly nonlinear without materializing meshgrids.
        np.add(base, 0.05 * (i + 1) * term, out=base)
        np.add(base, 0.0025 * (i + 1) * term * term, out=base)
    if value_dim == 1:
        return base
    stacked = [base * (1.0 + 0.015 * j) + 0.03 * j for j in range(value_dim)]
    return np.stack(stacked, axis=-1)


def make_analytic_values(axes: tuple[np.ndarray, ...]) -> np.ndarray:
    grid_shape = tuple(axis.size for axis in axes)
    base = np.zeros(grid_shape, dtype=float)
    ndim = len(axes)
    for i, axis in enumerate(axes):
        u = (axis - axis[0]) / (axis[-1] - axis[0])
        freq = ANALYTIC_FREQS[i % len(ANALYTIC_FREQS)]
        term = np.sin(2.0 * np.pi * freq * u) + 0.4 * np.cos(
            np.pi * freq * u + 0.2 * i
        )
        reshape = (1,) * i + (axis.size,) + (1,) * (ndim - i - 1)
        base += term.reshape(reshape)
    return base


def evaluate_analytic(points: np.ndarray, axes: tuple[np.ndarray, ...]) -> np.ndarray:
    values = np.zeros(points.shape[0], dtype=float)
    for i, axis in enumerate(axes):
        u = (points[:, i] - axis[0]) / (axis[-1] - axis[0])
        freq = ANALYTIC_FREQS[i % len(ANALYTIC_FREQS)]
        values += np.sin(2.0 * np.pi * freq * u) + 0.4 * np.cos(
            np.pi * freq * u + 0.2 * i
        )
    return values


def make_queries(axes: tuple[np.ndarray, ...], n_query: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo = np.array([axis[0] for axis in axes], dtype=float)
    hi = np.array([axis[-1] for axis in axes], dtype=float)
    return rng.uniform(lo, hi, size=(n_query, len(axes)))


def benchmark_call(fn, query: np.ndarray, repeat: int) -> float:
    for _ in range(2):
        fn(query)
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn(query)
    return (time.perf_counter() - t0) / repeat


def format_ms(seconds: float) -> str:
    return f"{seconds * 1.0e3:.3f}"


def instantiate_backends(
    axes: tuple[np.ndarray, ...], values: np.ndarray
) -> tuple[dict[str, object], dict[str, float]]:
    backends: dict[str, object] = {}
    build_seconds: dict[str, float] = {}
    for spec in SCHEMES:
        t0 = time.perf_counter()
        backends[spec.name] = spec.builder(axes, values)
        build_seconds[spec.name] = time.perf_counter() - t0
    return backends, build_seconds


def run_case(
    workload: Workload,
    case: QueryCase,
    backends: dict[str, object],
    seed: int,
) -> dict[str, object]:
    query = make_queries(workload.axes, case.n_query, seed=seed)
    seconds = {}
    for spec in SCHEMES:
        seconds[spec.name] = benchmark_call(backends[spec.name], query, repeat=case.repeat)

    winner = min(seconds, key=seconds.get)
    return {
        "workload": workload.name,
        "case": case.name,
        "axis_labels": list(workload.axis_labels),
        "axis_sizes": [axis.size for axis in workload.axes],
        "value_dim": workload.value_dim,
        "n_query": case.n_query,
        "repeat": case.repeat,
        "seconds": seconds,
        "winner": winner,
        "grid_points": int(np.prod([axis.size for axis in workload.axes], dtype=np.int64)),
        "value_bytes": 0,
        "note": workload.note,
    }


def run_accuracy() -> dict[str, object]:
    axes = make_nonrot_axes()
    values = make_analytic_values(axes)
    backends, _ = instantiate_backends(axes, values)
    query = make_queries(axes, 4096, seed=20261223)
    truth = evaluate_analytic(query, axes)

    metrics: dict[str, dict[str, float]] = {}
    for spec in SCHEMES:
        got = np.asarray(backends[spec.name](query), dtype=float)
        err = got - truth
        rms = float(np.sqrt(np.mean(err**2)))
        max_abs = float(np.max(np.abs(err)))
        rel_rms = float(rms / np.sqrt(np.mean(truth**2)))
        metrics[spec.name] = {
            "rms": rms,
            "max_abs": max_abs,
            "relative_rms": rel_rms,
        }
    return {
        "workload": "mist_nonrot_4d_analytic",
        "axis_sizes": [axis.size for axis in axes],
        "n_query": int(query.shape[0]),
        "metrics": metrics,
    }


def run_missing_values() -> dict[str, object]:
    axes = make_nonrot_axes()
    values = make_values(axes, value_dim=1)
    rng = np.random.default_rng(20261224)
    mask = rng.random(values.shape) < 0.001
    values[mask] = np.nan
    query = make_queries(axes, 2048, seed=20261224)

    local_schemes = (
        ("berliner_linear_numba", NumbaRegularGridInterpolator),
        ("berliner_linear_numba_f32", NumbaRegularGridInterpolatorFloat32),
        ("berliner_nearest", NearestGridInterpolator),
        ("berliner_pchip", PchipGridInterpolator),
        ("berliner_cubic_hermite", CubicHermiteGridInterpolator),
        ("berliner_akima", AkimaGridInterpolator),
    )
    metrics: dict[str, dict[str, dict[str, float]]] = {}
    for name, cls in local_schemes:
        row: dict[str, dict[str, float]] = {}
        for policy in ("propagate", "ignore"):
            obj = cls(axes, values, nan_policy=policy)
            obj(query[:1])  # warm-up
            repeat = 2
            t0 = time.perf_counter()
            out = obj(query)
            for _ in range(repeat - 1):
                out = obj(query)
            seconds = (time.perf_counter() - t0) / repeat
            row[policy] = {
                "seconds": seconds,
                "nan_fraction": float(np.isnan(out).mean()),
            }
        metrics[name] = row
    return {
        "grid_shape": [axis.size for axis in axes],
        "nan_fraction_grid": float(mask.mean()),
        "n_nan_grid": int(mask.sum()),
        "n_query": int(query.shape[0]),
        "metrics": metrics,
    }


def render_markdown(
    results: list[dict[str, object]],
    build_results: dict[str, dict[str, float]],
    accuracy_results: dict[str, object],
    missing_results: dict[str, object],
    workloads: list[Workload],
) -> str:
    case_labels = {
        "mist_nonrot_4d_scalar:single": "4D scalar single",
        "mist_nonrot_4d_scalar:batch": "4D scalar batch",
        "mist_nonrot_4d_vector10:batch": "4D vector10 batch",
        "mist_rotlike_5d_scalar:batch": "5D scalar batch",
    }
    workload_labels = {
        "mist_nonrot_4d_scalar": "4D scalar",
        "mist_nonrot_4d_vector10": "4D vector10",
        "mist_rotlike_5d_scalar": "5D scalar",
    }
    case_order = [row["workload"] + ":" + row["case"] for row in results]
    row_by_case = {
        row["workload"] + ":" + row["case"]: row for row in results
    }

    timing_winners = [row["winner"] for row in results]
    winner_counts = {
        name: timing_winners.count(name) for name in sorted(set(timing_winners))
    }
    continuous_names = [spec.name for spec in SCHEMES if spec.name != "berliner_nearest"]
    continuous_winners = [
        min(continuous_names, key=lambda name: row["seconds"][name]) for row in results
    ]
    continuous_counts = {
        name: continuous_winners.count(name) for name in sorted(set(continuous_winners))
    }
    accuracy_metrics = accuracy_results["metrics"]
    best_accuracy = min(accuracy_metrics, key=lambda name: accuracy_metrics[name]["rms"])

    lines = [
        "# Realistic Stellar-Grid Interpolation Benchmark",
        "",
        "## 结论速览",
        "",
        "按单核查询耗时，"
        + "；".join(
            f"`{name}` 赢 {count} 个 case"
            for name, count in sorted(
                winner_counts.items(), key=lambda item: (-item[1], item[0])
            )
        )
        + "。其中 `berliner_nearest` 是最近邻基线；若只看连续插值方案，"
        + "；".join(
            f"`{name}` 赢 {count} 个 case"
            for name, count in sorted(
                continuous_counts.items(), key=lambda item: (-item[1], item[0])
            )
        )
        + "。",
        "",
        f"按 4D 解析函数精度，RMS 误差最小的是 `{best_accuracy}`"
        f"（RMS={accuracy_metrics[best_accuracy]['rms']:.3e}）。",
        "",
        "float32 相对 float64 的查询加速："
        + "；".join(
            f"{case_labels[key]} {row_by_case[key]['seconds']['berliner_linear_numba'] / row_by_case[key]['seconds']['berliner_linear_numba_f32']:.3f}x"
            for key in case_order
        )
        + "。",
        "",
        "说明：构建时间包含把 float64 输入转换为 float32 的成本；真实流程中若"
        "直接加载 float32 网格，这部分成本会小很多。",
        "",
        "Thread settings used for this run:",
        "",
        "- `OMP_NUM_THREADS=1`",
        "- `OPENBLAS_NUM_THREADS=1`",
        "- `MKL_NUM_THREADS=1`",
        "- `NUMEXPR_NUM_THREADS=1`",
        "- `VECLIB_MAXIMUM_THREADS=1`",
        "- `BLIS_NUM_THREADS=1`",
        "",
        "## 方案说明",
        "",
    ]
    for spec in SCHEMES:
        lines.append(f"- `{spec.name}`: {spec.description}")
    lines.append("")
    lines.append("## Workload 与耗时")
    lines.append("")
    seen_workloads: set[str] = set()
    for row in results:
        if row["workload"] not in seen_workloads:
            seen_workloads.add(row["workload"])
            gib = row["value_bytes"] / (1024 ** 3)
            lines.append(
                "- `{workload}`: {note} Value tensor size: {value_bytes:,} bytes ({gib:.2f} GiB).".format(
                    gib=gib, **row
                )
            )
    lines.append("")
    lines.append("说明：查询时间已排除首次调用的 Numba JIT 编译/warm-up；每次计时前会先 warm-up。")
    lines.append("")
    lines.append("**查询时间（ms）**")
    lines.append("")
    lines.append("| scheme | " + " | ".join(case_labels[key] for key in case_order) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in case_order) + " |")
    for spec in SCHEMES:
        values = []
        for key in case_order:
            column = {
                s.name: row_by_case[key]["seconds"][s.name] for s in SCHEMES
            }
            cell = format_ms(row_by_case[key]["seconds"][spec.name])
            if row_by_case[key]["seconds"][spec.name] == min(column.values()):
                cell = f"**{cell}**"
            values.append(cell)
        lines.append(f"| `{spec.name}` | " + " | ".join(values) + " |")
    lines.append("")
    lines.append("**构建时间（ms，包含 spline 预处理；不含 Numba JIT 编译）**")
    lines.append("")
    workload_name_order = [w.name for w in workloads]
    lines.append(
        "| scheme | "
        + " | ".join(workload_labels[name] for name in workload_name_order)
        + " |"
    )
    lines.append("| --- | " + " | ".join("---:" for _ in workload_name_order) + " |")
    for spec in SCHEMES:
        values = [format_ms(build_results[name][spec.name]) for name in workload_name_order]
        lines.append(f"| `{spec.name}` | " + " | ".join(values) + " |")
    lines.append("")
    lines.append("**Case 定义**")
    lines.append("")
    for key in case_order:
        row = row_by_case[key]
        grid = "x".join(str(v) for v in row["axis_sizes"])
        lines.append(
            f"- `{case_labels[key]}`: grid=`{grid}`, value_dim=`{row['value_dim']}`, "
            f"n_query=`{row['n_query']}`, winner=`{row['winner']}`"
        )
    lines.append("")
    lines.append("## 精度：4D 解析函数")
    lines.append("")
    lines.append(
        f"Workload: grid=`{'x'.join(str(v) for v in accuracy_results['axis_sizes'])}`, "
        f"n_query=`{accuracy_results['n_query']}`。"
        "解析函数为各轴独立的平滑 sin/cos 组合。"
    )
    lines.append("")
    lines.append("| scheme | RMS error | max abs error | relative RMS |")
    lines.append("| --- | ---: | ---: | ---: |")
    best_rms = accuracy_metrics[best_accuracy]["rms"]
    for spec in SCHEMES:
        m = accuracy_metrics[spec.name]
        rms_cell = f"{m['rms']:.3e}"
        if m["rms"] == best_rms:
            rms_cell = f"**{rms_cell}**"
        lines.append(
            f"| `{spec.name}` | {rms_cell} | {m['max_abs']:.3e} | {m['relative_rms']:.3e} |"
        )
    lines.append("")
    lines.append("## 缺失值策略压力测试")
    lines.append("")
    lines.append(
        f"4D scalar grid `{'x'.join(str(v) for v in missing_results['grid_shape'])}`，"
        f"随机注入 `{missing_results['nan_fraction_grid'] * 100:.2f}%` NaN"
        f"（{missing_results['n_nan_grid']} 个格点），查询 `{missing_results['n_query']}` 个点。"
    )
    lines.append("")
    lines.append("| scheme | propagate (ms) | propagate NaN 输出比例 | ignore (ms) | ignore NaN 输出比例 |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for name, row in missing_results["metrics"].items():
        prop = row["propagate"]
        ign = row["ignore"]
        lines.append(
            f"| `{name}` | {format_ms(prop['seconds'])} | {prop['nan_fraction']:.3f} | "
            f"{format_ms(ign['seconds'])} | {ign['nan_fraction']:.3f} |"
        )
    lines.append("")
    lines.append("## 缺失值策略")
    lines.append("")
    lines.append("| scheme | 支持的 `nan_policy` |")
    lines.append("| --- | --- |")
    for spec in SCHEMES:
        lines.append(f"| `{spec.name}` | {spec.nan_policy_support} |")
    lines.append("")
    lines.append(
        "- `propagate`: 缺失值参与插值，结果按 IEEE NaN 传播。"
    )
    lines.append(
        "- `ignore`: 线性类方案跳过缺失角点并重新归一化权重；局部非线性方案在 "
        "stencil 含 NaN 时退化为有限角点上的线性插值。"
    )
    lines.append(
        "- `raise`: 构造阶段发现 NaN 即报错，避免 silent corruption。"
    )
    lines.append(
        "- 全局 cubic B-spline 的系数会受 NaN 全局影响，因此不支持局部 ignore。"
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    workloads = [
        Workload(
            name="mist_nonrot_4d_scalar",
            axes=make_nonrot_axes(),
            value_dim=1,
            cases=(
                QueryCase(name="single", n_query=1, repeat=250),
                QueryCase(name="batch", n_query=8192, repeat=8),
            ),
            note="Current local nonrot shape: mass x feh x afe x EEP = 171 x 17 x 5 x 1721.",
            axis_labels=("mass", "feh", "afe", "eep"),
        ),
        Workload(
            name="mist_nonrot_4d_vector10",
            axes=make_nonrot_axes(),
            value_dim=10,
            cases=(QueryCase(name="batch", n_query=2048, repeat=3),),
            note="10-observable batch case (e.g. 10 magnitudes) on the native nonrot grid.",
            axis_labels=("mass", "feh", "afe", "eep"),
        ),
        Workload(
            name="mist_rotlike_5d_scalar",
            axes=make_rotlike_axes(),
            value_dim=1,
            cases=(QueryCase(name="batch", n_query=2048, repeat=4),),
            note="Rotation currently has one published local knot; this benchmark uses two knots to keep the 5D path honest.",
            axis_labels=("mass", "feh", "afe", "rotation", "eep"),
        ),
    ]

    results: list[dict[str, object]] = []
    build_results: dict[str, dict[str, float]] = {}
    seed = args.seed
    for workload in workloads:
        values = make_values(workload.axes, value_dim=workload.value_dim)
        backends, build_seconds = instantiate_backends(workload.axes, values)
        build_results[workload.name] = build_seconds
        value_bytes = int(values.nbytes)
        for case in workload.cases:
            row = run_case(workload, case, backends, seed=seed)
            row["value_bytes"] = value_bytes
            results.append(row)
            seed += 1

    accuracy_results = run_accuracy()
    missing_results = run_missing_values()
    md = render_markdown(
        results, build_results, accuracy_results, missing_results, workloads
    )
    print(md)

    payload = {
        "results": results,
        "build_results": build_results,
        "accuracy": accuracy_results,
        "missing_values": missing_results,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
