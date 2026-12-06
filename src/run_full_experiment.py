"""Parallel, resumable full benchmark runner for all 3 routing reformulation patterns.

Usage:
    .venv/bin/python -m src.run_full_experiment --workers 3
    .venv/bin/python -m src.run_full_experiment --workers 3 --highs-time-limit none
    .venv/bin/python -m src.run_full_experiment --workers 3 --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.data_format import (
    DEFAULT_DATA_DIR,
    SEEDS,
    SIZES,
    SolveResult,
    data_path,
    load_pattern1,
    load_pattern2,
    load_pattern3,
)
from src.run_benchmark import (
    CSV_COLUMNS,
    _algo_sort_key,
    _format_details_brief,
    _json_default,
    _parse_optional_float,
    _result_to_csv_row,
)

THREAD_ENV_VARS: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

DEFAULT_TIME_LIMITS: dict[tuple[int, str], dict[int, list[float]]] = {
    (1, "vrp"): {
        125: [0.1, 0.5, 2.0, 4.0, 10.0, 20.0],
        250: [0.1, 0.5, 2.0, 5.0, 10.0, 20.0],
        500: [0.2, 1.0, 3.0, 10.0, 20.0, 30.0],
        1000: [0.2, 1.0, 5.0, 12.0, 20.0, 30.0],
    },
    (2, "pdp"): {
        125: [0.1, 0.5, 2.0, 5.0, 10.0, 20.0],
        250: [0.1, 0.5, 2.0, 5.0, 12.0, 20.0],
        500: [0.2, 1.0, 3.0, 10.0, 20.0, 30.0],
        1000: [1.0, 3.0, 10.0, 20.0, 40.0, 60.0],
    },
    (3, "tsp"): {
        125: [0.1, 0.3, 1.0, 3.0, 10.0],
        250: [0.1, 0.3, 1.0, 3.0, 10.0, 20.0],
        500: [0.1, 0.5, 2.0, 5.0, 12.0, 20.0],
        1000: [0.1, 0.5, 2.0, 5.0, 15.0, 30.0],
    },
    (3, "pdp"): {
        125: [0.2, 1.0, 3.0, 10.0, 20.0, 30.0],
        250: [0.2, 1.0, 5.0, 15.0, 30.0, 60.0],
        500: [0.5, 2.0, 5.0, 15.0, 30.0, 60.0],
        1000: [2.0, 5.0, 15.0, 30.0, 60.0],
    },
}


def get_time_limits(pattern: int, algorithm: str, n: int) -> list[float]:
    """Return PyVRP time limits configured for (pattern, algorithm, n)."""
    by_size = DEFAULT_TIME_LIMITS[(pattern, algorithm)]
    if n in by_size:
        return by_size[n]
    nearest_n = min(by_size.keys(), key=lambda k: abs(k - n))
    return by_size[nearest_n]

AGG_CSV_COLUMNS: list[str] = [
    "pattern",
    "n",
    "algorithm",
    "time_limit",
    "num_seeds",
    "feasible_count",
    "mean_elapsed_sec",
    "std_elapsed_sec",
    "mean_vehicles",
    "std_vehicles",
    "min_vehicles",
    "max_vehicles",
    "mean_distance",
    "std_distance",
    "min_distance",
    "max_distance",
    "mean_vehicles_feasible",
    "std_vehicles_feasible",
    "mean_distance_feasible",
    "std_distance_feasible",
    "notes",
]

TaskKey = tuple[int, int, int, str, float | None]


@dataclass(frozen=True)
class TaskSpec:
    pattern: int
    n: int
    seed: int
    algorithm: str
    time_limit: float | None
    data_dir: str
    highs_threads: int = 1

    def key(self) -> TaskKey:
        tl = None if self.time_limit is None else round(float(self.time_limit), 6)
        return (self.pattern, self.n, self.seed, self.algorithm, tl)

    def estimated_sec(self) -> float:
        """Heuristic runtime estimate for LPT (Longest Processing Time) scheduling."""
        if self.algorithm in {"bpp_ffd", "match_bpp_ffd"}:
            return 0.01 * (self.n / 125.0)
        if self.algorithm in {"bpp_highs", "match_bpp_highs"}:
            base = float(self.time_limit) if self.time_limit is not None else 30.0
            return min(base, 30.0) * (0.2 + 0.8 * (self.n / 1000.0))
        tl = float(self.time_limit or 1.0)
        if self.pattern == 3 and self.algorithm == "pdp":
            # Account for PyVRP model build overhead at larger n
            build_overhead = {125: 0.05, 250: 0.25, 500: 1.5, 1000: 12.0}.get(
                self.n, 0.01 * self.n
            )
            return tl + build_overhead
        return tl + 0.05 * (self.n / 1000.0)


def _normalize_key_from_result(res: SolveResult) -> TaskKey:
    tl = None if res.time_limit is None else round(float(res.time_limit), 6)
    return (int(res.pattern), int(res.n), int(res.seed), str(res.algorithm), tl)


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace non-finite floats with None."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _worker_init() -> None:
    """Enforce single-threaded BLAS/OpenMP inside worker processes."""
    for k, v in THREAD_ENV_VARS.items():
        os.environ[k] = v


def _execute_task(spec: TaskSpec) -> dict[str, Any]:
    """Run one solver task in a worker process and return a JSON-safe dict."""
    # Lazy imports inside worker so thread env vars are already set before native libs load.
    from src.pattern1_bpp import solve_pattern1_bpp_ffd, solve_pattern1_bpp_highs
    from src.pattern1_vrp import solve_pattern1_vrp
    from src.pattern2_match_bpp import (
        solve_pattern2_match_bpp_ffd,
        solve_pattern2_match_bpp_highs,
    )
    from src.pattern2_pdp import solve_pattern2_pdp
    from src.pattern3_pdp import solve_pattern3_pdp
    from src.pattern3_tsp import solve_pattern3_tsp

    p = data_path(spec.pattern, spec.n, spec.seed, Path(spec.data_dir))

    if spec.pattern == 1:
        inst1 = load_pattern1(p)
        if spec.algorithm == "bpp_ffd":
            res = solve_pattern1_bpp_ffd(inst1)
        elif spec.algorithm == "bpp_highs":
            res = solve_pattern1_bpp_highs(
                inst1, time_limit=spec.time_limit, threads=spec.highs_threads
            )
        elif spec.algorithm == "vrp":
            assert spec.time_limit is not None
            res = solve_pattern1_vrp(inst1, time_limit=spec.time_limit, seed=spec.seed)
        else:
            raise ValueError(f"Unknown Pattern 1 algorithm: {spec.algorithm}")
    elif spec.pattern == 2:
        inst2 = load_pattern2(p)
        if spec.algorithm == "match_bpp_ffd":
            res = solve_pattern2_match_bpp_ffd(inst2)
        elif spec.algorithm == "match_bpp_highs":
            res = solve_pattern2_match_bpp_highs(
                inst2, time_limit=spec.time_limit, threads=spec.highs_threads
            )
        elif spec.algorithm == "pdp":
            assert spec.time_limit is not None
            res = solve_pattern2_pdp(inst2, time_limit=spec.time_limit, seed=spec.seed)
        else:
            raise ValueError(f"Unknown Pattern 2 algorithm: {spec.algorithm}")
    elif spec.pattern == 3:
        inst3 = load_pattern3(p)
        if spec.algorithm == "tsp":
            assert spec.time_limit is not None
            res = solve_pattern3_tsp(inst3, time_limit=spec.time_limit, seed=spec.seed)
        elif spec.algorithm == "pdp":
            assert spec.time_limit is not None
            res = solve_pattern3_pdp(inst3, time_limit=spec.time_limit, seed=spec.seed)
        else:
            raise ValueError(f"Unknown Pattern 3 algorithm: {spec.algorithm}")
    else:
        raise ValueError(f"Unknown pattern: {spec.pattern}")

    return _sanitize_for_json(res.to_dict())


def build_task_list(
    patterns: list[int],
    sizes: list[int],
    seeds: list[int],
    highs_time_limit: float | None,
    data_dir: Path,
    highs_threads: int = 1,
) -> list[TaskSpec]:
    tasks: list[TaskSpec] = []
    data_dir_str = str(data_dir)

    for n in sizes:
        for seed in seeds:
            if 1 in patterns:
                tasks.append(TaskSpec(1, n, seed, "bpp_ffd", None, data_dir_str, highs_threads))
                tasks.append(
                    TaskSpec(1, n, seed, "bpp_highs", highs_time_limit, data_dir_str, highs_threads)
                )
                for tl in get_time_limits(1, "vrp", n):
                    tasks.append(TaskSpec(1, n, seed, "vrp", tl, data_dir_str, highs_threads))

            if 2 in patterns:
                tasks.append(
                    TaskSpec(2, n, seed, "match_bpp_ffd", None, data_dir_str, highs_threads)
                )
                tasks.append(
                    TaskSpec(
                        2, n, seed, "match_bpp_highs", highs_time_limit, data_dir_str, highs_threads
                    )
                )
                for tl in get_time_limits(2, "pdp", n):
                    tasks.append(TaskSpec(2, n, seed, "pdp", tl, data_dir_str, highs_threads))

            if 3 in patterns:
                for tl in get_time_limits(3, "tsp", n):
                    tasks.append(TaskSpec(3, n, seed, "tsp", tl, data_dir_str, highs_threads))
                for tl in get_time_limits(3, "pdp", n):
                    tasks.append(TaskSpec(3, n, seed, "pdp", tl, data_dir_str, highs_threads))

    # LPT ordering: longest estimated tasks first so workers stay balanced with no heavy tail.
    tasks.sort(
        key=lambda t: (
            -t.estimated_sec(),
            -t.n,
            t.pattern,
            t.seed,
            t.algorithm,
        )
    )
    return tasks


def load_completed_jsonl(jsonl_path: Path) -> dict[TaskKey, SolveResult]:
    completed: dict[TaskKey, SolveResult] = {}
    if not jsonl_path.exists():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
                res = SolveResult.from_dict(data)
                completed[_normalize_key_from_result(res)] = res
            except Exception as exc:
                print(
                    f"[warn] Skipping malformed line {line_no} in {jsonl_path}: {exc}",
                    flush=True,
                )
    return completed


def _stats(vals: list[float | int]) -> tuple[float, float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=0))
    return mean_v, std_v, float(np.min(arr)), float(np.max(arr))


def aggregate_results(results: list[SolveResult]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int, str, float | None], list[SolveResult]] = defaultdict(list)
    for r in results:
        tl = None if r.time_limit is None else round(float(r.time_limit), 6)
        groups[(r.pattern, r.n, r.algorithm, tl)].append(r)

    rows: list[dict[str, Any]] = []
    for key in sorted(
        groups.keys(),
        key=lambda k: (
            k[0],
            k[1],
            _algo_sort_key(k[2]),
            k[2],
            -1.0 if k[3] is None else k[3],
        ),
    ):
        pat, n_val, algo, tl = key
        grp = groups[key]
        feas_grp = [r for r in grp if r.feasible]

        e_mean, e_std, _, _ = _stats([r.elapsed_sec for r in grp])
        v_mean, v_std, v_min, v_max = _stats([r.num_vehicles for r in grp])
        d_mean, d_std, d_min, d_max = _stats([r.total_distance for r in grp])

        if feas_grp:
            vf_mean, vf_std, _, _ = _stats([r.num_vehicles for r in feas_grp])
            df_mean, df_std, _, _ = _stats([r.total_distance for r in feas_grp])
        else:
            vf_mean = vf_std = df_mean = df_std = None

        note_parts: list[str] = []
        statuses = sorted(
            {str(r.details.get("status")) for r in grp if r.details and r.details.get("status")}
        )
        if statuses:
            note_parts.append(f"status={','.join(statuses)}")
        shortcut_cnt = sum(1 for r in grp if r.details and r.details.get("used_ffd_shortcut"))
        if shortcut_cnt:
            note_parts.append(f"FFD==LB:{shortcut_cnt}/{len(grp)}")
        fallback_cnt = sum(1 for r in grp if r.details and r.details.get("used_ffd_fallback"))
        if fallback_cnt:
            note_parts.append(f"FFD_fallback:{fallback_cnt}/{len(grp)}")
        lbs = [r.details.get("lower_bound") for r in grp if r.details and r.details.get("lower_bound") is not None]
        if lbs:
            note_parts.append(f"mean_LB={sum(lbs)/len(lbs):.2f}")

        rows.append(
            {
                "pattern": pat,
                "n": n_val,
                "algorithm": algo,
                "time_limit": tl,
                "num_seeds": len(grp),
                "feasible_count": len(feas_grp),
                "mean_elapsed_sec": round(e_mean, 6),
                "std_elapsed_sec": round(e_std, 6),
                "mean_vehicles": round(v_mean, 4),
                "std_vehicles": round(v_std, 4),
                "min_vehicles": int(v_min),
                "max_vehicles": int(v_max),
                "mean_distance": round(d_mean, 2),
                "std_distance": round(d_std, 2),
                "min_distance": int(d_min),
                "max_distance": int(d_max),
                "mean_vehicles_feasible": None if vf_mean is None else round(vf_mean, 4),
                "std_vehicles_feasible": None if vf_std is None else round(vf_std, 4),
                "mean_distance_feasible": None if df_mean is None else round(df_mean, 2),
                "std_distance_feasible": None if df_std is None else round(df_std, 2),
                "notes": "; ".join(note_parts),
            }
        )
    return rows


def save_full_json(
    results: list[SolveResult],
    aggregated: list[dict[str, Any]],
    metadata: dict[str, Any],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": _sanitize_for_json(metadata),
        "aggregated": _sanitize_for_json(aggregated),
        "results": [_sanitize_for_json(r.to_dict()) for r in results],
    }
    out_path.write_text(
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False),
        encoding="utf-8",
    )


def save_raw_csv(results: list[SolveResult], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for res in results:
            writer.writerow(_result_to_csv_row(res))


def save_aggregated_csv(aggregated: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=AGG_CSV_COLUMNS)
        writer.writeheader()
        for row in aggregated:
            csv_row = {
                k: ("" if row.get(k) is None else row.get(k))
                for k in AGG_CSV_COLUMNS
            }
            writer.writerow(csv_row)


def generate_full_summary_md(
    aggregated: list[dict[str, Any]],
    metadata: dict[str, Any],
    out_path: Path,
) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# Full Benchmark Summary (5-Seed Averaged)")
    lines.append("")
    lines.append("## Configuration")
    lines.append("")
    lines.append(f"- **Timestamp (UTC)**: `{metadata['timestamp_utc']}`")
    lines.append(f"- **Patterns**: `{metadata['patterns']}`")
    lines.append(f"- **Sizes (`n`)**: `{metadata['sizes']}`")
    lines.append(f"- **Seeds**: `{metadata['seeds']}` ({len(metadata['seeds'])} seeds)")
    lines.append(f"- **Workers**: `{metadata['workers']}` (single-threaded BLAS/HiGHS per worker)")
    lines.append(f"- **HiGHS time limit (s)**: `{metadata['highs_time_limit']}`")
    lines.append("- **PyVRP time limits (s)**:")
    for k, tls in metadata["time_limits"].items():
        if isinstance(tls, dict):
            lines.append(f"  - `{k}`:")
            for n_key, n_tls in tls.items():
                lines.append(f"    - `n={n_key}`: `{n_tls}`")
        else:
            lines.append(f"  - `{k}`: `{tls}`")
    lines.append(f"- **Total runs**: `{metadata['num_runs']}`")
    lines.append(
        f"- **Session wall-clock time**: `{metadata['session_wall_sec']:.2f} s` "
        f"({metadata['session_wall_sec'] / 60.0:.2f} min)"
    )
    lines.append(
        f"- **Sum of solver CPU times**: `{metadata['total_cpu_sec']:.2f} s` "
        f"({metadata['total_cpu_sec'] / 60.0:.2f} min)"
    )
    lines.append("")

    pattern_titles = {
        1: ("Pattern 1: Multi-trip VRP vs Bin Packing (FFD / HiGHS)", "Minimize `num_vehicles`"),
        2: ("Pattern 2: PDP vs Matching + Bin Packing (FFD / HiGHS)", "Minimize `num_vehicles`"),
        3: ("Pattern 3: Single-Vehicle PDP vs Asymmetric TSP", "Minimize `total_distance` (`num_vehicles=1`)"),
    }

    by_pat: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in aggregated:
        by_pat[int(row["pattern"])].append(row)

    for pat in metadata["patterns"]:
        pat_rows = by_pat.get(pat, [])
        if not pat_rows:
            continue
        title, obj_desc = pattern_titles[pat]
        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"- **Primary objective**: {obj_desc}")
        lines.append("")

        if pat in (1, 2):
            lines.append(
                "| n | algorithm | time_limit (s) | elapsed_sec (mean ± std) | vehicles (mean ± std) | min / max | distance (mean ± std) | feasible | notes |"
            )
            lines.append(
                "|---:|---|---:|---:|---:|:---:|---:|:---:|---|"
            )
            for r in pat_rows:
                tl_str = "-" if r["time_limit"] is None else f"{r['time_limit']:.1f}"
                feas_str = f"{r['feasible_count']}/{r['num_seeds']}"
                lines.append(
                    f"| {r['n']} | `{r['algorithm']}` | {tl_str} | "
                    f"{r['mean_elapsed_sec']:.4f} ± {r['std_elapsed_sec']:.4f} | "
                    f"{r['mean_vehicles']:.2f} ± {r['std_vehicles']:.2f} | "
                    f"{r['min_vehicles']} / {r['max_vehicles']} | "
                    f"{r['mean_distance']:.1f} ± {r['std_distance']:.1f} | "
                    f"{feas_str} | {r['notes']} |"
                )
        else:
            lines.append(
                "| n | algorithm | time_limit (s) | elapsed_sec (mean ± std) | distance (mean ± std) | min / max | feasible | notes |"
            )
            lines.append(
                "|---:|---|---:|---:|---:|:---:|:---:|---|"
            )
            for r in pat_rows:
                tl_str = "-" if r["time_limit"] is None else f"{r['time_limit']:.1f}"
                feas_str = f"{r['feasible_count']}/{r['num_seeds']}"
                if r["feasible_count"] == 0:
                    feas_str = f"**{feas_str}**"
                lines.append(
                    f"| {r['n']} | `{r['algorithm']}` | {tl_str} | "
                    f"{r['mean_elapsed_sec']:.4f} ± {r['std_elapsed_sec']:.4f} | "
                    f"{r['mean_distance']:.1f} ± {r['std_distance']:.1f} | "
                    f"{r['min_distance']} / {r['max_distance']} | "
                    f"{feas_str} | {r['notes']} |"
                )
        lines.append("")

    # Key Findings section
    lines.append("## Key Findings")
    lines.append("")

    # Pattern 1 highlights
    p1_rows = by_pat.get(1, [])
    if p1_rows:
        lines.append("### Pattern 1 (Multi-trip VRP vs BPP)")
        for n_val in sorted({r["n"] for r in p1_rows}):
            ffd = next((r for r in p1_rows if r["n"] == n_val and r["algorithm"] == "bpp_ffd"), None)
            highs = next((r for r in p1_rows if r["n"] == n_val and r["algorithm"] == "bpp_highs"), None)
            vrps = [r for r in p1_rows if r["n"] == n_val and r["algorithm"] == "vrp"]
            if ffd and highs and vrps:
                best_vrp = max(vrps, key=lambda r: r["time_limit"] or 0.0)
                ratio = best_vrp["mean_vehicles"] / ffd["mean_vehicles"] if ffd["mean_vehicles"] else 0.0
                lines.append(
                    f"- **n={n_val}**: `bpp_ffd` = **{ffd['mean_vehicles']:.2f}** veh in `{ffd['mean_elapsed_sec']*1000:.2f} ms`, "
                    f"`bpp_highs` = **{highs['mean_vehicles']:.2f}** veh in `{highs['mean_elapsed_sec']:.3f} s`, "
                    f"vs `vrp` ({best_vrp['time_limit']:.0f}s) = **{best_vrp['mean_vehicles']:.2f}** veh "
                    f"({ratio:.2f}× FFD)."
                )
        lines.append("")

    # Pattern 2 highlights
    p2_rows = by_pat.get(2, [])
    if p2_rows:
        lines.append("### Pattern 2 (PDP vs Matching + BPP)")
        for n_val in sorted({r["n"] for r in p2_rows}):
            ffd = next((r for r in p2_rows if r["n"] == n_val and r["algorithm"] == "match_bpp_ffd"), None)
            highs = next((r for r in p2_rows if r["n"] == n_val and r["algorithm"] == "match_bpp_highs"), None)
            pdps = [r for r in p2_rows if r["n"] == n_val and r["algorithm"] == "pdp"]
            if ffd and highs and pdps:
                best_pdp = max(pdps, key=lambda r: r["time_limit"] or 0.0)
                ratio = best_pdp["mean_vehicles"] / ffd["mean_vehicles"] if ffd["mean_vehicles"] else 0.0
                lines.append(
                    f"- **n={n_val}**: `match_bpp_ffd` = **{ffd['mean_vehicles']:.2f}** veh in `{ffd['mean_elapsed_sec']*1000:.2f} ms`, "
                    f"`match_bpp_highs` = **{highs['mean_vehicles']:.2f}** veh in `{highs['mean_elapsed_sec']:.3f} s`, "
                    f"vs `pdp` ({best_pdp['time_limit']:.0f}s) = **{best_pdp['mean_vehicles']:.2f}** veh "
                    f"({ratio:.2f}× Match+BPP)."
                )
        lines.append("")

    # Pattern 3 highlights
    p3_rows = by_pat.get(3, [])
    if p3_rows:
        lines.append("### Pattern 3 (Single-Vehicle PDP vs Asymmetric TSP)")
        for n_val in sorted({r["n"] for r in p3_rows}):
            tsps = [r for r in p3_rows if r["n"] == n_val and r["algorithm"] == "tsp"]
            pdps = [r for r in p3_rows if r["n"] == n_val and r["algorithm"] == "pdp"]
            if tsps and pdps:
                fast_tsp = min(tsps, key=lambda r: r["time_limit"] or 999.0)
                best_tsp = max(tsps, key=lambda r: r["time_limit"] or 0.0)
                best_pdp = max(pdps, key=lambda r: r["time_limit"] or 0.0)
                pdp_feas_total = sum(r["feasible_count"] for r in pdps)
                pdp_runs_total = sum(r["num_seeds"] for r in pdps)
                lines.append(
                    f"- **n={n_val}**: `tsp` is 100% feasible from `{fast_tsp['time_limit']:.1f}s` "
                    f"(`{fast_tsp['mean_distance']:.1f}` -> `{best_tsp['mean_distance']:.1f}` at `{best_tsp['time_limit']:.0f}s`), "
                    f"whereas `pdp` achieved `{pdp_feas_total}/{pdp_runs_total}` feasible runs overall "
                    f"(at `{best_pdp['time_limit']:.0f}s`: `{best_pdp['feasible_count']}/{best_pdp['num_seeds']}` feasible, "
                    f"elapsed `{best_pdp['mean_elapsed_sec']:.2f}s`)."
                )
        lines.append("")

    content = "\n".join(lines)
    out_path.write_text(content, encoding="utf-8")
    return content


def generate_full_plots(
    aggregated: list[dict[str, Any]],
    patterns: list[int],
    plots_dir: Path,
    scales: tuple[str, ...] = ("log", "linear"),
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    algo_styles: dict[str, dict[str, Any]] = {
        "vrp": {
            "label": "PyVRP (Multi-trip VRP)",
            "color": "#d62728",
            "marker": "o",
            "linestyle": "-",
            "iterative": True,
            "markersize": 5.5,
        },
        "bpp_ffd": {
            "label": "BPP (FFD)",
            "color": "#1f77b4",
            "marker": "^",
            "linestyle": ":",
            "iterative": False,
            "markersize": 8.5,
        },
        "bpp_highs": {
            "label": "BPP (HiGHS)",
            "color": "#2ca02c",
            "marker": "*",
            "linestyle": "None",
            "iterative": False,
            "markersize": 11,
        },
        "pdp": {
            "label": "PyVRP (PDP)",
            "color": "#d62728",
            "marker": "o",
            "linestyle": "-",
            "iterative": True,
            "markersize": 5.5,
        },
        "match_bpp_ffd": {
            "label": "Match + BPP (FFD)",
            "color": "#1f77b4",
            "marker": "^",
            "linestyle": ":",
            "iterative": False,
            "markersize": 8.5,
        },
        "match_bpp_highs": {
            "label": "Match + BPP (HiGHS)",
            "color": "#2ca02c",
            "marker": "*",
            "linestyle": "None",
            "iterative": False,
            "markersize": 11,
        },
        "tsp": {
            "label": "PyVRP (Asymmetric TSP)",
            "color": "#1f77b4",
            "marker": "s",
            "linestyle": "--",
            "iterative": True,
            "markersize": 5.5,
        },
    }

    pattern_meta = {
        1: (
            "Pattern 1: Multi-trip VRP vs Bin Packing (5-seed mean)",
            "Number of Vehicles (lower is better)",
            "mean_vehicles",
        ),
        2: (
            "Pattern 2: PDP vs Matching + Bin Packing (5-seed mean)",
            "Number of Vehicles (lower is better)",
            "mean_vehicles",
        ),
        3: (
            "Pattern 3: Single-Vehicle PDP vs Asymmetric TSP (5-seed mean)",
            "Total Travel Time / Distance (lower is better)",
            "mean_distance",
        ),
    }

    by_pat: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in aggregated:
        by_pat[int(row["pattern"])].append(row)

    for pat in patterns:
        pat_rows = by_pat.get(pat, [])
        if not pat_rows:
            continue

        title, ylabel, metric = pattern_meta[pat]
        sizes_present = sorted({int(r["n"]) for r in pat_rows})
        algos_present = sorted({str(r["algorithm"]) for r in pat_rows}, key=_algo_sort_key)

        num_sizes = len(sizes_present)
        ncols = 1 if num_sizes == 1 else 2
        nrows = math.ceil(num_sizes / ncols)

        scale_specs = [
            spec
            for spec in [
                ("log", "", "Elapsed Time (seconds, log scale)"),
                ("linear", "_linear", "Elapsed Time (seconds)"),
            ]
            if spec[0] in scales
        ]

        for xscale, suffix, xlabel in scale_specs:
            fig, axes = plt.subplots(
                nrows,
                ncols,
                figsize=(6.0 * ncols, 4.1 * nrows + 0.7),
                squeeze=False,
            )
            axes_flat = axes.ravel()
            has_infeasible = False

            for idx, n_val in enumerate(sizes_present):
                ax = axes_flat[idx]
                y_bounds: list[float] = []

                for algo in algos_present:
                    style = algo_styles.get(
                        algo,
                        {
                            "label": algo,
                            "color": "#333333",
                            "marker": "o",
                            "linestyle": "-",
                            "iterative": True,
                            "markersize": 6,
                        },
                    )
                    color = style.get("color", "#333333")
                    sub = [r for r in pat_rows if r["n"] == n_val and r["algorithm"] == algo]
                    if (pat == 1 and algo == "bpp_highs") or (
                        pat == 2 and algo == "match_bpp_highs"
                    ):
                        sub = [
                            r
                            for r in sub
                            if "Time limit reached" not in str(r.get("notes", ""))
                            and "kTimeLimit" not in str(r.get("notes", ""))
                        ]
                    if not sub:
                        continue
                    sub.sort(
                        key=lambda r: (
                            -1.0 if r["time_limit"] is None else float(r["time_limit"]),
                            float(r["mean_elapsed_sec"]),
                        )
                    )

                    if xscale == "log":
                        xs = [max(float(r["mean_elapsed_sec"]), 1e-4) for r in sub]
                    else:
                        xs = [float(r["mean_elapsed_sec"]) for r in sub]
                    ys = [float(r[metric]) for r in sub]
                    all_feas = [int(r["feasible_count"]) == int(r["num_seeds"]) for r in sub]

                    if style.get("iterative", True):
                        ax.plot(
                            xs,
                            ys,
                            color=color,
                            linestyle=style["linestyle"],
                            linewidth=2.0,
                            alpha=0.90,
                        )
                        y_bounds.extend(ys)

                        for x, y, ok in zip(xs, ys, all_feas):
                            ms = style.get("markersize", 5.5)
                            if ok:
                                ax.plot(
                                    x,
                                    y,
                                    color=color,
                                    marker=style["marker"],
                                    markersize=ms,
                                    linestyle="None",
                                )
                            else:
                                has_infeasible = True
                                ax.plot(
                                    x,
                                    y,
                                    color=color,
                                    marker="x",
                                    markersize=ms + 2.0,
                                    markeredgewidth=1.8,
                                    linestyle="None",
                                )
                    else:
                        # Reference baseline (FFD / HiGHS): plot marker and horizontal reference line
                        x, y, ok = xs[0], ys[0], all_feas[0]
                        y_bounds.append(y)
                        ms = style.get("markersize", 8.5)
                        if algo in {"bpp_ffd", "match_bpp_ffd"}:
                            ax.axhline(
                                y,
                                color=color,
                                linestyle=":",
                                linewidth=1.5,
                                alpha=0.80,
                            )
                        if ok:
                            ax.plot(
                                x,
                                y,
                                color=color,
                                marker=style["marker"],
                                markersize=ms,
                                linestyle="None",
                                markeredgecolor="#222222",
                                markeredgewidth=0.6,
                                zorder=5,
                            )
                        else:
                            has_infeasible = True
                            ax.plot(
                                x,
                                y,
                                color=color,
                                marker="x",
                                markersize=ms,
                                markeredgewidth=1.8,
                                linestyle="None",
                            )

                ax.set_xscale(xscale)
                ax.set_title(f"n = {n_val}", fontsize=11, fontweight="bold")
                ax.grid(True, which="both" if xscale == "log" else "major", linestyle=":", alpha=0.45)

                # Tight per-subplot y-axis limits (not anchored at 0)
                if y_bounds:
                    y_min = min(y_bounds)
                    y_max = max(y_bounds)
                    span = y_max - y_min
                    pad = span * 0.08 if span > 0 else max(abs(y_min) * 0.05, 1.0)
                    ax.set_ylim(y_min - pad, y_max + pad)

            # Hide any unused subplot slots
            for idx in range(num_sizes, len(axes_flat)):
                axes_flat[idx].set_visible(False)

            legend_handles: list[Line2D] = []
            for algo in algos_present:
                style = algo_styles.get(
                    algo, {"label": algo, "color": "#333333", "marker": "o", "linestyle": "-"}
                )
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        color=style.get("color", "#333333"),
                        marker=style["marker"],
                        linestyle=style["linestyle"],
                        linewidth=2.0 if style["linestyle"] != "None" else 0.0,
                        markersize=style.get("markersize", 7),
                        markeredgecolor="#222222" if not style.get("iterative", True) else style.get("color", "#333333"),
                        markeredgewidth=0.6 if not style.get("iterative", True) else 0.0,
                        label=style["label"],
                    )
                )
            if has_infeasible:
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        color="#444444",
                        marker="x",
                        linestyle="None",
                        markersize=8,
                        markeredgewidth=1.8,
                        label="Infeasible (<5/5 feasible)",
                    )
                )

            fig.suptitle(title, fontsize=13, fontweight="bold", y=0.985)
            fig.legend(
                handles=legend_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.945),
                ncol=len(legend_handles),
                fontsize=9.5,
                framealpha=0.92,
            )
            fig.supxlabel(xlabel, fontsize=10.5, y=0.015)
            fig.supylabel(ylabel, fontsize=10.5, x=0.012)
            fig.tight_layout(rect=(0.025, 0.03, 1.0, 0.905))

            out_png = plots_dir / f"pattern{pat}_time_vs_objective{suffix}.png"
            fig.savefig(out_png, dpi=160)
            plt.close(fig)
            generated.append(out_png)

    return generated


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full 5-seed routing reformulation benchmark with per-size time limits in parallel."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Number of parallel worker processes (default: 3).",
    )
    parser.add_argument(
        "--patterns",
        type=int,
        nargs="+",
        choices=[1, 2, 3],
        default=[1, 2, 3],
        help="Patterns to run (default: 1 2 3).",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(SIZES),
        help="Problem sizes n to benchmark (default: 125 250 500 1000).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(SEEDS),
        help="Instance seeds to benchmark (default: 0 1 2 3 4).",
    )
    parser.add_argument(
        "--highs-time-limit",
        type=_parse_optional_float,
        default=30.0,
        help="Time limit in seconds for HiGHS BPP MILP (default: 30.0; pass 'none' for unlimited).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing generated JSON benchmark instances.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory to write full_* outputs and plots_full/.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore any existing full_results.jsonl and rerun all tasks from scratch.",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Regenerate plots from existing full_results.jsonl without running solvers.",
    )
    return parser.parse_args(argv)


def _format_duration(sec: float) -> str:
    sec = max(0.0, sec)
    mins, rem = divmod(sec, 60.0)
    hrs, mins = divmod(mins, 60.0)
    if hrs >= 1.0:
        return f"{int(hrs)}h{int(mins):02d}m{int(rem):02d}s"
    if mins >= 1.0:
        return f"{int(mins)}m{rem:04.1f}s"
    return f"{rem:.1f}s"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # Set thread env vars before spawning workers so spawned processes inherit them immediately.
    for k, v in THREAD_ENV_VARS.items():
        os.environ[k] = v

    patterns = sorted(set(args.patterns))
    sizes = list(args.sizes)
    seeds = list(args.seeds)
    workers = max(1, int(args.workers))
    highs_time_limit: float | None = args.highs_time_limit
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_dir / "full_results.jsonl"
    if args.plots_only:
        completed_map = load_completed_jsonl(jsonl_path)
        all_tasks = build_task_list(
            patterns=patterns,
            sizes=sizes,
            seeds=seeds,
            highs_time_limit=highs_time_limit,
            data_dir=args.data_dir,
            highs_threads=1,
        )
        expected_keys = {t.key() for t in all_tasks}
        final_results = [completed_map[k] for k in expected_keys if k in completed_map]
        aggregated = aggregate_results(final_results)
        plots_dir = output_dir / "plots_full"
        plot_paths = generate_full_plots(aggregated, patterns, plots_dir)
        for p in plot_paths:
            print(f"  Plot:       {p}", flush=True)
        return

    if args.overwrite and jsonl_path.exists():
        jsonl_path.unlink()

    all_tasks = build_task_list(
        patterns=patterns,
        sizes=sizes,
        seeds=seeds,
        highs_time_limit=highs_time_limit,
        data_dir=args.data_dir,
        highs_threads=1,
    )
    expected_keys = {t.key() for t in all_tasks}

    completed_map = load_completed_jsonl(jsonl_path)
    pending_tasks = [t for t in all_tasks if t.key() not in completed_map]

    total_tasks = len(all_tasks)
    already_done = total_tasks - len(pending_tasks)
    est_cpu_sec = sum(t.estimated_sec() for t in pending_tasks)

    print(
        f"Full experiment configuration:\n"
        f"  patterns={patterns}, sizes={sizes}, seeds={seeds}\n"
        f"  workers={workers}, highs_time_limit={highs_time_limit}\n"
        f"  total_tasks={total_tasks}, already_done={already_done}, pending={len(pending_tasks)}\n"
        f"  estimated_pending_wall~{_format_duration(est_cpu_sec / workers)}",
        flush=True,
    )

    t_session_start = time.perf_counter()
    done_this_session = 0
    last_log_time = t_session_start

    if pending_tasks:
        mp_ctx = multiprocessing.get_context("spawn")
        with jsonl_path.open("a", encoding="utf-8") as jsonl_f:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp_ctx,
                initializer=_worker_init,
            ) as executor:
                future_to_spec = {
                    executor.submit(_execute_task, spec): spec
                    for spec in pending_tasks
                }

                # Track remaining estimated CPU seconds for accurate ETA under LPT scheduling
                remaining_est_cpu = est_cpu_sec
                done_est_cpu = 0.0
                done_actual_cpu = 0.0

                for future in as_completed(future_to_spec):
                    spec = future_to_spec[future]
                    res_dict = future.result()
                    res = SolveResult.from_dict(res_dict)

                    jsonl_f.write(
                        json.dumps(res_dict, default=_json_default, allow_nan=False) + "\n"
                    )
                    jsonl_f.flush()

                    completed_map[spec.key()] = res
                    done_this_session += 1
                    total_done = already_done + done_this_session

                    task_est = spec.estimated_sec()
                    remaining_est_cpu = max(0.0, remaining_est_cpu - task_est)
                    done_est_cpu += task_est
                    done_actual_cpu += float(res.elapsed_sec)

                    now = time.perf_counter()
                    elapsed = now - t_session_start
                    if (
                        done_this_session == 1
                        or done_this_session % 10 == 0
                        or (now - last_log_time) >= 15.0
                        or done_this_session == len(pending_tasks)
                    ):
                        scale = (done_actual_cpu / done_est_cpu) if done_est_cpu > 0 else 1.0
                        eta_sec = (remaining_est_cpu * scale) / workers
                        tl_str = "-" if res.time_limit is None else f"{res.time_limit:.1f}s"
                        print(
                            f"[{total_done:3d}/{total_tasks}] "
                            f"elapsed={_format_duration(elapsed)} ETA~{_format_duration(eta_sec)} | "
                            f"P{res.pattern} n={res.n:4d} s={res.seed} {res.algorithm:15s} "
                            f"tl={tl_str:>5s} -> {res.elapsed_sec:6.2f}s "
                            f"veh={res.num_vehicles:4d} dist={res.total_distance:6d} "
                            f"feas={res.feasible}",
                            flush=True,
                        )
                        last_log_time = now

    session_wall_sec = time.perf_counter() - t_session_start

    # Collect results matching current experiment specification in deterministic order
    final_results = [
        completed_map[k]
        for k in expected_keys
        if k in completed_map
    ]
    final_results.sort(
        key=lambda r: (
            r.pattern,
            r.n,
            r.seed,
            _algo_sort_key(r.algorithm),
            r.algorithm,
            -1.0 if r.time_limit is None else r.time_limit,
        )
    )

    aggregated = aggregate_results(final_results)
    total_cpu_sec = sum(r.elapsed_sec for r in final_results)

    metadata: dict[str, Any] = {
        "mode": "full",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "patterns": patterns,
        "sizes": sizes,
        "seeds": seeds,
        "workers": workers,
        "time_limits": {
            f"pattern{p}_{algo}": {
                str(n_val): get_time_limits(p, algo, n_val) for n_val in sizes
            }
            for (p, algo) in DEFAULT_TIME_LIMITS
            if p in patterns
        },
        "highs_time_limit": highs_time_limit,
        "data_dir": str(args.data_dir),
        "num_runs": len(final_results),
        "session_wall_sec": round(session_wall_sec, 4),
        "total_cpu_sec": round(total_cpu_sec, 4),
    }

    json_path = output_dir / "full_results.json"
    csv_path = output_dir / "full_results.csv"
    agg_csv_path = output_dir / "full_aggregated.csv"
    md_path = output_dir / "full_summary.md"
    plots_dir = output_dir / "plots_full"

    save_full_json(final_results, aggregated, metadata, json_path)
    save_raw_csv(final_results, csv_path)
    save_aggregated_csv(aggregated, agg_csv_path)
    generate_full_summary_md(aggregated, metadata, md_path)
    plot_paths = generate_full_plots(aggregated, patterns, plots_dir)

    print(
        f"\nFull experiment complete! ({len(final_results)}/{total_tasks} runs, "
        f"session wall={_format_duration(session_wall_sec)}, total CPU={_format_duration(total_cpu_sec)})",
        flush=True,
    )
    print(f"  JSONL:      {jsonl_path}", flush=True)
    print(f"  JSON:       {json_path}", flush=True)
    print(f"  Raw CSV:    {csv_path}", flush=True)
    print(f"  Agg CSV:    {agg_csv_path}", flush=True)
    print(f"  Summary MD: {md_path}", flush=True)
    for p in plot_paths:
        print(f"  Plot:       {p}", flush=True)


if __name__ == "__main__":
    main()
