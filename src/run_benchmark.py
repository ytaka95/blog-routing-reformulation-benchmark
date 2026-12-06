"""Benchmark runner for all 3 routing reformulation patterns.

Usage:
    .venv/bin/python -m src.run_benchmark --mode quick --plot
    .venv/bin/python -m src.run_benchmark --mode full --plot
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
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
from src.pattern1_bpp import solve_pattern1_bpp_ffd, solve_pattern1_bpp_highs
from src.pattern1_vrp import solve_pattern1_vrp
from src.pattern2_match_bpp import (
    solve_pattern2_match_bpp_ffd,
    solve_pattern2_match_bpp_highs,
)
from src.pattern2_pdp import solve_pattern2_pdp
from src.pattern3_pdp import solve_pattern3_pdp
from src.pattern3_tsp import solve_pattern3_tsp

MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "quick": {
        "sizes": [125, 250, 500, 1000],
        "seeds": [0],
        "time_limits": [1.0, 5.0],
        "highs_time_limit": 10.0,
    },
    "full": {
        "sizes": list(SIZES),
        "seeds": list(SEEDS),
        "time_limits": [1.0, 5.0, 15.0, 30.0, 60.0],
        "highs_time_limit": None,
    },
}

CSV_COLUMNS: list[str] = [
    "pattern",
    "n",
    "seed",
    "algorithm",
    "time_limit",
    "elapsed_sec",
    "num_vehicles",
    "total_distance",
    "feasible",
    "status",
    "mip_gap",
    "lower_bound",
    "ffd_upper_bound",
    "num_iterations",
    "excess_load",
    "matching_sec",
    "bpp_sec",
    "empty_distance",
    "loaded_distance",
    "notes",
]


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


_UNSET = object()


def _parse_optional_float(value: str) -> float | None:
    if value.strip().lower() in {"none", "null", "inf", "unlimited"}:
        return None
    val = float(value)
    if val <= 0:
        raise argparse.ArgumentTypeError("time limit must be positive or 'none'")
    return val


def _format_details_brief(res: SolveResult) -> str:
    d = res.details or {}
    parts: list[str] = []

    if "status" in d and d["status"] is not None:
        parts.append(f"status={d['status']}")
    if "mip_gap" in d and d["mip_gap"] is not None:
        gap = d["mip_gap"]
        if isinstance(gap, (int, float)) and math.isfinite(gap):
            parts.append(f"gap={gap:.4f}")
        else:
            parts.append(f"gap={gap}")
    if "lower_bound" in d and d["lower_bound"] is not None:
        parts.append(f"LB={d['lower_bound']}")
    if d.get("used_ffd_shortcut"):
        parts.append("FFD==LB")
    if d.get("used_ffd_fallback"):
        parts.append("FFD_fallback")
    if "num_combined_trips" in d:
        parts.append(
            f"trips={d.get('num_trips', '?')}(pair={d['num_combined_trips']})"
        )
    if "matching_sec" in d and "bpp_sec" in d:
        parts.append(
            f"match={d['matching_sec']:.4f}s,bpp={d['bpp_sec']:.4f}s"
        )
    if "empty_distance" in d and "loaded_distance" in d:
        parts.append(
            f"empty={d['empty_distance']},loaded={d['loaded_distance']}"
        )
    if "num_iterations" in d and d["num_iterations"] is not None:
        parts.append(f"iter={d['num_iterations']}")
    if "excess_load" in d and d["excess_load"]:
        ex = d["excess_load"]
        if any(v > 0 for v in ex):
            parts.append(f"excess_load={ex}")
    if "build_sec" in d and isinstance(d["build_sec"], (int, float)) and d["build_sec"] >= 0.5:
        parts.append(f"build={d['build_sec']:.2f}s")

    return "; ".join(parts)


def _result_to_csv_row(res: SolveResult) -> dict[str, Any]:
    d = res.details or {}
    mip_gap = d.get("mip_gap")
    if isinstance(mip_gap, float) and not math.isfinite(mip_gap):
        mip_gap = str(mip_gap)

    excess_load = d.get("excess_load")
    if isinstance(excess_load, list):
        excess_load = ",".join(str(x) for x in excess_load)

    return {
        "pattern": res.pattern,
        "n": res.n,
        "seed": res.seed,
        "algorithm": res.algorithm,
        "time_limit": "" if res.time_limit is None else res.time_limit,
        "elapsed_sec": f"{res.elapsed_sec:.6f}",
        "num_vehicles": res.num_vehicles,
        "total_distance": res.total_distance,
        "feasible": res.feasible,
        "status": d.get("status", ""),
        "mip_gap": "" if mip_gap is None else mip_gap,
        "lower_bound": d.get("lower_bound", ""),
        "ffd_upper_bound": d.get("ffd_upper_bound", ""),
        "num_iterations": d.get("num_iterations", ""),
        "excess_load": "" if excess_load is None else excess_load,
        "matching_sec": (
            f"{d['matching_sec']:.6f}" if "matching_sec" in d else ""
        ),
        "bpp_sec": f"{d['bpp_sec']:.6f}" if "bpp_sec" in d else "",
        "empty_distance": d.get("empty_distance", ""),
        "loaded_distance": d.get("loaded_distance", ""),
        "notes": _format_details_brief(res),
    }


def _log_result(res: SolveResult) -> None:
    tl_str = "-" if res.time_limit is None else f"{res.time_limit:.1f}s"
    brief = _format_details_brief(res)
    extra = f" | {brief}" if brief else ""
    print(
        f"  [P{res.pattern} n={res.n:4d} seed={res.seed}] "
        f"{res.algorithm:15s} tl={tl_str:>5s} -> "
        f"elapsed={res.elapsed_sec:7.3f}s veh={res.num_vehicles:4d} "
        f"dist={res.total_distance:7d} feas={str(res.feasible):5s}{extra}",
        flush=True,
    )


def run_pattern1(
    sizes: list[int],
    seeds: list[int],
    time_limits: list[float],
    highs_time_limit: float | None,
    data_dir: Path,
) -> list[SolveResult]:
    results: list[SolveResult] = []
    print("\n=== Pattern 1: Multi-trip VRP vs Bin Packing (FFD / HiGHS) ===", flush=True)
    for n in sizes:
        for seed in seeds:
            inst = load_pattern1(data_path(1, n, seed, data_dir))

            res_ffd = solve_pattern1_bpp_ffd(inst)
            _log_result(res_ffd)
            results.append(res_ffd)

            res_highs = solve_pattern1_bpp_highs(inst, time_limit=highs_time_limit)
            _log_result(res_highs)
            results.append(res_highs)

            for tl in time_limits:
                res_vrp = solve_pattern1_vrp(inst, time_limit=tl, seed=seed)
                _log_result(res_vrp)
                results.append(res_vrp)
    return results


def run_pattern2(
    sizes: list[int],
    seeds: list[int],
    time_limits: list[float],
    highs_time_limit: float | None,
    data_dir: Path,
) -> list[SolveResult]:
    results: list[SolveResult] = []
    print("\n=== Pattern 2: PDP vs Matching + Bin Packing (FFD / HiGHS) ===", flush=True)
    for n in sizes:
        for seed in seeds:
            inst = load_pattern2(data_path(2, n, seed, data_dir))

            res_ffd = solve_pattern2_match_bpp_ffd(inst)
            _log_result(res_ffd)
            results.append(res_ffd)

            res_highs = solve_pattern2_match_bpp_highs(
                inst, time_limit=highs_time_limit
            )
            _log_result(res_highs)
            results.append(res_highs)

            for tl in time_limits:
                res_pdp = solve_pattern2_pdp(inst, time_limit=tl, seed=seed)
                _log_result(res_pdp)
                results.append(res_pdp)
    return results


def run_pattern3(
    sizes: list[int],
    seeds: list[int],
    time_limits: list[float],
    data_dir: Path,
) -> list[SolveResult]:
    results: list[SolveResult] = []
    print("\n=== Pattern 3: Single-Vehicle PDP vs Asymmetric TSP ===", flush=True)
    for n in sizes:
        for seed in seeds:
            inst = load_pattern3(data_path(3, n, seed, data_dir))

            for tl in time_limits:
                res_tsp = solve_pattern3_tsp(inst, time_limit=tl, seed=seed)
                _log_result(res_tsp)
                results.append(res_tsp)

            for tl in time_limits:
                res_pdp = solve_pattern3_pdp(inst, time_limit=tl, seed=seed)
                _log_result(res_pdp)
                results.append(res_pdp)
    return results


def save_json(
    results: list[SolveResult],
    metadata: dict[str, Any],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "results": [r.to_dict() for r in results],
    }
    out_path.write_text(
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False),
        encoding="utf-8",
    )


def save_csv(results: list[SolveResult], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for res in results:
            writer.writerow(_result_to_csv_row(res))


def _algo_sort_key(algo: str) -> int:
    order = {
        "vrp": 0,
        "bpp_ffd": 1,
        "bpp_highs": 2,
        "pdp": 0,
        "match_bpp_ffd": 1,
        "match_bpp_highs": 2,
        "tsp": 1,
    }
    return order.get(algo, 99)


def generate_summary_markdown(
    results: list[SolveResult],
    metadata: dict[str, Any],
    out_path: Path,
) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    mode = metadata["mode"]
    seeds = metadata["seeds"]
    multi_seed = len(seeds) > 1

    lines.append(f"# Benchmark Summary (`{mode}` mode)")
    lines.append("")
    lines.append("## Configuration")
    lines.append("")
    lines.append(f"- **Timestamp (UTC)**: `{metadata['timestamp_utc']}`")
    lines.append(f"- **Patterns**: `{metadata['patterns']}`")
    lines.append(f"- **Sizes (`n`)**: `{metadata['sizes']}`")
    lines.append(f"- **Seeds**: `{seeds}`")
    lines.append(f"- **PyVRP time limits (s)**: `{metadata['time_limits']}`")
    lines.append(
        f"- **HiGHS time limit (s)**: `{metadata['highs_time_limit']}`"
    )
    lines.append(
        f"- **Total wall-clock time**: `{metadata['total_wall_sec']:.2f} s`"
    )
    lines.append("")

    pattern_titles = {
        1: ("Pattern 1: Multi-trip VRP vs Bin Packing (FFD / HiGHS)", "Minimize `num_vehicles`"),
        2: ("Pattern 2: PDP vs Matching + Bin Packing (FFD / HiGHS)", "Minimize `num_vehicles`"),
        3: ("Pattern 3: Single-Vehicle PDP vs Asymmetric TSP", "Minimize `total_distance` (`num_vehicles=1`)"),
    }

    by_pattern: dict[int, list[SolveResult]] = defaultdict(list)
    for r in results:
        by_pattern[r.pattern].append(r)

    anomalies: list[str] = []

    for pat in metadata["patterns"]:
        pat_results = by_pattern.get(pat, [])
        if not pat_results:
            continue
        title, objective_desc = pattern_titles[pat]
        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"- **Primary objective**: {objective_desc}")
        lines.append("")

        if not multi_seed:
            lines.append(
                "| n | algorithm | time_limit (s) | elapsed_sec | num_vehicles | total_distance | feasible | details |"
            )
            lines.append(
                "|---:|---|---:|---:|---:|---:|:---:|---|"
            )
            sorted_res = sorted(
                pat_results,
                key=lambda r: (
                    r.n,
                    _algo_sort_key(r.algorithm),
                    r.algorithm,
                    -1.0 if r.time_limit is None else r.time_limit,
                ),
            )
            for r in sorted_res:
                tl_str = "-" if r.time_limit is None else f"{r.time_limit:.1f}"
                feas_str = "Yes" if r.feasible else "**No**"
                details_str = _format_details_brief(r)
                lines.append(
                    f"| {r.n} | `{r.algorithm}` | {tl_str} | {r.elapsed_sec:.4f} | "
                    f"{r.num_vehicles} | {r.total_distance} | {feas_str} | {details_str} |"
                )

                if not r.feasible:
                    anomalies.append(
                        f"Pattern {r.pattern} (`n={r.n}`, `seed={r.seed}`, `{r.algorithm}`, `tl={tl_str}`): "
                        f"**infeasible** ({details_str or 'no details'})."
                    )
                if r.time_limit is not None and r.elapsed_sec > r.time_limit + 2.0:
                    anomalies.append(
                        f"Pattern {r.pattern} (`n={r.n}`, `seed={r.seed}`, `{r.algorithm}`, `tl={tl_str}s`): "
                        f"elapsed `{r.elapsed_sec:.2f}s` significantly exceeded time limit `{r.time_limit:.1f}s`."
                    )
        else:
            # Aggregate across seeds by (n, algorithm, time_limit)
            groups: dict[tuple[int, str, float | None], list[SolveResult]] = defaultdict(list)
            for r in pat_results:
                groups[(r.n, r.algorithm, r.time_limit)].append(r)

            lines.append(
                "| n | algorithm | time_limit (s) | mean_elapsed_sec | mean_vehicles | mean_distance | feasible_count | notes |"
            )
            lines.append(
                "|---:|---|---:|---:|---:|---:|:---:|---|"
            )
            for key in sorted(
                groups.keys(),
                key=lambda k: (
                    k[0],
                    _algo_sort_key(k[1]),
                    k[1],
                    -1.0 if k[2] is None else k[2],
                ),
            ):
                n_val, algo, tl = key
                grp = groups[key]
                tl_str = "-" if tl is None else f"{tl:.1f}"
                mean_elapsed = sum(r.elapsed_sec for r in grp) / len(grp)
                feas_grp = [r for r in grp if r.feasible]
                feas_cnt = f"{len(feas_grp)}/{len(grp)}"
                if feas_grp:
                    mean_veh = f"{sum(r.num_vehicles for r in feas_grp) / len(feas_grp):.2f}"
                    mean_dist = f"{sum(r.total_distance for r in feas_grp) / len(feas_grp):.1f}"
                else:
                    mean_veh = f"{sum(r.num_vehicles for r in grp) / len(grp):.2f} (infeas)"
                    mean_dist = f"{sum(r.total_distance for r in grp) / len(grp):.1f} (infeas)"

                statuses = sorted(
                    {str(r.details.get("status")) for r in grp if r.details.get("status")}
                )
                note_parts = []
                if statuses:
                    note_parts.append(f"status={','.join(statuses)}")
                if len(feas_grp) < len(grp):
                    anomalies.append(
                        f"Pattern {pat} (`n={n_val}`, `{algo}`, `tl={tl_str}`): "
                        f"only {feas_cnt} feasible."
                    )
                if tl is not None and mean_elapsed > tl + 2.0:
                    anomalies.append(
                        f"Pattern {pat} (`n={n_val}`, `{algo}`, `tl={tl_str}s`): "
                        f"mean elapsed `{mean_elapsed:.2f}s` exceeded time limit."
                    )

                lines.append(
                    f"| {n_val} | `{algo}` | {tl_str} | {mean_elapsed:.4f} | "
                    f"{mean_veh} | {mean_dist} | {feas_cnt} | {'; '.join(note_parts)} |"
                )

        lines.append("")

    if anomalies:
        lines.append("## Notes & Anomalies")
        lines.append("")
        for note in anomalies:
            lines.append(f"- {note}")
        lines.append("")

    content = "\n".join(lines)
    out_path.write_text(content, encoding="utf-8")
    return content


def generate_plots(
    results: list[SolveResult],
    patterns: list[int],
    plots_dir: Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    size_colors = {
        125: "#1f77b4",
        250: "#ff7f0e",
        500: "#2ca02c",
        1000: "#d62728",
    }

    algo_styles: dict[str, dict[str, Any]] = {
        "vrp": {"label": "PyVRP (Multi-trip VRP)", "marker": "o", "linestyle": "-", "iterative": True},
        "bpp_ffd": {"label": "BPP (FFD)", "marker": "^", "linestyle": "None", "iterative": False},
        "bpp_highs": {"label": "BPP (HiGHS)", "marker": "*", "linestyle": "None", "iterative": False, "markersize": 10},
        "pdp": {"label": "PyVRP (PDP)", "marker": "o", "linestyle": "-", "iterative": True},
        "match_bpp_ffd": {"label": "Match + BPP (FFD)", "marker": "^", "linestyle": "None", "iterative": False},
        "match_bpp_highs": {"label": "Match + BPP (HiGHS)", "marker": "*", "linestyle": "None", "iterative": False, "markersize": 10},
        "tsp": {"label": "PyVRP (Asymmetric TSP)", "marker": "s", "linestyle": "--", "iterative": True},
    }

    pattern_meta = {
        1: ("Pattern 1: Multi-trip VRP vs Bin Packing", "Number of Vehicles (lower is better)", "num_vehicles"),
        2: ("Pattern 2: PDP vs Matching + Bin Packing", "Number of Vehicles (lower is better)", "num_vehicles"),
        3: ("Pattern 3: Single-Vehicle PDP vs Asymmetric TSP", "Total Travel Time / Distance (lower is better)", "total_distance"),
    }

    by_pattern: dict[int, list[SolveResult]] = defaultdict(list)
    for r in results:
        by_pattern[r.pattern].append(r)

    for pat in patterns:
        pat_res = by_pattern.get(pat, [])
        if not pat_res:
            continue

        title, ylabel, metric = pattern_meta[pat]
        fig, ax = plt.subplots(figsize=(9, 5.5))

        # Group by (n, algorithm, time_limit) and average across seeds
        grouped: dict[tuple[int, str, float | None], list[SolveResult]] = defaultdict(list)
        for r in pat_res:
            grouped[(r.n, r.algorithm, r.time_limit)].append(r)

        sizes_present = sorted({r.n for r in pat_res})
        algos_present = sorted({r.algorithm for r in pat_res}, key=_algo_sort_key)

        has_infeasible = False

        for n_val in sizes_present:
            color = size_colors.get(n_val, "#333333")
            for algo in algos_present:
                style = algo_styles.get(
                    algo, {"label": algo, "marker": "o", "linestyle": "-", "iterative": True}
                )
                pts = []
                for (gn, galgo, gtl), grp in grouped.items():
                    if gn == n_val and galgo == algo:
                        mean_t = max(
                            sum(r.elapsed_sec for r in grp) / len(grp),
                            1e-4,
                        )
                        mean_y = sum(getattr(r, metric) for r in grp) / len(grp)
                        all_feas = all(r.feasible for r in grp)
                        pts.append((mean_t, mean_y, all_feas, gtl))

                if not pts:
                    continue
                pts.sort(key=lambda p: (p[3] if p[3] is not None else -1.0, p[0]))

                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                feas_flags = [p[2] for p in pts]

                if style.get("iterative", True) and len(pts) > 1:
                    # Connect points with line
                    ax.plot(
                        xs,
                        ys,
                        color=color,
                        linestyle=style["linestyle"],
                        linewidth=1.6,
                        alpha=0.8,
                    )

                for x, y, is_feas in zip(xs, ys, feas_flags):
                    ms = style.get("markersize", 7)
                    if is_feas:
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
                            markersize=ms + 1,
                            markeredgewidth=2.0,
                            linestyle="None",
                        )

        ax.set_xscale("log")
        ax.set_xlabel("Elapsed Time (seconds, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", linestyle=":", alpha=0.5)

        # Build clean combined legend (Colors = Size, Markers = Algorithm)
        legend_handles: list[Line2D] = []
        for n_val in sizes_present:
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=size_colors.get(n_val, "#333333"),
                    lw=3,
                    label=f"n = {n_val}",
                )
            )
        for algo in algos_present:
            style = algo_styles.get(algo, {"label": algo, "marker": "o", "linestyle": "-"})
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color="#444444",
                    marker=style["marker"],
                    linestyle=style["linestyle"],
                    markersize=style.get("markersize", 7),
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
                    markeredgewidth=2.0,
                    label="Infeasible solution",
                )
            )

        ax.legend(handles=legend_handles, loc="best", fontsize=8.5, framealpha=0.9)
        fig.tight_layout()

        out_png = plots_dir / f"pattern{pat}_time_vs_objective.png"
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        generated.append(out_png)

    return generated


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run routing reformulation benchmarks across Patterns 1, 2, and 3."
    )
    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="quick",
        help="Preset configuration: 'quick' (default) or 'full'.",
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
        default=None,
        help="Problem sizes n to benchmark (default: 125 250 500 1000).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Instance seeds to benchmark (default: [0] in quick, [0..4] in full).",
    )
    parser.add_argument(
        "--time-limits",
        type=float,
        nargs="+",
        default=None,
        help="Time limits in seconds for PyVRP solvers.",
    )
    parser.add_argument(
        "--highs-time-limit",
        type=_parse_optional_float,
        default=_UNSET,
        help="Time limit in seconds for HiGHS BPP MILP (or 'none' for unlimited). "
        "Defaults to 10.0 in quick mode and None in full mode.",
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
        help="Directory to write JSON, CSV, summary markdown, and plots.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate 2D time-vs-objective PNG charts in <output-dir>/plots/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    defaults = MODE_DEFAULTS[args.mode]

    patterns: list[int] = sorted(set(args.patterns))
    sizes: list[int] = args.sizes if args.sizes is not None else list(defaults["sizes"])
    seeds: list[int] = args.seeds if args.seeds is not None else list(defaults["seeds"])
    time_limits: list[float] = (
        args.time_limits if args.time_limits is not None else list(defaults["time_limits"])
    )
    if args.highs_time_limit is _UNSET:
        highs_time_limit: float | None = defaults["highs_time_limit"]
    else:
        highs_time_limit = args.highs_time_limit

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Starting benchmark: mode={args.mode}, patterns={patterns}, sizes={sizes}, "
        f"seeds={seeds}, time_limits={time_limits}, highs_time_limit={highs_time_limit}",
        flush=True,
    )

    t_wall_start = time.perf_counter()
    all_results: list[SolveResult] = []

    if 1 in patterns:
        all_results.extend(
            run_pattern1(sizes, seeds, time_limits, highs_time_limit, args.data_dir)
        )
    if 2 in patterns:
        all_results.extend(
            run_pattern2(sizes, seeds, time_limits, highs_time_limit, args.data_dir)
        )
    if 3 in patterns:
        all_results.extend(
            run_pattern3(sizes, seeds, time_limits, args.data_dir)
        )

    total_wall_sec = time.perf_counter() - t_wall_start

    metadata = {
        "mode": args.mode,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "patterns": patterns,
        "sizes": sizes,
        "seeds": seeds,
        "time_limits": time_limits,
        "highs_time_limit": highs_time_limit,
        "data_dir": str(args.data_dir),
        "total_wall_sec": round(total_wall_sec, 4),
        "num_runs": len(all_results),
    }

    json_path = output_dir / f"{args.mode}_results.json"
    csv_path = output_dir / f"{args.mode}_results.csv"
    md_path = output_dir / f"{args.mode}_summary.md"

    save_json(all_results, metadata, json_path)
    save_csv(all_results, csv_path)
    generate_summary_markdown(all_results, metadata, md_path)

    print(f"\nBenchmark finished in {total_wall_sec:.2f}s.", flush=True)
    print(f"  JSON:    {json_path}", flush=True)
    print(f"  CSV:     {csv_path}", flush=True)
    print(f"  Summary: {md_path}", flush=True)

    if args.plot:
        plots_dir = output_dir / "plots"
        plot_paths = generate_plots(all_results, patterns, plots_dir)
        for p in plot_paths:
            print(f"  Plot:    {p}", flush=True)


if __name__ == "__main__":
    main()
