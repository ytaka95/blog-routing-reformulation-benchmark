"""Pattern 1 solvers: Bin Packing reformulations (FFD heuristic and HiGHS MILP)."""

from __future__ import annotations

import math
import time
import highspy
import numpy as np

from src.data_format import Pattern1Instance, SolveResult, travel_time


def _round_trip_sizes(instance: Pattern1Instance) -> list[int]:
    """Compute round-trip duration for each customer."""
    return [2 * travel_time(instance.depot, c) for c in instance.customers]


def _run_ffd(sizes: list[int], capacity: int) -> tuple[list[list[int]], list[int]]:
    """Run First-Fit Decreasing (FFD) bin packing on item sizes.

    Returns (bins, bin_loads) where each bin is a list of 0-based customer indices.
    """
    order = sorted(range(len(sizes)), key=lambda idx: sizes[idx], reverse=True)
    bins: list[list[int]] = []
    bin_remaining: list[int] = []

    for idx in order:
        size = sizes[idx]
        for b_idx, rem in enumerate(bin_remaining):
            if rem >= size:
                bins[b_idx].append(idx)
                bin_remaining[b_idx] -= size
                break
        else:
            bins.append([idx])
            bin_remaining.append(capacity - size)

    bin_loads = [capacity - rem for rem in bin_remaining]
    return bins, bin_loads


def solve_pattern1_bpp_ffd(instance: Pattern1Instance) -> SolveResult:
    """Solve Pattern 1 via First-Fit Decreasing (FFD) bin packing."""
    t0 = time.perf_counter()
    n = len(instance.customers)
    sizes = _round_trip_sizes(instance)
    total_distance = sum(sizes)

    if n == 0:
        return SolveResult(
            pattern=1,
            algorithm="bpp_ffd",
            n=0,
            seed=instance.seed,
            time_limit=None,
            elapsed_sec=time.perf_counter() - t0,
            num_vehicles=0,
            total_distance=0,
            feasible=True,
            details={"bins": [], "bin_loads": []},
        )

    if any(size > instance.shift_limit for size in sizes):
        return SolveResult(
            pattern=1,
            algorithm="bpp_ffd",
            n=n,
            seed=instance.seed,
            time_limit=None,
            elapsed_sec=time.perf_counter() - t0,
            num_vehicles=0,
            total_distance=total_distance,
            feasible=False,
            details={"reason": "item_exceeds_shift_limit"},
        )

    bins, bin_loads = _run_ffd(sizes, instance.shift_limit)
    elapsed_sec = time.perf_counter() - t0

    return SolveResult(
        pattern=1,
        algorithm="bpp_ffd",
        n=n,
        seed=instance.seed,
        time_limit=None,
        elapsed_sec=elapsed_sec,
        num_vehicles=len(bins),
        total_distance=total_distance,
        feasible=True,
        details={
            "bins": bins,
            "bin_loads": bin_loads,
            "lower_bound": math.ceil(total_distance / instance.shift_limit),
        },
    )


def solve_pattern1_bpp_highs(
    instance: Pattern1Instance,
    time_limit: float | None = None,
    threads: int | None = None,
) -> SolveResult:
    """Solve Pattern 1 exactly via Bin Packing MILP using HiGHS (`highspy`).

    Uses the FFD bin count `U` as an upper bound on the number of bins
    (`U + n * U` binary variables) and symmetry-breaking constraints
    `y[j] >= y[j + 1]`.
    """
    t0 = time.perf_counter()
    n = len(instance.customers)
    sizes = _round_trip_sizes(instance)
    total_distance = sum(sizes)
    cap = instance.shift_limit

    if n == 0:
        return SolveResult(
            pattern=1,
            algorithm="bpp_highs",
            n=0,
            seed=instance.seed,
            time_limit=time_limit,
            elapsed_sec=time.perf_counter() - t0,
            num_vehicles=0,
            total_distance=0,
            feasible=True,
            details={"status": "Optimal", "mip_gap": 0.0, "bins": [], "bin_loads": []},
        )

    if any(size > cap for size in sizes):
        return SolveResult(
            pattern=1,
            algorithm="bpp_highs",
            n=n,
            seed=instance.seed,
            time_limit=time_limit,
            elapsed_sec=time.perf_counter() - t0,
            num_vehicles=0,
            total_distance=total_distance,
            feasible=False,
            details={"status": "Infeasible", "reason": "item_exceeds_shift_limit"},
        )

    ffd_bins, ffd_loads = _run_ffd(sizes, cap)
    upper_bins = len(ffd_bins)
    lower_bound = math.ceil(total_distance / cap)

    if upper_bins == lower_bound:
        return SolveResult(
            pattern=1,
            algorithm="bpp_highs",
            n=n,
            seed=instance.seed,
            time_limit=time_limit,
            elapsed_sec=time.perf_counter() - t0,
            num_vehicles=upper_bins,
            total_distance=total_distance,
            feasible=True,
            details={
                "status": "Optimal (FFD == LB)",
                "mip_gap": 0.0,
                "mip_dual_bound": float(lower_bound),
                "ffd_upper_bound": upper_bins,
                "lower_bound": lower_bound,
                "used_ffd_shortcut": True,
                "used_ffd_fallback": False,
                "bins": ffd_bins,
                "bin_loads": ffd_loads,
            },
        )

    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    if time_limit is not None:
        highs.setOptionValue("time_limit", float(time_limit))
    if threads is not None:
        highs.setOptionValue("threads", int(threads))

    # Variables:
    #   y[j]    for j in 0..U-1        -> col j
    #   x[i, j] for i in 0..n-1, j in 0..U-1 -> col U + i * U + j
    num_cols = upper_bins + n * upper_bins
    costs = np.zeros(num_cols, dtype=np.float64)
    costs[:upper_bins] = 1.0
    col_lower = np.zeros(num_cols, dtype=np.float64)
    # With symmetry breaking y[j] >= y[j+1], the first `lower_bound` bins must be used.
    col_lower[:lower_bound] = 1.0
    col_upper = np.ones(num_cols, dtype=np.float64)
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_f64 = np.empty(0, dtype=np.float64)

    highs.addCols(
        num_cols,
        costs,
        col_lower,
        col_upper,
        0,
        empty_i32,
        empty_i32,
        empty_f64,
    )
    highs.changeColsIntegrality(
        num_cols,
        np.arange(num_cols, dtype=np.int32),
        np.full(num_cols, highspy.HighsVarType.kInteger, dtype=np.uint8),
    )

    # Constraints in CSR format:
    #   1. Assignment: sum_j x[i, j] == 1                 (n rows)
    #   2. Capacity:   sum_i s_i * x[i, j] - cap * y[j] <= 0  (U rows)
    #   3. Symmetry:   y[j + 1] - y[j] <= 0               (max(U - 1, 0) rows)
    num_sym = max(upper_bins - 1, 0)
    num_rows = n + upper_bins + num_sym
    row_lower = np.empty(num_rows, dtype=np.float64)
    row_upper = np.empty(num_rows, dtype=np.float64)

    row_lower[:n] = 1.0
    row_upper[:n] = 1.0
    row_lower[n:] = -highspy.kHighsInf
    row_upper[n:] = 0.0

    nnz_assign = n * upper_bins
    nnz_cap = upper_bins * (n + 1)
    nnz_sym = 2 * num_sym
    total_nnz = nnz_assign + nnz_cap + nnz_sym

    starts = np.empty(num_rows, dtype=np.int32)
    indices = np.empty(total_nnz, dtype=np.int32)
    values = np.empty(total_nnz, dtype=np.float64)

    # 1. Assignment rows
    starts[:n] = np.arange(n, dtype=np.int32) * upper_bins
    indices[:nnz_assign] = np.arange(
        upper_bins, upper_bins + n * upper_bins, dtype=np.int32
    )
    values[:nnz_assign] = 1.0

    # 2. Capacity rows
    offset = nnz_assign
    sizes_arr = np.asarray(sizes, dtype=np.float64)
    item_grid = np.arange(n, dtype=np.int32)
    for j in range(upper_bins):
        starts[n + j] = offset
        indices[offset] = j
        values[offset] = -float(cap)
        indices[offset + 1 : offset + 1 + n] = upper_bins + item_grid * upper_bins + j
        values[offset + 1 : offset + 1 + n] = sizes_arr
        offset += n + 1

    # 3. Symmetry-breaking rows: y[j + 1] - y[j] <= 0
    for j in range(num_sym):
        starts[n + upper_bins + j] = offset
        indices[offset] = j
        values[offset] = -1.0
        indices[offset + 1] = j + 1
        values[offset + 1] = 1.0
        offset += 2

    highs.addRows(num_rows, row_lower, row_upper, total_nnz, starts, indices, values)
    build_sec = time.perf_counter() - t0

    t_solve_start = time.perf_counter()
    highs.run()
    solve_sec = time.perf_counter() - t_solve_start

    model_status = highs.getModelStatus()
    status_str = highs.modelStatusToString(model_status)
    info = highs.getInfo()
    sol = highs.getSolution()

    bins: list[list[int]] = []
    bin_loads: list[int] = []
    feasible = False
    num_vehicles = 0
    used_ffd_fallback = False

    if sol.value_valid and len(sol.col_value) == num_cols:
        col_val = np.asarray(sol.col_value, dtype=np.float64)
        x_mat = col_val[upper_bins:].reshape(n, upper_bins)
        assigned_bins = np.argmax(x_mat, axis=1)
        assigned_vals = x_mat[np.arange(n), assigned_bins]

        if np.all(assigned_vals > 0.5):
            raw_bins: list[list[int]] = [[] for _ in range(upper_bins)]
            for item_idx, b_idx in enumerate(assigned_bins.tolist()):
                raw_bins[b_idx].append(item_idx)
            bins = [b for b in raw_bins if b]
            bin_loads = [sum(sizes[i] for i in b) for b in bins]
            if all(load <= cap for load in bin_loads):
                feasible = True
                num_vehicles = len(bins)

    if not feasible:
        bins = ffd_bins
        bin_loads = ffd_loads
        num_vehicles = upper_bins
        feasible = True
        used_ffd_fallback = True

    raw_mip_gap = float(info.mip_gap)
    mip_gap = raw_mip_gap if math.isfinite(raw_mip_gap) else None
    raw_dual_bound = float(info.mip_dual_bound)
    mip_dual_bound = raw_dual_bound if math.isfinite(raw_dual_bound) else None
    elapsed_sec = time.perf_counter() - t0

    return SolveResult(
        pattern=1,
        algorithm="bpp_highs",
        n=n,
        seed=instance.seed,
        time_limit=time_limit,
        elapsed_sec=elapsed_sec,
        num_vehicles=num_vehicles,
        total_distance=total_distance,
        feasible=feasible,
        details={
            "status": status_str,
            "build_sec": build_sec,
            "solve_sec": solve_sec,
            "mip_gap": mip_gap,
            "mip_dual_bound": mip_dual_bound,
            "ffd_upper_bound": upper_bins,
            "lower_bound": lower_bound,
            "used_ffd_shortcut": False,
            "used_ffd_fallback": used_ffd_fallback,
            "bins": bins,
            "bin_loads": bin_loads,
        },
    )
