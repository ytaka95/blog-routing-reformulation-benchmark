"""Pattern 2 (Matching + Bin Packing) solvers using SciPy, custom FFD, and HiGHS MILP."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import highspy
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.data_format import Pattern2Instance, SolveResult


@dataclass(frozen=True)
class Trip:
    """A single-vehicle trip starting and ending at the depot."""

    delivery_idx: int | None
    pickup_idx: int | None
    duration: int

    def to_dict(self) -> dict[str, int | None]:
        return {
            "delivery_idx": self.delivery_idx,
            "pickup_idx": self.pickup_idx,
            "duration": self.duration,
        }


def _match_deliveries_and_pickups(
    instance: Pattern2Instance,
) -> tuple[list[Trip], float]:
    """Stage 1: Match deliveries with pickups to minimize total trip duration.

    Returns (trips, matching_sec).
    """
    t0 = time.perf_counter()

    n_del = len(instance.deliveries)
    n_pick = len(instance.pickups)
    depot = np.asarray(instance.depot, dtype=np.float64)

    if n_del == 0 and n_pick == 0:
        return [], time.perf_counter() - t0

    d_to_depot = np.empty(n_del, dtype=np.int64)
    if n_del > 0:
        d_coords = np.asarray(instance.deliveries, dtype=np.float64)
        d_diff = d_coords - depot
        d_to_depot = np.ceil(np.hypot(d_diff[:, 0], d_diff[:, 1])).astype(np.int64)

    p_to_depot = np.empty(n_pick, dtype=np.int64)
    if n_pick > 0:
        p_coords = np.asarray(instance.pickups, dtype=np.float64)
        p_diff = p_coords - depot
        p_to_depot = np.ceil(np.hypot(p_diff[:, 0], p_diff[:, 1])).astype(np.int64)

    trips: list[Trip] = []

    if n_del == 0:
        for j in range(n_pick):
            trips.append(Trip(delivery_idx=None, pickup_idx=j, duration=int(2 * p_to_depot[j])))
        return trips, time.perf_counter() - t0

    if n_pick == 0:
        for i in range(n_del):
            trips.append(Trip(delivery_idx=i, pickup_idx=None, duration=int(2 * d_to_depot[i])))
        return trips, time.perf_counter() - t0

    # Pairwise delivery -> pickup travel times
    dp_diff = d_coords[:, None, :] - p_coords[None, :, :]
    d_to_p = np.ceil(np.hypot(dp_diff[:, :, 0], dp_diff[:, :, 1])).astype(np.int64)

    # Combined trip duration: depot -> d -> p -> depot
    combined = d_to_depot[:, None] + d_to_p + p_to_depot[None, :]
    separate = 2 * d_to_depot[:, None] + 2 * p_to_depot[None, :]

    # Incremental cost (negative savings) of pairing (i, j) vs two separate round trips.
    # Using incremental cost ensures rectangular assignments (n_del != n_pick) also
    # minimize exact total duration across matched + unmatched trips.
    # Pairs exceeding shift_limit or strictly worse than separate trips get cost 0
    # (equivalent to splitting them into two separate round trips).
    valid_pair = (combined <= instance.shift_limit) & (d_to_p <= d_to_depot[:, None] + p_to_depot[None, :])
    cost = np.where(valid_pair, combined - separate, 0)

    row_ind, col_ind = linear_sum_assignment(cost)

    matched_rows: set[int] = set()
    matched_cols: set[int] = set()

    for i_np, j_np in zip(row_ind, col_ind):
        i = int(i_np)
        j = int(j_np)
        matched_rows.add(i)
        matched_cols.add(j)

        comb_dur = int(combined[i, j])
        if comb_dur <= instance.shift_limit and int(d_to_p[i, j]) <= int(d_to_depot[i] + p_to_depot[j]):
            trips.append(Trip(delivery_idx=i, pickup_idx=j, duration=comb_dur))
        else:
            trips.append(Trip(delivery_idx=i, pickup_idx=None, duration=int(2 * d_to_depot[i])))
            trips.append(Trip(delivery_idx=None, pickup_idx=j, duration=int(2 * p_to_depot[j])))

    for i in range(n_del):
        if i not in matched_rows:
            trips.append(Trip(delivery_idx=i, pickup_idx=None, duration=int(2 * d_to_depot[i])))

    for j in range(n_pick):
        if j not in matched_cols:
            trips.append(Trip(delivery_idx=None, pickup_idx=j, duration=int(2 * p_to_depot[j])))

    return trips, time.perf_counter() - t0


def _bin_packing_ffd(
    trip_durations: list[int],
    capacity: int,
) -> tuple[list[list[int]], list[int], bool]:
    """First-Fit Decreasing (FFD) bin packing.

    Returns (bins_trip_indices, bin_loads, feasible).
    """
    if not trip_durations:
        return [], [], True

    if any(d > capacity for d in trip_durations):
        return [], [], False

    order = sorted(range(len(trip_durations)), key=lambda idx: trip_durations[idx], reverse=True)
    bins: list[list[int]] = []
    loads: list[int] = []

    for idx in order:
        dur = trip_durations[idx]
        placed = False
        for b_idx, load in enumerate(loads):
            if load + dur <= capacity:
                bins[b_idx].append(idx)
                loads[b_idx] = load + dur
                placed = True
                break
        if not placed:
            bins.append([idx])
            loads.append(dur)

    return bins, loads, True


def _bin_packing_highs(
    trip_durations: list[int],
    capacity: int,
    time_limit: float | None = None,
    threads: int | None = None,
) -> tuple[list[list[int]], list[int], bool, dict[str, Any]]:
    """Exact Bin Packing MILP using HiGHS with FFD upper bound and symmetry breaking."""
    m = len(trip_durations)
    if m == 0:
        return [], [], True, {"status": "Optimal", "mip_gap": 0.0, "ffd_upper_bound": 0}

    if any(d > capacity for d in trip_durations):
        return [], [], False, {"status": "Infeasible", "mip_gap": None, "ffd_upper_bound": 0}

    ffd_bins, ffd_loads, _ = _bin_packing_ffd(trip_durations, capacity)
    upper_bound = len(ffd_bins)
    lower_bound = math.ceil(sum(trip_durations) / capacity)

    if upper_bound == lower_bound:
        return ffd_bins, ffd_loads, True, {
            "status": "Optimal (FFD == LB)",
            "mip_gap": 0.0,
            "ffd_upper_bound": upper_bound,
            "lower_bound": lower_bound,
            "used_ffd_shortcut": True,
        }

    # Sort items descending for stronger symmetry breaking (item 0 -> bin 0)
    order = sorted(range(m), key=lambda idx: trip_durations[idx], reverse=True)
    weights = [trip_durations[idx] for idx in order]

    num_x = m * upper_bound
    num_vars = num_x + upper_bound

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    if time_limit is not None:
        h.setOptionValue("time_limit", float(time_limit))
    if threads is not None:
        h.setOptionValue("threads", int(threads))

    # Build variable bounds, objective, and integrality
    col_cost = np.zeros(num_vars, dtype=np.float64)
    col_cost[num_x:] = 1.0  # minimize sum(y_j)

    col_lower = np.zeros(num_vars, dtype=np.float64)
    col_upper = np.ones(num_vars, dtype=np.float64)

    # Fix first lower_bound bins to be used (valid under symmetry breaking y[j] >= y[j+1])
    for j in range(lower_bound):
        col_lower[num_x + j] = 1.0

    # Fix largest item (sorted index 0) to bin 0
    col_lower[0] = 1.0
    for j in range(1, upper_bound):
        col_upper[j] = 0.0

    h.addCols(
        num_vars,
        col_cost,
        col_lower,
        col_upper,
        0,
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
    )

    integrality = np.full(num_vars, highspy.HighsVarType.kInteger)
    h.changeColsIntegrality(num_vars, np.arange(num_vars, dtype=np.int32), integrality)

    # Build all rows in CSR format:
    # 1. Assignment: m rows, sum_j x[i, j] == 1
    # 2. Capacity: U rows, sum_i w[i] * x[i, j] - C * y[j] <= 0
    # 3. Symmetry breaking: U - 1 rows, y[j+1] - y[j] <= 0
    num_sym = max(0, upper_bound - 1)
    num_rows = m + upper_bound + num_sym

    inf = highspy.kHighsInf
    row_lower = np.empty(num_rows, dtype=np.float64)
    row_upper = np.empty(num_rows, dtype=np.float64)

    row_starts = np.empty(num_rows + 1, dtype=np.int32)
    nnz = m * upper_bound + upper_bound * (m + 1) + 2 * num_sym
    row_indices = np.empty(nnz, dtype=np.int32)
    row_values = np.empty(nnz, dtype=np.float64)

    pos = 0
    r = 0

    # 1. Assignment constraints
    for i in range(m):
        row_starts[r] = pos
        row_lower[r] = 1.0
        row_upper[r] = 1.0
        base = i * upper_bound
        row_indices[pos : pos + upper_bound] = np.arange(base, base + upper_bound, dtype=np.int32)
        row_values[pos : pos + upper_bound] = 1.0
        pos += upper_bound
        r += 1

    # 2. Capacity constraints
    item_offsets = np.arange(m, dtype=np.int32) * upper_bound
    weights_arr = np.asarray(weights, dtype=np.float64)
    for j in range(upper_bound):
        row_starts[r] = pos
        row_lower[r] = -inf
        row_upper[r] = 0.0
        row_indices[pos : pos + m] = item_offsets + j
        row_values[pos : pos + m] = weights_arr
        row_indices[pos + m] = num_x + j
        row_values[pos + m] = -float(capacity)
        pos += m + 1
        r += 1

    # 3. Symmetry breaking: y[j+1] - y[j] <= 0
    for j in range(num_sym):
        row_starts[r] = pos
        row_lower[r] = -inf
        row_upper[r] = 0.0
        row_indices[pos] = num_x + j
        row_values[pos] = -1.0
        row_indices[pos + 1] = num_x + j + 1
        row_values[pos + 1] = 1.0
        pos += 2
        r += 1

    row_starts[num_rows] = pos

    h.addRows(
        num_rows,
        row_lower,
        row_upper,
        nnz,
        row_starts[:-1],
        row_indices,
        row_values,
    )

    t_solve_start = time.perf_counter()
    h.run()
    solve_sec = time.perf_counter() - t_solve_start

    model_status = h.getModelStatus()
    info = h.getInfo()
    has_primal = info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible

    highs_details: dict[str, Any] = {
        "status": str(model_status),
        "solve_sec": solve_sec,
        "mip_gap": float(info.mip_gap) if math.isfinite(info.mip_gap) else None,
        "ffd_upper_bound": upper_bound,
        "lower_bound": lower_bound,
        "used_ffd_shortcut": False,
        "used_ffd_fallback": False,
    }

    if not has_primal:
        highs_details["used_ffd_fallback"] = True
        return ffd_bins, ffd_loads, True, highs_details

    sol_vals = h.getSolution().col_value
    bins_map: dict[int, list[int]] = {}
    loads_map: dict[int, int] = {}

    for i in range(m):
        orig_idx = order[i]
        dur = trip_durations[orig_idx]
        assigned_bin = max(range(upper_bound), key=lambda j: sol_vals[i * upper_bound + j])
        bins_map.setdefault(assigned_bin, []).append(orig_idx)
        loads_map[assigned_bin] = loads_map.get(assigned_bin, 0) + dur

    used_bin_keys = sorted(bins_map.keys())
    bins = [bins_map[k] for k in used_bin_keys]
    loads = [loads_map[k] for k in used_bin_keys]
    feasible = all(load <= capacity for load in loads) and sum(len(b) for b in bins) == m

    return bins, loads, feasible, highs_details


def _build_result(
    instance: Pattern2Instance,
    algorithm: str,
    time_limit: float | None,
    trips: list[Trip],
    matching_sec: float,
    bpp_sec: float,
    bins: list[list[int]],
    bin_loads: list[int],
    feasible: bool,
    extra_details: dict[str, Any] | None = None,
) -> SolveResult:
    num_combined = sum(1 for t in trips if t.delivery_idx is not None and t.pickup_idx is not None)
    num_single = len(trips) - num_combined
    total_distance = sum(t.duration for t in trips)

    details: dict[str, Any] = {
        "matching_sec": matching_sec,
        "bpp_sec": bpp_sec,
        "num_trips": len(trips),
        "num_combined_trips": num_combined,
        "num_single_trips": num_single,
        "trips": [t.to_dict() for t in trips],
        "bin_trip_indices": bins,
        "bin_loads": bin_loads,
    }
    if extra_details:
        details.update(extra_details)

    return SolveResult(
        pattern=2,
        algorithm=algorithm,
        n=len(instance.deliveries) + len(instance.pickups),
        seed=instance.seed,
        time_limit=time_limit,
        elapsed_sec=matching_sec + bpp_sec,
        num_vehicles=len(bins),
        total_distance=total_distance,
        feasible=feasible,
        details=details,
    )


def solve_pattern2_match_bpp_ffd(instance: Pattern2Instance) -> SolveResult:
    """Solve Pattern 2 via SciPy linear_sum_assignment matching + custom FFD bin packing."""
    trips, matching_sec = _match_deliveries_and_pickups(instance)

    t_bpp = time.perf_counter()
    trip_durations = [t.duration for t in trips]
    bins, bin_loads, feasible = _bin_packing_ffd(trip_durations, instance.shift_limit)
    bpp_sec = time.perf_counter() - t_bpp

    return _build_result(
        instance=instance,
        algorithm="match_bpp_ffd",
        time_limit=None,
        trips=trips,
        matching_sec=matching_sec,
        bpp_sec=bpp_sec,
        bins=bins,
        bin_loads=bin_loads,
        feasible=feasible,
    )


def solve_pattern2_match_bpp_highs(
    instance: Pattern2Instance,
    time_limit: float | None = None,
    threads: int | None = None,
) -> SolveResult:
    """Solve Pattern 2 via SciPy linear_sum_assignment matching + HiGHS MILP bin packing."""
    trips, matching_sec = _match_deliveries_and_pickups(instance)

    t_bpp = time.perf_counter()
    trip_durations = [t.duration for t in trips]
    bins, bin_loads, feasible, highs_details = _bin_packing_highs(
        trip_durations,
        instance.shift_limit,
        time_limit=time_limit,
        threads=threads,
    )
    bpp_sec = time.perf_counter() - t_bpp

    return _build_result(
        instance=instance,
        algorithm="match_bpp_highs",
        time_limit=time_limit,
        trips=trips,
        matching_sec=matching_sec,
        bpp_sec=bpp_sec,
        bins=bins,
        bin_loads=bin_loads,
        feasible=feasible,
        extra_details=highs_details,
    )
