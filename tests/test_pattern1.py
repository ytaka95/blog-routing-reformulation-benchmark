"""Unit tests for Pattern 1 solvers (VRP, BPP-FFD, BPP-HiGHS)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_format import Pattern1Instance, SolveResult, data_path, load_pattern1, travel_time
from src.pattern1_bpp import solve_pattern1_bpp_ffd, solve_pattern1_bpp_highs
from src.pattern1_vrp import solve_pattern1_vrp


def _expected_total_distance(instance: Pattern1Instance) -> int:
    return sum(2 * travel_time(instance.depot, c) for c in instance.customers)


def _assert_valid_pattern1_solution(
    instance: Pattern1Instance,
    result: SolveResult,
    groups_key: str,
) -> None:
    """Verify full feasibility of a Pattern 1 solution."""
    n = len(instance.customers)
    assert result.pattern == 1
    assert result.n == n
    assert result.seed == instance.seed
    assert result.feasible is True
    assert result.elapsed_sec >= 0.0
    assert result.total_distance == _expected_total_distance(instance)

    groups: list[list[int]] = result.details[groups_key]
    assert len(groups) == result.num_vehicles

    seen: list[int] = []
    for vehicle_customers in groups:
        assert len(vehicle_customers) > 0
        duration = sum(
            2 * travel_time(instance.depot, instance.customers[idx])
            for idx in vehicle_customers
        )
        assert duration <= instance.shift_limit
        seen.extend(vehicle_customers)

    assert sorted(seen) == list(range(n))

    if result.algorithm == "vrp":
        route_durations: list[int] = result.details["route_durations"]
        route_schedules: list[list[tuple[str, int]]] = result.details["route_schedules"]
        assert len(route_durations) == len(route_schedules) == result.num_vehicles
        assert sum(route_durations) == result.total_distance

        sched_seen: list[int] = []
        for sched, reported_dur in zip(route_schedules, route_durations):
            assert len(sched) >= 3
            assert sched[0] == ("depot", 0)
            assert sched[-1] == ("depot", 0)

            # Verify 1-customer-per-trip (unit capacity) and recompute travel_time step-by-step.
            clients_in_current_trip = 0
            coords = []
            for kind, idx in sched:
                if kind == "depot":
                    assert idx == 0
                    clients_in_current_trip = 0
                    coords.append(instance.depot)
                elif kind == "client":
                    clients_in_current_trip += 1
                    assert clients_in_current_trip <= 1, (
                        f"Capacity-1 violation: >1 clients in a single trip ({sched})"
                    )
                    sched_seen.append(idx)
                    coords.append(instance.customers[idx])
                else:
                    raise AssertionError(f"Unexpected activity kind: {kind}")

            manual_dur = sum(travel_time(a, b) for a, b in zip(coords, coords[1:]))
            assert manual_dur == reported_dur
            assert manual_dur <= instance.shift_limit

        assert sorted(sched_seen) == list(range(n))


def test_pattern1_synthetic_exact_and_consistency() -> None:
    """Synthetic instance where optimal=2 bins, FFD=3 bins."""
    # One-way distances: [50, 40, 35, 35, 25, 15] -> round trips: [100, 80, 70, 70, 50, 30]
    # Sum = 400 with shift_limit = 200:
    #   Optimal: [100, 70, 30] and [80, 70, 50] -> 2 vehicles
    #   FFD:     [100, 80], [70, 70, 50], [30]  -> 3 vehicles
    instance = Pattern1Instance(
        depot=(0.0, 0.0),
        customers=[
            (50.0, 0.0),
            (0.0, 40.0),
            (-35.0, 0.0),
            (0.0, -35.0),
            (25.0, 0.0),
            (0.0, 15.0),
        ],
        shift_limit=200,
        seed=42,
    )

    res_ffd = solve_pattern1_bpp_ffd(instance)
    res_highs = solve_pattern1_bpp_highs(instance, time_limit=5.0)
    res_vrp = solve_pattern1_vrp(instance, time_limit=1.0, seed=0)

    _assert_valid_pattern1_solution(instance, res_ffd, "bins")
    _assert_valid_pattern1_solution(instance, res_highs, "bins")
    _assert_valid_pattern1_solution(instance, res_vrp, "routes")

    assert res_ffd.num_vehicles == 3
    assert res_highs.num_vehicles == 2
    assert res_highs.details["status"] == "Optimal"
    assert res_vrp.num_vehicles == 2
    assert res_vrp.total_distance == res_ffd.total_distance == res_highs.total_distance == 400


def test_pattern1_benchmark_n125_seed0() -> None:
    """Verify all three solvers on data/pattern1_n125_seed0.json."""
    path = data_path(1, 125, 0)
    assert path.exists(), f"Missing benchmark file: {path}"
    instance = load_pattern1(path)

    res_ffd = solve_pattern1_bpp_ffd(instance)
    res_highs = solve_pattern1_bpp_highs(instance, time_limit=5.0)
    res_vrp = solve_pattern1_vrp(instance, time_limit=1.0, seed=0)

    _assert_valid_pattern1_solution(instance, res_ffd, "bins")
    _assert_valid_pattern1_solution(instance, res_highs, "bins")
    _assert_valid_pattern1_solution(instance, res_vrp, "routes")

    assert res_vrp.total_distance == res_ffd.total_distance == res_highs.total_distance
    assert res_highs.num_vehicles <= res_ffd.num_vehicles
    assert res_highs.num_vehicles <= res_vrp.num_vehicles
    for res in (res_ffd, res_highs, res_vrp):
        json.dumps(res.to_dict(), allow_nan=False)


def test_pattern1_highs_timeout_fallback_and_finite_json() -> None:
    """Verify HiGHS falls back to FFD and emits finite JSON fields on tight time limit."""
    path = data_path(1, 1000, 0)
    assert path.exists(), f"Missing benchmark file: {path}"
    instance = load_pattern1(path)

    res = solve_pattern1_bpp_highs(instance, time_limit=0.5)
    _assert_valid_pattern1_solution(instance, res, "bins")
    assert res.num_vehicles <= res.details["ffd_upper_bound"]
    json.dumps(res.to_dict(), allow_nan=False)


def test_pattern1_edge_cases() -> None:
    """Verify empty and infeasible instances are handled cleanly."""
    empty = Pattern1Instance(depot=(0.0, 0.0), customers=[], shift_limit=480, seed=0)
    for res in (
        solve_pattern1_bpp_ffd(empty),
        solve_pattern1_bpp_highs(empty, time_limit=1.0),
        solve_pattern1_vrp(empty, time_limit=0.2, seed=0),
    ):
        assert res.feasible is True
        assert res.num_vehicles == 0
        assert res.total_distance == 0

    infeasible = Pattern1Instance(
        depot=(0.0, 0.0),
        customers=[(300.0, 0.0)],  # round trip = 600 > 480
        shift_limit=480,
        seed=0,
    )
    assert solve_pattern1_bpp_ffd(infeasible).feasible is False
    assert solve_pattern1_bpp_highs(infeasible, time_limit=1.0).feasible is False
    assert solve_pattern1_vrp(infeasible, time_limit=0.2, seed=0).feasible is False


def test_pattern1_vrp_unit_capacity_opposite_points() -> None:
    """Verify VRP enforces 1-customer-per-trip even when chaining has identical distance."""
    # (10, 0) and (-10, 0): 0 -> A -> B -> 0 has distance 10+20+10 = 40,
    # identical to two separate round trips 2*10 + 2*10 = 40.
    # Schedule verification must confirm a depot reload occurs between the two clients.
    instance = Pattern1Instance(
        depot=(0.0, 0.0),
        customers=[(10.0, 0.0), (-10.0, 0.0)],
        shift_limit=100,
        seed=0,
    )
    res_vrp = solve_pattern1_vrp(instance, time_limit=0.5, seed=0)
    _assert_valid_pattern1_solution(instance, res_vrp, "routes")
    assert res_vrp.num_vehicles == 1
    assert res_vrp.total_distance == 40
