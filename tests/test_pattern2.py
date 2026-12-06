"""Unit tests for Pattern 2 solvers (PyVRP PDP and SciPy Matching + FFD/HiGHS BPP)."""

from __future__ import annotations

import pytest

from src.data_format import Pattern2Instance, data_path, load_pattern2, travel_time
from src.pattern2_match_bpp import (
    solve_pattern2_match_bpp_ffd,
    solve_pattern2_match_bpp_highs,
)
from src.pattern2_pdp import solve_pattern2_pdp


def _assert_valid_match_bpp_solution(instance: Pattern2Instance, result) -> None:
    """Verify full coverage and shift_limit feasibility of a Matching + BPP SolveResult."""
    assert result.feasible is True
    assert result.pattern == 2
    assert result.n == len(instance.deliveries) + len(instance.pickups)
    assert result.elapsed_sec >= 0.0
    assert "matching_sec" in result.details
    assert "bpp_sec" in result.details
    assert result.elapsed_sec == pytest.approx(
        result.details["matching_sec"] + result.details["bpp_sec"]
    )

    trips = result.details["trips"]
    bin_trip_indices = result.details["bin_trip_indices"]
    bin_loads = result.details["bin_loads"]

    assert result.num_vehicles == len(bin_trip_indices) == len(bin_loads)

    # Check every trip duration matches geometry and <= shift_limit
    total_dist = 0
    seen_deliveries: list[int] = []
    seen_pickups: list[int] = []
    for trip in trips:
        d_idx = trip["delivery_idx"]
        p_idx = trip["pickup_idx"]
        dur = trip["duration"]
        assert dur <= instance.shift_limit

        if d_idx is not None and p_idx is not None:
            expected = (
                travel_time(instance.depot, instance.deliveries[d_idx])
                + travel_time(instance.deliveries[d_idx], instance.pickups[p_idx])
                + travel_time(instance.pickups[p_idx], instance.depot)
            )
            seen_deliveries.append(d_idx)
            seen_pickups.append(p_idx)
        elif d_idx is not None:
            expected = 2 * travel_time(instance.depot, instance.deliveries[d_idx])
            seen_deliveries.append(d_idx)
        else:
            assert p_idx is not None
            expected = 2 * travel_time(instance.pickups[p_idx], instance.depot)
            seen_pickups.append(p_idx)

        assert dur == expected
        total_dist += dur

    assert result.total_distance == total_dist
    assert sorted(seen_deliveries) == list(range(len(instance.deliveries)))
    assert sorted(seen_pickups) == list(range(len(instance.pickups)))

    # Check every trip is assigned to exactly one bin and each bin respects shift_limit
    assigned_trips: list[int] = []
    for b_trips, b_load in zip(bin_trip_indices, bin_loads):
        computed_load = sum(trips[t_idx]["duration"] for t_idx in b_trips)
        assert computed_load == b_load
        assert b_load <= instance.shift_limit
        assigned_trips.extend(b_trips)

    assert sorted(assigned_trips) == list(range(len(trips)))


def _assert_valid_pdp_solution(instance: Pattern2Instance, result) -> None:
    """Verify full coverage, unit-capacity PDP order, geometry, and shift_limit of a PyVRP PDP SolveResult."""
    assert result.feasible is True
    assert result.pattern == 2
    n_deliveries = len(instance.deliveries)
    n_pickups = len(instance.pickups)
    n = n_deliveries + n_pickups
    assert result.n == n
    assert result.elapsed_sec >= 0.0

    route_durations = result.details["route_durations"]
    route_shipments = result.details["route_shipments"]
    route_schedules = result.details["route_schedules"]

    assert result.num_vehicles == len(route_durations) == len(route_shipments) == len(route_schedules)
    assert all(d <= instance.shift_limit for d in route_durations)
    assert sum(route_durations) == result.total_distance

    all_served = [s for route in route_shipments for s in route]
    assert sorted(all_served) == list(range(n))

    globally_picked: set[int] = set()
    globally_delivered: set[int] = set()
    total_manual_dist = 0

    for sched, reported_dur, reported_shipments in zip(
        route_schedules, route_durations, route_shipments
    ):
        assert len(sched) >= 2
        assert sched[0] == ("depot", 0)
        assert sched[-1] == ("depot", 0)

        load = 0
        route_picked: set[int] = set()
        route_delivered: set[int] = set()
        coords = []

        for kind, idx in sched:
            if kind == "depot":
                assert idx == 0
                coords.append(instance.depot)
            elif kind == "pickup":
                assert 0 <= idx < n
                assert idx not in globally_picked, f"Shipment {idx} picked up more than once"
                assert idx not in route_delivered, f"Shipment {idx} picked up after delivery"
                load += 1
                assert load <= 1, f"Capacity-1 violation (load={load}) in schedule: {sched}"
                route_picked.add(idx)
                globally_picked.add(idx)
                if idx < n_deliveries:
                    coords.append(instance.depot)
                else:
                    coords.append(instance.pickups[idx - n_deliveries])
            elif kind == "delivery":
                assert 0 <= idx < n
                assert idx in route_picked, f"Shipment {idx} delivered before pickup on same route"
                assert idx not in globally_delivered, f"Shipment {idx} delivered more than once"
                load -= 1
                assert load >= 0
                route_delivered.add(idx)
                globally_delivered.add(idx)
                if idx < n_deliveries:
                    coords.append(instance.deliveries[idx])
                else:
                    coords.append(instance.depot)
            else:
                raise AssertionError(f"Unexpected activity kind: {kind}")

        assert load == 0
        assert route_picked == route_delivered
        assert sorted(route_picked) == reported_shipments

        manual_dur = sum(travel_time(a, b) for a, b in zip(coords, coords[1:]))
        assert manual_dur == reported_dur
        assert manual_dur <= instance.shift_limit
        total_manual_dist += manual_dur

    assert globally_picked == set(range(n))
    assert globally_delivered == set(range(n))
    assert total_manual_dist == result.total_distance


def test_pdp_single_vehicle_multiple_shipments() -> None:
    """Verify PyVRP PDP serves multiple deliveries & pickups on 1 vehicle without reload_depots."""
    instance = Pattern2Instance(
        depot=(0.0, 0.0),
        deliveries=[(10.0, 0.0), (0.0, 10.0), (-10.0, 0.0)],
        pickups=[(10.0, 1.0), (1.0, 10.0), (-10.0, 1.0)],
        shift_limit=480,
        seed=0,
    )

    res_pdp = solve_pattern2_pdp(instance, time_limit=1.0, seed=0)
    _assert_valid_pdp_solution(instance, res_pdp)

    # All 6 shipments (3 deliveries + 3 pickups) easily fit in 1 vehicle (~66 min <= 480 min)
    assert res_pdp.num_vehicles == 1
    assert len(res_pdp.details["route_shipments"][0]) == 6

    res_ffd = solve_pattern2_match_bpp_ffd(instance)
    res_highs = solve_pattern2_match_bpp_highs(instance, time_limit=5.0)
    _assert_valid_match_bpp_solution(instance, res_ffd)
    _assert_valid_match_bpp_solution(instance, res_highs)
    assert res_ffd.num_vehicles == 1
    assert res_highs.num_vehicles == 1
    assert res_pdp.total_distance == res_ffd.total_distance == res_highs.total_distance


def test_match_bpp_rectangular_unmatched() -> None:
    """Verify rectangular case (len(deliveries) != len(pickups)) handles unmatched orders cleanly."""
    instance = Pattern2Instance(
        depot=(0.0, 0.0),
        deliveries=[(30.0, 0.0), (0.0, 40.0), (50.0, 0.0)],
        pickups=[(50.0, 1.0)],
        shift_limit=480,
        seed=0,
    )

    res_ffd = solve_pattern2_match_bpp_ffd(instance)
    res_highs = solve_pattern2_match_bpp_highs(instance, time_limit=5.0)
    _assert_valid_match_bpp_solution(instance, res_ffd)
    _assert_valid_match_bpp_solution(instance, res_highs)

    # Delivery 2 at (50, 0) should be paired with Pickup 0 at (50, 1) (saves 99 min!)
    # Unmatched deliveries 0 and 1 become round trips of 60 and 80 min.
    assert res_ffd.details["num_combined_trips"] == 1
    assert res_ffd.details["num_single_trips"] == 2
    expected_total = (50 + 1 + 51) + 60 + 80
    assert res_ffd.total_distance == expected_total
    assert res_highs.total_distance == expected_total


def test_match_bpp_splits_infeasible_pair() -> None:
    """Verify matched pairs exceeding shift_limit are split into two feasible round trips."""
    # Delivery at (40, 0) -> round trip = 80 <= 100
    # Pickup at (-40, 0) -> round trip = 80 <= 100
    # Combined trip: 40 + 80 + 40 = 160 > 100 -> MUST be split!
    instance = Pattern2Instance(
        depot=(0.0, 0.0),
        deliveries=[(40.0, 0.0)],
        pickups=[(-40.0, 0.0)],
        shift_limit=100,
        seed=0,
    )

    res_ffd = solve_pattern2_match_bpp_ffd(instance)
    res_highs = solve_pattern2_match_bpp_highs(instance, time_limit=5.0)
    _assert_valid_match_bpp_solution(instance, res_ffd)
    _assert_valid_match_bpp_solution(instance, res_highs)

    assert res_ffd.details["num_combined_trips"] == 0
    assert res_ffd.details["num_single_trips"] == 2
    assert res_ffd.num_vehicles == 2
    assert res_highs.num_vehicles == 2


def test_highs_beats_ffd_on_classic_bpp_instance() -> None:
    """Verify HiGHS MILP runs (not shortcut) and finds optimal 2 bins where FFD uses 3."""
    # Deliveries only -> round trips of sizes [60, 44, 44, 28, 24] with shift_limit=100:
    # Optimal 2 bins: {60, 40}? Use [52, 48]? No, classic FFD failure for cap=100:
    # Items: [44, 44, 30, 30, 26, 26] -> sum=200 (2 bins: {44, 30, 26} x 2).
    # FFD puts: bin0=[44, 44] (88), bin1=[30, 30, 26] (86), bin2=[26] (26) -> 3 bins!
    # Half-lengths (one-way distances): [22, 22, 15, 15, 13, 13]
    instance = Pattern2Instance(
        depot=(0.0, 0.0),
        deliveries=[
            (22.0, 0.0),
            (22.0, 0.0),
            (15.0, 0.0),
            (15.0, 0.0),
            (13.0, 0.0),
            (13.0, 0.0),
        ],
        pickups=[],
        shift_limit=100,
        seed=0,
    )

    res_ffd = solve_pattern2_match_bpp_ffd(instance)
    res_highs = solve_pattern2_match_bpp_highs(instance, time_limit=5.0)
    _assert_valid_match_bpp_solution(instance, res_ffd)
    _assert_valid_match_bpp_solution(instance, res_highs)

    assert res_ffd.num_vehicles == 3
    assert res_highs.num_vehicles == 2
    assert res_highs.details["used_ffd_shortcut"] is False


def test_benchmark_n125_seed0() -> None:
    """Verify all Pattern 2 solvers on data/pattern2_n125_seed0.json."""
    instance = load_pattern2(data_path(pattern=2, n=125, seed=0))

    res_pdp = solve_pattern2_pdp(instance, time_limit=1.0, seed=0)
    _assert_valid_pdp_solution(instance, res_pdp)
    assert max(len(r) for r in res_pdp.details["route_shipments"]) > 2

    res_ffd = solve_pattern2_match_bpp_ffd(instance)
    _assert_valid_match_bpp_solution(instance, res_ffd)

    res_highs = solve_pattern2_match_bpp_highs(instance, time_limit=5.0)
    _assert_valid_match_bpp_solution(instance, res_highs)

    assert res_highs.num_vehicles <= res_ffd.num_vehicles


def test_pdp_no_consolidation_same_direction_deliveries() -> None:
    """Verify two deliveries in the same direction MUST return to depot (unit capacity, no consolidation)."""
    # Deliveries at (20, 0) and (21, 0), no pickups.
    # If consolidation were mistakenly allowed, 0 -> 20 -> 21 -> 0 would cost 42.
    # Under capacity=1, vehicle must return to depot: (2*20) + (2*21) = 82.
    instance = Pattern2Instance(
        depot=(0.0, 0.0),
        deliveries=[(20.0, 0.0), (21.0, 0.0)],
        pickups=[],
        shift_limit=480,
        seed=0,
    )

    res_pdp = solve_pattern2_pdp(instance, time_limit=0.5, seed=0)
    res_ffd = solve_pattern2_match_bpp_ffd(instance)
    res_highs = solve_pattern2_match_bpp_highs(instance, time_limit=5.0)

    _assert_valid_pdp_solution(instance, res_pdp)
    _assert_valid_match_bpp_solution(instance, res_ffd)
    _assert_valid_match_bpp_solution(instance, res_highs)

    assert res_pdp.num_vehicles == 1
    assert res_ffd.num_vehicles == 1
    assert res_highs.num_vehicles == 1
    assert res_pdp.total_distance == 82
    assert res_ffd.total_distance == 82
    assert res_highs.total_distance == 82
