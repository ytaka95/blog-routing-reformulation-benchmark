"""Unit tests for Pattern 3 (PDP vs Asymmetric TSP)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.data_format import Pattern3Instance, data_path, load_pattern3, travel_time
from src.pattern3_pdp import solve_pattern3_pdp
from src.pattern3_tsp import solve_pattern3_tsp


def _make_small_instance() -> Pattern3Instance:
    """Create a deterministic n=8 synthetic Pattern3Instance with asymmetric pairs."""
    shipments = [
        ((10.0, 5.0), (22.0, -4.0)),
        ((25.0, -2.0), (15.0, 18.0)),
        ((12.0, 20.0), (-8.0, 15.0)),
        ((-10.0, 12.0), (-25.0, 4.0)),
        ((-22.0, 0.0), (-14.0, -18.0)),
        ((-12.0, -20.0), (8.0, -22.0)),
        ((12.0, -18.0), (30.0, 10.0)),
        ((28.0, 14.0), (4.0, 6.0)),
    ]
    return Pattern3Instance(depot=(0.0, 0.0), shipments=shipments, seed=0)


def _exact_atsp_optimal_total_distance(instance: Pattern3Instance) -> int:
    """Compute exact optimal total distance via Held-Karp DP for small n."""
    n = len(instance.shipments)
    depot = instance.depot
    loaded = sum(travel_time(p, d) for p, d in instance.shipments)

    # dp[mask][i] = min empty distance starting at depot, visiting subset `mask`, ending at shipment i
    inf = 10**18
    dp = [[inf] * n for _ in range(1 << n)]
    for i in range(n):
        dp[1 << i][i] = travel_time(depot, instance.shipments[i][0])

    for mask in range(1, 1 << n):
        for last in range(n):
            cur = dp[mask][last]
            if cur >= inf:
                continue
            last_deliv = instance.shipments[last][1]
            for nxt in range(n):
                if mask & (1 << nxt):
                    continue
                nmask = mask | (1 << nxt)
                cand = cur + travel_time(last_deliv, instance.shipments[nxt][0])
                if cand < dp[nmask][nxt]:
                    dp[nmask][nxt] = cand

    full_mask = (1 << n) - 1
    best_empty = min(
        dp[full_mask][i] + travel_time(instance.shipments[i][1], depot)
        for i in range(n)
    )
    return best_empty + loaded


def _manual_pdp_route_distance(
    instance: Pattern3Instance,
    route: list[tuple[str, int]],
) -> int:
    """Compute step-by-step travel_time along a PDP activity sequence."""
    coords = []
    for kind, idx in route:
        if kind == "depot":
            coords.append(instance.depot)
        elif kind == "pickup":
            coords.append(instance.shipments[idx][0])
        elif kind == "delivery":
            coords.append(instance.shipments[idx][1])
        else:
            raise ValueError(f"Unknown route activity kind: {kind}")

    return sum(travel_time(a, b) for a, b in zip(coords, coords[1:]))


def _manual_tsp_order_distance(
    instance: Pattern3Instance,
    shipment_order: list[int],
) -> tuple[int, int, int]:
    """Compute (total_distance, empty_distance, loaded_distance) step-by-step from shipment order."""
    cur = instance.depot
    empty_dist = 0
    loaded_dist = 0
    for idx in shipment_order:
        pickup, delivery = instance.shipments[idx]
        empty_dist += travel_time(cur, pickup)
        loaded_dist += travel_time(pickup, delivery)
        cur = delivery
    empty_dist += travel_time(cur, instance.depot)
    return empty_dist + loaded_dist, empty_dist, loaded_dist


def _assert_valid_pdp_route(
    instance: Pattern3Instance,
    pdp_route: list[tuple[str, int]],
    reported_total_distance: int,
) -> None:
    """Verify PDP route starts/ends at depot, obeys capacity=1, covers all shipments, and matches travel_time."""
    n = len(instance.shipments)
    assert pdp_route[0][0] == "depot"
    assert pdp_route[-1][0] == "depot"
    inner = pdp_route[1:-1]
    assert len(inner) == 2 * n
    seen_pdp: set[int] = set()
    for k in range(0, 2 * n, 2):
        kind_p, idx_p = inner[k]
        kind_d, idx_d = inner[k + 1]
        assert kind_p == "pickup"
        assert kind_d == "delivery"
        assert idx_p == idx_d
        assert 0 <= idx_p < n
        seen_pdp.add(idx_p)
    assert seen_pdp == set(range(n))
    assert _manual_pdp_route_distance(instance, pdp_route) == reported_total_distance


def test_small_instance_pdp_and_tsp_exact_match() -> None:
    inst = _make_small_instance()
    n = len(inst.shipments)
    exact_opt = _exact_atsp_optimal_total_distance(inst)

    res_pdp = solve_pattern3_pdp(inst, time_limit=1.0, seed=0)
    res_tsp = solve_pattern3_tsp(inst, time_limit=1.0, seed=0)

    # Both must be feasible with 1 vehicle and match exact optimum and each other.
    assert res_pdp.feasible is True
    assert res_tsp.feasible is True
    assert res_pdp.num_vehicles == 1
    assert res_tsp.num_vehicles == 1
    assert res_pdp.total_distance == res_tsp.total_distance
    assert res_pdp.total_distance == exact_opt

    # Verify PDP route feasibility (capacity=1 => immediate delivery after pickup) and distance.
    _assert_valid_pdp_route(inst, res_pdp.details["route"], res_pdp.total_distance)

    # Verify ATSP shipment order and step-by-step travel_time calculation.
    tsp_order = res_tsp.details["shipment_order"]
    assert len(tsp_order) == n
    assert set(tsp_order) == set(range(n))
    manual_total, manual_empty, manual_loaded = _manual_tsp_order_distance(
        inst, tsp_order
    )
    assert manual_empty == res_tsp.details["empty_distance"]
    assert manual_loaded == res_tsp.details["loaded_distance"]
    assert manual_total == res_tsp.total_distance


def test_real_dataset_n125_seed0() -> None:
    inst = load_pattern3(data_path(3, 125, 0))
    assert inst.n == 125

    res_pdp = solve_pattern3_pdp(inst, time_limit=1.0, seed=0)
    res_tsp = solve_pattern3_tsp(inst, time_limit=1.0, seed=0)

    # Common result structure checks
    for res, expected_alg in [(res_pdp, "pdp"), (res_tsp, "tsp")]:
        assert res.pattern == 3
        assert res.algorithm == expected_alg
        assert res.n == 125
        assert res.seed == 0
        assert res.num_vehicles == 1
        assert res.total_distance > 0
        assert res.elapsed_sec >= 0.0
        assert math.isfinite(res.elapsed_sec)

    # ATSP must be feasible and match manual distance calculation.
    assert res_tsp.feasible is True
    tsp_order = res_tsp.details["shipment_order"]
    assert len(tsp_order) == 125
    assert set(tsp_order) == set(range(125))
    manual_total, manual_empty, manual_loaded = _manual_tsp_order_distance(
        inst, tsp_order
    )
    assert manual_empty == res_tsp.details["empty_distance"]
    assert manual_loaded == res_tsp.details["loaded_distance"]
    assert manual_total == res_tsp.total_distance

    # PDP must also be feasible (warm-started), obey capacity=1, cover all 125 shipments, and match travel_time.
    assert res_pdp.feasible is True
    _assert_valid_pdp_route(inst, res_pdp.details["route"], res_pdp.total_distance)


def test_empty_instance() -> None:
    inst = Pattern3Instance(depot=(0.0, 0.0), shipments=[], seed=0)
    res_pdp = solve_pattern3_pdp(inst, time_limit=0.1, seed=0)
    res_tsp = solve_pattern3_tsp(inst, time_limit=0.1, seed=0)
    assert res_pdp.feasible is True and res_pdp.total_distance == 0 and res_pdp.num_vehicles == 0
    assert res_tsp.feasible is True and res_tsp.total_distance == 0 and res_tsp.num_vehicles == 0
