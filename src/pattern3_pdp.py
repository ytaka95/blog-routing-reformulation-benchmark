"""Pattern 3 (PDP formulation): single-vehicle unit-capacity pickup-and-delivery via PyVRP."""

from __future__ import annotations

import time

import numpy as np
from pyvrp import (
    Activity,
    ActivityType,
    Depot,
    Location,
    ProblemData,
    Route,
    Shipment,
    Solution,
    VehicleType,
    solve,
)
from pyvrp.stop import MaxRuntime

from src.data_format import Pattern3Instance, SolveResult


def _build_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distance matrix rounded up to int64, zero on diagonal."""
    dx = coords[:, 0:1] - coords[None, :, 0]
    dy = coords[:, 1:2] - coords[None, :, 1]
    dmat = np.ceil(np.hypot(dx, dy)).astype(np.int64)
    np.fill_diagonal(dmat, 0)
    return dmat


def solve_pattern3_pdp(
    instance: Pattern3Instance,
    time_limit: float,
    seed: int = 0,
) -> SolveResult:
    """Solve Pattern 3 as a Pickup-and-Delivery Problem (PDP) using PyVRP."""
    t_total_start = time.perf_counter()
    n = len(instance.shipments)
    if n == 0:
        return SolveResult(
            pattern=3,
            algorithm="pdp",
            n=0,
            seed=instance.seed,
            time_limit=time_limit,
            elapsed_sec=time.perf_counter() - t_total_start,
            num_vehicles=0,
            total_distance=0,
            feasible=True,
            details={
                "route": [],
                "num_iterations": 0,
                "excess_load": [0],
                "build_sec": 0.0,
                "solve_sec": 0.0,
            },
        )

    # Location 0 = depot; for shipment i, pickup = 2*i + 1, delivery = 2*i + 2.
    points = [instance.depot]
    for pickup, delivery in instance.shipments:
        points.append(pickup)
        points.append(delivery)

    coords = np.asarray(points, dtype=np.float64)
    dmat = _build_distance_matrix(coords)

    locations = [Location(x, y) for x, y in points]
    depots = [Depot(0)]
    shipments = [
        Shipment(
            pickup_location=2 * i + 1,
            delivery_location=2 * i + 2,
            amount=[1],
        )
        for i in range(n)
    ]
    vehicle_types = [
        VehicleType(
            num_available=1,
            capacity=[1],
            fixed_cost=0,
            unit_distance_cost=1,
        )
    ]

    data = ProblemData(
        locations=locations,
        clients=[],
        depots=depots,
        vehicle_types=vehicle_types,
        distance_matrices=[dmat],
        duration_matrices=[dmat],
        shipments=shipments,
    )
    # Without a feasible warm-start, PyVRP's random initial solution interleaves
    # pickups and deliveries and gets trapped in a zero-gradient peak excess_load
    # plateau (for n >= 50), and also spends 10+ s in untimed initial exhaustive LS
    # (at n = 1000). Providing the trivial feasible p_0 -> d_0 -> ... -> p_{n-1} -> d_{n-1}
    # initial solution avoids that plateau for a fair comparison against ATSP.
    init_activities: list[Activity] = []
    for i in range(n):
        init_activities.append(Activity(ActivityType.PICKUP, i))
        init_activities.append(Activity(ActivityType.DELIVERY, i))
    init_sol = Solution(data, [Route(data, init_activities, 0)])
    assert init_sol.is_feasible() and init_sol.is_complete()
    build_sec = time.perf_counter() - t_total_start

    t_solve_start = time.perf_counter()
    res = solve(
        data,
        stop=MaxRuntime(time_limit),
        seed=seed,
        display=False,
        initial_solution=init_sol,
    )
    solve_sec = time.perf_counter() - t_solve_start

    routes = res.best.routes()
    route_seq: list[tuple[str, int]] = []
    if routes:
        for act in routes[0].schedule():
            if act.is_depot():
                route_seq.append(("depot", int(act.idx)))
            elif act.is_pickup():
                route_seq.append(("pickup", int(act.idx)))
            elif act.is_delivery():
                route_seq.append(("delivery", int(act.idx)))
    elapsed_sec = time.perf_counter() - t_total_start

    return SolveResult(
        pattern=3,
        algorithm="pdp",
        n=n,
        seed=instance.seed,
        time_limit=time_limit,
        elapsed_sec=elapsed_sec,
        num_vehicles=int(res.best.num_routes()),
        total_distance=int(res.best.distance()),
        feasible=bool(res.is_feasible()),
        details={
            "route": route_seq,
            "num_iterations": int(res.num_iterations),
            "excess_load": [int(v) for v in res.best.excess_load()],
            "build_sec": build_sec,
            "solve_sec": solve_sec,
        },
    )
