"""Pattern 3 (Asymmetric TSP reformulation): single-vehicle unit-capacity PDP via PyVRP."""

from __future__ import annotations

import time

import numpy as np
from pyvrp import Client, Depot, Location, ProblemData, VehicleType, solve
from pyvrp.stop import MaxRuntime

from src.data_format import Pattern3Instance, SolveResult, travel_time


def _build_atsp_distance_matrix(instance: Pattern3Instance) -> np.ndarray:
    """Build (n+1) x (n+1) asymmetric empty-travel distance matrix.

    Node 0 is the depot; node i (1..n) represents shipment i-1.
      - D[0, j] = travel_time(depot, pickup_{j-1})
      - D[i, 0] = travel_time(delivery_{i-1}, depot)
      - D[i, j] = travel_time(delivery_{i-1}, pickup_{j-1}) for i != j
      - D[i, i] = 0
    """
    depart_coords = np.asarray(
        [instance.depot] + [delivery for _, delivery in instance.shipments],
        dtype=np.float64,
    )
    arrive_coords = np.asarray(
        [instance.depot] + [pickup for pickup, _ in instance.shipments],
        dtype=np.float64,
    )
    dx = depart_coords[:, 0:1] - arrive_coords[None, :, 0]
    dy = depart_coords[:, 1:2] - arrive_coords[None, :, 1]
    dmat = np.ceil(np.hypot(dx, dy)).astype(np.int64)
    np.fill_diagonal(dmat, 0)
    return dmat


def solve_pattern3_tsp(
    instance: Pattern3Instance,
    time_limit: float,
    seed: int = 0,
) -> SolveResult:
    """Solve Pattern 3 reformulated as an Asymmetric TSP (ATSP) using PyVRP."""
    t_total_start = time.perf_counter()
    n = len(instance.shipments)
    if n == 0:
        return SolveResult(
            pattern=3,
            algorithm="tsp",
            n=0,
            seed=instance.seed,
            time_limit=time_limit,
            elapsed_sec=time.perf_counter() - t_total_start,
            num_vehicles=0,
            total_distance=0,
            feasible=True,
            details={
                "empty_distance": 0,
                "loaded_distance": 0,
                "shipment_order": [],
                "num_iterations": 0,
                "build_sec": 0.0,
                "solve_sec": 0.0,
            },
        )

    dmat = _build_atsp_distance_matrix(instance)
    loaded_distance = sum(travel_time(p, d) for p, d in instance.shipments)

    # Location 0 = depot; Location i (1..n) = midpoint of shipment i-1.
    locations = [Location(instance.depot[0], instance.depot[1])] + [
        Location((p[0] + d[0]) / 2.0, (p[1] + d[1]) / 2.0)
        for p, d in instance.shipments
    ]
    depots = [Depot(0)]
    clients = [Client(i) for i in range(1, n + 1)]
    vehicle_types = [
        VehicleType(
            num_available=1,
            fixed_cost=0,
            unit_distance_cost=1,
        )
    ]

    data = ProblemData(
        locations=locations,
        clients=clients,
        depots=depots,
        vehicle_types=vehicle_types,
        distance_matrices=[dmat],
        duration_matrices=[dmat],
    )
    build_sec = time.perf_counter() - t_total_start

    t_solve_start = time.perf_counter()
    res = solve(data, stop=MaxRuntime(time_limit), seed=seed, display=False)
    solve_sec = time.perf_counter() - t_solve_start

    empty_distance = int(res.best.distance())
    total_distance = empty_distance + loaded_distance

    routes = res.best.routes()
    shipment_order: list[int] = []
    if routes:
        shipment_order = [
            int(act.idx) for act in routes[0].schedule() if act.is_client()
        ]
    elapsed_sec = time.perf_counter() - t_total_start

    return SolveResult(
        pattern=3,
        algorithm="tsp",
        n=n,
        seed=instance.seed,
        time_limit=time_limit,
        elapsed_sec=elapsed_sec,
        num_vehicles=int(res.best.num_routes()),
        total_distance=total_distance,
        feasible=bool(res.is_feasible()),
        details={
            "empty_distance": empty_distance,
            "loaded_distance": loaded_distance,
            "shipment_order": shipment_order,
            "num_iterations": int(res.num_iterations),
            "build_sec": build_sec,
            "solve_sec": solve_sec,
        },
    )
