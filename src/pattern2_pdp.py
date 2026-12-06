"""Pattern 2 (PDP) solver using PyVRP 0.14.1 native Shipment API."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from pyvrp import Depot, Location, ProblemData, Shipment, VehicleType, solve
from pyvrp.stop import MaxRuntime

from src.data_format import Pattern2Instance, SolveResult


def _build_distance_matrix(points: list[tuple[float, float]]) -> np.ndarray:
    """Compute pairwise Euclidean distance rounded up to int64 (0 on diagonal / equal points)."""
    coords = np.asarray(points, dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    dmat = np.ceil(np.hypot(diff[:, :, 0], diff[:, :, 1])).astype(np.int64)
    np.fill_diagonal(dmat, 0)
    return dmat


def solve_pattern2_pdp(
    instance: Pattern2Instance,
    time_limit: float,
    seed: int = 0,
) -> SolveResult:
    """Solve Pattern 2 as a Pickup and Delivery Problem (PDP) in PyVRP.

    Locations:
      - 0: depot
      - 1 .. len(deliveries): delivery customers (depot -> customer)
      - len(deliveries)+1 .. n: pickup customers (customer -> depot)
    """
    t_total_start = time.perf_counter()
    n_deliveries = len(instance.deliveries)
    n_pickups = len(instance.pickups)
    n = n_deliveries + n_pickups

    if n == 0:
        return SolveResult(
            pattern=2,
            algorithm="pdp",
            n=0,
            seed=instance.seed,
            time_limit=time_limit,
            elapsed_sec=time.perf_counter() - t_total_start,
            num_vehicles=0,
            total_distance=0,
            feasible=True,
            details={
                "solver_seed": seed,
                "build_sec": 0.0,
                "solve_sec": 0.0,
                "fixed_cost": 0,
                "total_duration": 0,
                "num_iterations": 0,
                "route_durations": [],
                "route_shipments": [],
                "route_schedules": [],
            },
        )

    points = [instance.depot] + list(instance.deliveries) + list(instance.pickups)
    dmat = _build_distance_matrix(points)
    locations = [Location(x, y) for x, y in points]

    shipments: list[Shipment] = []
    for i in range(n_deliveries):
        d_idx = i + 1
        shipments.append(
            Shipment(
                pickup_location=0,
                delivery_location=d_idx,
                amount=[1],
                name=f"delivery_{i}",
            )
        )
    for j in range(n_pickups):
        p_idx = n_deliveries + 1 + j
        shipments.append(
            Shipment(
                pickup_location=p_idx,
                delivery_location=0,
                amount=[1],
                name=f"pickup_{j}",
            )
        )

    # Choose fixed_cost large enough that reducing 1 vehicle strictly dominates
    # distance trade-offs (>20x shift_limit), without overwhelming PyVRP's
    # internal load penalty scaling.
    fixed_cost = max(10_000, 10 * instance.shift_limit)

    vehicle_type = VehicleType(
        num_available=n,
        capacity=[1],
        fixed_cost=fixed_cost,
        unit_distance_cost=1,
        shift_duration=instance.shift_limit,
    )

    data = ProblemData(
        locations=locations,
        clients=[],
        depots=[Depot(0)],
        vehicle_types=[vehicle_type],
        distance_matrices=[dmat],
        duration_matrices=[dmat],
        shipments=shipments,
    )

    build_sec = time.perf_counter() - t_total_start

    t_solve_start = time.perf_counter()
    res = solve(data, stop=MaxRuntime(time_limit), seed=seed, display=False)
    solve_sec = time.perf_counter() - t_solve_start

    route_durations: list[int] = []
    route_shipments: list[list[int]] = []
    route_schedules: list[list[tuple[str, int]]] = []
    for route in res.best.routes():
        route_durations.append(int(route.duration()))
        served = sorted(
            {act.idx for act in route.schedule() if act.is_shipment()}
        )
        route_shipments.append(served)
        sched: list[tuple[str, int]] = []
        for act in route.schedule():
            if act.is_depot():
                sched.append(("depot", int(act.idx)))
            elif act.is_pickup():
                sched.append(("pickup", int(act.idx)))
            elif act.is_delivery():
                sched.append(("delivery", int(act.idx)))
        route_schedules.append(sched)
    elapsed_sec = time.perf_counter() - t_total_start

    details: dict[str, Any] = {
        "solver_seed": seed,
        "build_sec": build_sec,
        "solve_sec": solve_sec,
        "fixed_cost": fixed_cost,
        "total_duration": int(res.best.duration()),
        "num_iterations": int(res.num_iterations),
        "route_durations": route_durations,
        "route_shipments": route_shipments,
        "route_schedules": route_schedules,
    }

    return SolveResult(
        pattern=2,
        algorithm="pdp",
        n=n,
        seed=instance.seed,
        time_limit=time_limit,
        elapsed_sec=elapsed_sec,
        num_vehicles=int(res.best.num_routes()),
        total_distance=int(res.best.distance()),
        feasible=bool(res.is_feasible()),
        details=details,
    )
