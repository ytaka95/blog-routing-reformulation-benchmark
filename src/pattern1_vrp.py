"""Pattern 1 solver: Multi-trip (reload) VRP formulation using PyVRP 0.14.1."""

from __future__ import annotations

import math
import time
import numpy as np
import pyvrp
from pyvrp import Client, Depot, Location, ProblemData, VehicleType
from pyvrp.stop import MaxRuntime

from src.data_format import Pattern1Instance, SolveResult, travel_time


def _build_distance_matrix(points: list[tuple[float, float]]) -> np.ndarray:
    """Build an int64 pairwise travel-time matrix matching `travel_time`."""
    coords = np.asarray(points, dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    dx = diff[:, :, 0]
    dy = diff[:, :, 1]
    dist = np.where((dx == 0.0) & (dy == 0.0), 0.0, np.ceil(np.hypot(dx, dy)))
    return dist.astype(np.int64)


def solve_pattern1_vrp(
    instance: Pattern1Instance,
    time_limit: float,
    seed: int = 0,
) -> SolveResult:
    """Solve Pattern 1 as a multi-trip (reload) VRP with PyVRP.

    All customers have delivery demand 1 and vehicles have capacity 1,
    `shift_duration=instance.shift_limit`, and `reload_depots=[0]`.
    Vehicle `fixed_cost` is chosen to strictly dominate total route distance,
    while `unit_distance_cost=1` serves as a tie-breaker and search guide.
    """
    t_total_start = time.perf_counter()
    n = len(instance.customers)
    if n == 0:
        return SolveResult(
            pattern=1,
            algorithm="vrp",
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
                "routes": [],
                "route_durations": [],
                "route_schedules": [],
            },
        )

    points = [instance.depot, *instance.customers]
    dmat = _build_distance_matrix(points)

    # Every customer requires a round trip of 2 * travel_time(depot, customer).
    # Setting fixed_cost = total_round_trip + 1_000 guarantees 1 vehicle
    # strictly dominates total distance while avoiding PenaltyBoundWarning.
    total_round_trip = sum(
        2 * travel_time(instance.depot, c) for c in instance.customers
    )
    fixed_cost = total_round_trip + 1_000

    locations = [Location(x, y) for x, y in points]
    depots = [Depot(0)]
    clients = [Client(i, delivery=[1]) for i in range(1, n + 1)]
    vehicle_types = [
        VehicleType(
            num_available=n,
            capacity=[1],
            fixed_cost=fixed_cost,
            unit_distance_cost=1,
            shift_duration=instance.shift_limit,
            reload_depots=[0],
            max_reloads=n,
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
    res = pyvrp.solve(
        data,
        stop=MaxRuntime(time_limit),
        seed=seed,
        display=False,
    )
    solve_sec = time.perf_counter() - t_solve_start

    routes = [
        [activity.idx for activity in route.schedule() if activity.is_client()]
        for route in res.best.routes()
    ]
    route_schedules: list[list[tuple[str, int]]] = []
    for route in res.best.routes():
        sched: list[tuple[str, int]] = []
        for activity in route.schedule():
            if activity.is_depot():
                sched.append(("depot", int(activity.idx)))
            elif activity.is_client():
                sched.append(("client", int(activity.idx)))
        route_schedules.append(sched)
    route_durations = [int(route.duration()) for route in res.best.routes()]
    raw_cost = float(res.cost())
    cost = int(raw_cost) if math.isfinite(raw_cost) else None
    elapsed_sec = time.perf_counter() - t_total_start

    return SolveResult(
        pattern=1,
        algorithm="vrp",
        n=n,
        seed=instance.seed,
        time_limit=time_limit,
        elapsed_sec=elapsed_sec,
        num_vehicles=int(res.best.num_routes()),
        total_distance=int(res.best.distance()),
        feasible=bool(res.is_feasible()),
        details={
            "solver_seed": seed,
            "build_sec": build_sec,
            "solve_sec": solve_sec,
            "cost": cost,
            "num_iterations": int(res.num_iterations),
            "num_trips": int(res.best.num_trips()),
            "fixed_cost": fixed_cost,
            "routes": routes,
            "route_durations": route_durations,
            "route_schedules": route_schedules,
        },
    )
