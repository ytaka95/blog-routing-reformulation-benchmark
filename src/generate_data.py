"""Generate synthetic benchmark datasets for Patterns 1, 2, and 3."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np

from src.data_format import (
    DEFAULT_DATA_DIR,
    MAX_ONEWAY_TIME,
    MIN_ONEWAY_TIME,
    SEEDS,
    SHIFT_LIMIT,
    SIZES,
    Pattern1Instance,
    Pattern2Instance,
    Pattern3Instance,
    Point,
    data_path,
    load_pattern1,
    load_pattern2,
    load_pattern3,
    save_pattern1,
    save_pattern2,
    save_pattern3,
    travel_time,
)

DEPOT: Point = (0.0, 0.0)
DEFAULT_SIGMA: float = 25.0


def sample_points(
    rng: np.random.Generator,
    count: int,
    sigma: float = DEFAULT_SIGMA,
    min_time: int = MIN_ONEWAY_TIME,
    max_time: int = MAX_ONEWAY_TIME,
    depot: Point = DEPOT,
) -> list[Point]:
    """Sample 2D points from N(depot, sigma^2 I) with rejection sampling on travel_time."""
    points: list[Point] = []
    batch_size = max(count * 2, 256)
    while len(points) < count:
        coords = rng.normal(loc=0.0, scale=sigma, size=(batch_size, 2))
        for x, y in coords:
            pt = (round(float(depot[0] + x), 4), round(float(depot[1] + y), 4))
            t = travel_time(depot, pt)
            if min_time <= t <= max_time:
                points.append(pt)
                if len(points) == count:
                    break
    return points


def generate_pattern1(n: int, seed: int, sigma: float = DEFAULT_SIGMA) -> Pattern1Instance:
    rng = np.random.default_rng(np.random.SeedSequence([1, n, seed]))
    customers = sample_points(rng, n, sigma=sigma)
    return Pattern1Instance(
        depot=DEPOT,
        customers=customers,
        shift_limit=SHIFT_LIMIT,
        n=n,
        seed=seed,
    )


def generate_pattern2(n: int, seed: int, sigma: float = DEFAULT_SIGMA) -> Pattern2Instance:
    rng = np.random.default_rng(np.random.SeedSequence([2, n, seed]))
    n_deliveries = n // 2
    n_pickups = n - n_deliveries
    deliveries = sample_points(rng, n_deliveries, sigma=sigma)
    pickups = sample_points(rng, n_pickups, sigma=sigma)
    return Pattern2Instance(
        depot=DEPOT,
        deliveries=deliveries,
        pickups=pickups,
        shift_limit=SHIFT_LIMIT,
        n=n,
        seed=seed,
    )


def generate_pattern3(n: int, seed: int, sigma: float = DEFAULT_SIGMA) -> Pattern3Instance:
    rng = np.random.default_rng(np.random.SeedSequence([3, n, seed]))
    pts = sample_points(rng, 2 * n, sigma=sigma)
    shipments = [(pts[2 * i], pts[2 * i + 1]) for i in range(n)]
    return Pattern3Instance(
        depot=DEPOT,
        shipments=shipments,
        shift_limit=None,
        n=n,
        seed=seed,
    )


def generate_all(
    data_dir: Path = DEFAULT_DATA_DIR,
    sizes: Iterable[int] = SIZES,
    seeds: Iterable[int] = SEEDS,
    sigma: float = DEFAULT_SIGMA,
) -> dict[int, list[int]]:
    """Generate and save all Pattern 1, 2, 3 instances and return one-way times per pattern."""
    data_dir.mkdir(parents=True, exist_ok=True)
    oneway_times: dict[int, list[int]] = {1: [], 2: [], 3: []}

    for n in sizes:
        for seed in seeds:
            inst1 = generate_pattern1(n, seed, sigma=sigma)
            p1 = data_path(1, n, seed, data_dir)
            save_pattern1(inst1, p1)
            loaded1 = load_pattern1(p1)
            assert len(loaded1.customers) == n
            oneway_times[1].extend(travel_time(loaded1.depot, c) for c in loaded1.customers)

            inst2 = generate_pattern2(n, seed, sigma=sigma)
            p2 = data_path(2, n, seed, data_dir)
            save_pattern2(inst2, p2)
            loaded2 = load_pattern2(p2)
            assert len(loaded2.deliveries) + len(loaded2.pickups) == n
            oneway_times[2].extend(travel_time(loaded2.depot, c) for c in loaded2.deliveries)
            oneway_times[2].extend(travel_time(loaded2.depot, c) for c in loaded2.pickups)

            inst3 = generate_pattern3(n, seed, sigma=sigma)
            p3 = data_path(3, n, seed, data_dir)
            save_pattern3(inst3, p3)
            loaded3 = load_pattern3(p3)
            assert len(loaded3.shipments) == n
            for pk, dl in loaded3.shipments:
                oneway_times[3].append(travel_time(loaded3.depot, pk))
                oneway_times[3].append(travel_time(loaded3.depot, dl))

    return oneway_times


def print_stats(oneway_times: dict[int, list[int]]) -> None:
    print(f"Generated datasets summary (SHIFT_LIMIT={SHIFT_LIMIT} min, sigma={DEFAULT_SIGMA}):")
    for pattern, times in oneway_times.items():
        arr = np.array(times, dtype=float)
        in_20_40 = float(np.mean((arr >= 20) & (arr <= 40)) * 100.0)
        est_trips = SHIFT_LIMIT / (2.0 * float(np.mean(arr)))
        print(
            f"  Pattern {pattern}: count={len(arr)}, "
            f"min={int(arr.min())}, p25={np.percentile(arr, 25):.1f}, "
            f"median={np.median(arr):.1f}, mean={arr.mean():.1f}, "
            f"p75={np.percentile(arr, 75):.1f}, max={int(arr.max())}, "
            f"in[20,40]={in_20_40:.1f}%, est_roundtrips_per_480m={est_trips:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark datasets.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    args = parser.parse_args()

    oneway_times = generate_all(data_dir=args.data_dir, sigma=args.sigma)
    print_stats(oneway_times)


if __name__ == "__main__":
    main()
