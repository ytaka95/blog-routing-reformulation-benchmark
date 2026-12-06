"""Data structures, constants, and JSON I/O helpers for benchmark instances and results."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

Point = tuple[float, float]
Shipment = tuple[Point, Point]

SHIFT_LIMIT: int = 480  # 8 hours in minutes
SIZES: list[int] = [125, 250, 500, 1000]
SEEDS: list[int] = [0, 1, 2, 3, 4]
MIN_ONEWAY_TIME: int = 10
MAX_ONEWAY_TIME: int = 120
DEFAULT_DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"


def travel_time(p1: Point, p2: Point) -> int:
    """Euclidean distance between two 2D points rounded up to an integer (minutes)."""
    if p1 == p2:
        return 0
    return math.ceil(math.hypot(p1[0] - p2[0], p1[1] - p2[1]))


@dataclass
class Pattern1Instance:
    """Pattern 1: Single-unit deliveries always originating from depot."""

    depot: Point
    customers: list[Point]
    shift_limit: int = SHIFT_LIMIT
    n: int = 0
    seed: int = 0

    def __post_init__(self) -> None:
        self.depot = (float(self.depot[0]), float(self.depot[1]))
        self.customers = [(float(x), float(y)) for x, y in self.customers]
        if self.n == 0:
            self.n = len(self.customers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern": 1,
            "n": self.n,
            "seed": self.seed,
            "shift_limit": self.shift_limit,
            "depot": list(self.depot),
            "customers": [list(p) for p in self.customers],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Pattern1Instance:
        return cls(
            depot=(float(data["depot"][0]), float(data["depot"][1])),
            customers=[(float(p[0]), float(p[1])) for p in data["customers"]],
            shift_limit=int(data.get("shift_limit", SHIFT_LIMIT)),
            n=int(data.get("n", len(data["customers"]))),
            seed=int(data.get("seed", 0)),
        )


@dataclass
class Pattern2Instance:
    """Pattern 2: Single-unit deliveries (depot -> customer) and pickups (customer -> depot)."""

    depot: Point
    deliveries: list[Point]
    pickups: list[Point]
    shift_limit: int = SHIFT_LIMIT
    n: int = 0
    seed: int = 0

    def __post_init__(self) -> None:
        self.depot = (float(self.depot[0]), float(self.depot[1]))
        self.deliveries = [(float(x), float(y)) for x, y in self.deliveries]
        self.pickups = [(float(x), float(y)) for x, y in self.pickups]
        if self.n == 0:
            self.n = len(self.deliveries) + len(self.pickups)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern": 2,
            "n": self.n,
            "seed": self.seed,
            "shift_limit": self.shift_limit,
            "depot": list(self.depot),
            "deliveries": [list(p) for p in self.deliveries],
            "pickups": [list(p) for p in self.pickups],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Pattern2Instance:
        deliveries = [(float(p[0]), float(p[1])) for p in data["deliveries"]]
        pickups = [(float(p[0]), float(p[1])) for p in data["pickups"]]
        return cls(
            depot=(float(data["depot"][0]), float(data["depot"][1])),
            deliveries=deliveries,
            pickups=pickups,
            shift_limit=int(data.get("shift_limit", SHIFT_LIMIT)),
            n=int(data.get("n", len(deliveries) + len(pickups))),
            seed=int(data.get("seed", 0)),
        )


@dataclass
class Pattern3Instance:
    """Pattern 3: Single-unit point-to-point shipments (pickup_xy, delivery_xy), single vehicle."""

    depot: Point
    shipments: list[Shipment]
    shift_limit: int | None = None
    n: int = 0
    seed: int = 0

    def __post_init__(self) -> None:
        self.depot = (float(self.depot[0]), float(self.depot[1]))
        self.shipments = [
            ((float(p[0]), float(p[1])), (float(d[0]), float(d[1])))
            for p, d in self.shipments
        ]
        if self.n == 0:
            self.n = len(self.shipments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern": 3,
            "n": self.n,
            "seed": self.seed,
            "shift_limit": self.shift_limit,
            "depot": list(self.depot),
            "shipments": [[list(p), list(d)] for p, d in self.shipments],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Pattern3Instance:
        shipments = [
            ((float(s[0][0]), float(s[0][1])), (float(s[1][0]), float(s[1][1])))
            for s in data["shipments"]
        ]
        shift_limit = data.get("shift_limit", None)
        return cls(
            depot=(float(data["depot"][0]), float(data["depot"][1])),
            shipments=shipments,
            shift_limit=None if shift_limit is None else int(shift_limit),
            n=int(data.get("n", len(shipments))),
            seed=int(data.get("seed", 0)),
        )


@dataclass
class SolveResult:
    """Standardized result returned by all solver algorithms."""

    pattern: int
    algorithm: str
    n: int
    seed: int
    time_limit: float | None
    elapsed_sec: float
    num_vehicles: int
    total_distance: int
    feasible: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SolveResult:
        return cls(**data)


def data_path(
    pattern: int,
    n: int,
    seed: int,
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> Path:
    """Return canonical JSON path for a benchmark instance."""
    return Path(data_dir) / f"pattern{pattern}_n{n}_seed{seed}.json"


def save_pattern1(instance: Pattern1Instance, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(instance.to_dict(), indent=2), encoding="utf-8")


def load_pattern1(path: str | Path) -> Pattern1Instance:
    return Pattern1Instance.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save_pattern2(instance: Pattern2Instance, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(instance.to_dict(), indent=2), encoding="utf-8")


def load_pattern2(path: str | Path) -> Pattern2Instance:
    return Pattern2Instance.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save_pattern3(instance: Pattern3Instance, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(instance.to_dict(), indent=2), encoding="utf-8")


def load_pattern3(path: str | Path) -> Pattern3Instance:
    return Pattern3Instance.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
