"""T23: Corridor/shuttle crowding load ratios (demand / capacity)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class CrowdingStatus(IntEnum):
    GREEN = 0
    AMBER = 1
    RED = 2


@dataclass
class CrowdingResult:
    load_ratio: np.ndarray
    status: np.ndarray  # uint8 CrowdingStatus
    n_amber: int
    n_red: int
    max_ratio: float

    def labels(self) -> list[str]:
        names = ("green", "amber", "red")
        return [names[int(s)] for s in self.status]


def estimate_corridor_demand(
    displaced_pop: np.ndarray | float,
    essential_trip_rate: float = 0.12,
    share_using_transit: float = 0.45,
) -> np.ndarray:
    """Estimate peak-hour displaced transit demand in float people."""
    pop = np.asarray(displaced_pop, dtype=np.float64)
    return np.maximum(pop, 0.0) * float(essential_trip_rate) * float(share_using_transit)


def compute_crowding(
    demand: np.ndarray,
    capacity: np.ndarray,
    *,
    amber_threshold: float = 0.85,
    red_threshold: float = 1.0,
) -> CrowdingResult:
    """Compute load_ratio = demand / capacity (>0.85 amber, >1.0 red), monotone in demand."""
    dem = np.maximum(np.asarray(demand, dtype=np.float64), 0.0)
    cap = np.asarray(capacity, dtype=np.float64)
    if dem.shape != cap.shape:
        raise ValueError("demand and capacity must share the same shape")

    ratio = np.zeros_like(dem, dtype=np.float64)
    pos_cap = cap > 0
    ratio[pos_cap] = dem[pos_cap] / cap[pos_cap]
    ratio[~pos_cap & (dem > 0)] = np.inf

    status = np.full(dem.shape, int(CrowdingStatus.GREEN), dtype=np.uint8)
    status[ratio > amber_threshold] = int(CrowdingStatus.AMBER)
    status[ratio > red_threshold] = int(CrowdingStatus.RED)

    max_ratio = float(np.max(ratio)) if ratio.size > 0 else 0.0
    return CrowdingResult(
        load_ratio=ratio,
        status=status,
        n_amber=int(np.sum(status == int(CrowdingStatus.AMBER))),
        n_red=int(np.sum(status == int(CrowdingStatus.RED))),
        max_ratio=max_ratio,
    )
