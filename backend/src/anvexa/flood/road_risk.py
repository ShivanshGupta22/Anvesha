"""T13B: Flood-prone road risk scorer (transparent rule fallback; optional labelled RF)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anvexa.graph.multimodal import EdgeFlag


@dataclass
class RoadRiskResult:
    scores: np.ndarray  # float32 in [0, 1], higher = more flood-prone
    method: str         # "rule_fallback" or "random_forest"
    high_risk_count: int


def score_flood_prone_roads_rule(
    hand_m: np.ndarray,
    flags: np.ndarray,
    slope_pct: np.ndarray | None = None,
    *,
    high_risk_threshold: float = 0.65,
) -> RoadRiskResult:
    """Deterministic physical rule fallback when no labelled historical flood dataset exists.

    Higher risk for:
      - low HAND elevation (0 m -> 1.0, >= 10 m -> 0.0)
      - underpasses (floor risk >= 0.85)
      - river bridges (mild approach boost)
      - flat terrain (|slope_pct| < 1% adds mild ponding risk)
    Dry flyovers are explicitly clamped to low risk (<= 0.10).
    """
    h = np.asarray(hand_m, dtype=np.float32)
    fl = np.asarray(flags, dtype=np.uint32)
    n = len(h)
    scores = np.zeros(n, dtype=np.float32)

    finite = np.isfinite(h)
    elev_risk = np.zeros(n, dtype=np.float32)
    elev_risk[finite] = np.clip(1.0 - (np.maximum(h[finite], 0.0) / 10.0), 0.0, 1.0)
    scores += 0.70 * elev_risk

    if slope_pct is not None:
        sp = np.asarray(slope_pct, dtype=np.float32)
        flat = np.isfinite(sp) & (np.abs(sp) < 1.0)
        scores += np.where(flat, 0.15, 0.0).astype(np.float32)

    is_rb = (fl & np.uint32(EdgeFlag.RIVER_BRIDGE)) != 0
    scores += np.where(is_rb, 0.15, 0.0).astype(np.float32)

    is_up = (fl & np.uint32(EdgeFlag.UNDERPASS)) != 0
    scores = np.where(is_up, np.maximum(scores, 0.85), scores).astype(np.float32)

    is_fly = (fl & np.uint32(EdgeFlag.DRY_FLYOVER)) != 0
    scores = np.where(is_fly, np.minimum(scores, 0.10), scores).astype(np.float32)

    scores = np.clip(scores, 0.0, 1.0).astype(np.float32)
    high_cnt = int(np.sum(scores >= float(high_risk_threshold)))
    return RoadRiskResult(scores=scores, method="rule_fallback", high_risk_count=high_cnt)
