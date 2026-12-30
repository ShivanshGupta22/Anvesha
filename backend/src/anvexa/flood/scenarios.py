"""T14 + T14B: Scenario engine (manual + monotone discharge) & calibration curve helper."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def fit_monotone_calibration_curve(
    discharges: Sequence[float],
    stages_m: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """T14B: Build a piecewise-linear, strictly non-decreasing discharge->stage curve.

    # ponytail: cumulative-max isotonic smoothing replaces external regression solvers;
    guarantees monotonicity even if observed ladder rungs contain noise.
    """
    if len(discharges) == 0 or len(discharges) != len(stages_m):
        raise ValueError("discharges and stages_m must be non-empty and equal length")
    d = np.asarray(discharges, dtype=np.float64)
    s = np.asarray(stages_m, dtype=np.float64)
    order = np.argsort(d)
    d_sorted = d[order]
    s_mono = np.maximum.accumulate(s[order])
    return d_sorted, s_mono


def discharge_to_stage_m(
    discharge: float,
    curve_discharges: np.ndarray,
    curve_stages_m: np.ndarray,
) -> float:
    """Evaluate monotone discharge-to-stage curve (clamped at endpoints)."""
    if len(curve_discharges) == 0:
        return 0.0
    if discharge <= 0.0:
        return 0.0
    stage = float(np.interp(float(discharge), curve_discharges, curve_stages_m))
    return max(0.0, stage)


def build_flood_closure_mask(
    n_edges: int,
    edge_hand_m: np.ndarray | None = None,
    stage_m: float = 0.0,
    manual_closed_edges: Iterable[int] = (),
    is_underpass: np.ndarray | None = None,
    underpass_stage_m: float = 0.25,
    hand_unreliable: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean closure mask of length ``n_edges`` (True = disabled / np.inf).

    Monotonicity invariant: for fixed ``edge_hand_m``, ``hand_unreliable``, and
    ``manual_closed_edges``, increasing ``stage_m`` can only turn False -> True
    (never re-opens a closed edge). Edges flagged ``hand_unreliable=True`` are
    not closed automatically by HAND comparison (manual closures still apply).
    """
    closed = np.zeros(n_edges, dtype=bool)
    if stage_m > 0.0 and edge_hand_m is not None:
        h = np.asarray(edge_hand_m, dtype=np.float32)
        if len(h) != n_edges:
            raise ValueError(f"edge_hand_m length {len(h)} != n_edges {n_edges}")
        flooded = np.isfinite(h) & (h <= float(stage_m))
        if hand_unreliable is not None:
            unrel = np.asarray(hand_unreliable, dtype=bool)
            if len(unrel) != n_edges:
                raise ValueError(f"hand_unreliable length {len(unrel)} != n_edges {n_edges}")
            flooded &= ~unrel
        closed |= flooded

    if stage_m >= float(underpass_stage_m) and is_underpass is not None:
        up = np.asarray(is_underpass, dtype=bool)
        if len(up) != n_edges:
            raise ValueError(f"is_underpass length {len(up)} != n_edges {n_edges}")
        closed |= up

    for eid in manual_closed_edges:
        idx = int(eid)
        if 0 <= idx < n_edges:
            closed[idx] = True

    return closed


def discharge_scenario_mask(
    discharge: float,
    edge_hand_m: np.ndarray,
    curve_discharges: np.ndarray,
    curve_stages_m: np.ndarray,
    manual_closed_edges: Iterable[int] = (),
    is_underpass: np.ndarray | None = None,
    underpass_stage_m: float = 0.25,
    hand_unreliable: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Compute flood stage and monotone closure mask for a given discharge value."""
    stage_m = discharge_to_stage_m(discharge, curve_discharges, curve_stages_m)
    mask = build_flood_closure_mask(
        n_edges=len(edge_hand_m),
        edge_hand_m=edge_hand_m,
        stage_m=stage_m,
        manual_closed_edges=manual_closed_edges,
        is_underpass=is_underpass,
        underpass_stage_m=underpass_stage_m,
        hand_unreliable=hand_unreliable,
    )
    return stage_m, mask
