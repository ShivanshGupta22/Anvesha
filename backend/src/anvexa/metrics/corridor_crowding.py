"""Track 3 Core: Link-load network crowding per route pattern (Change Order v2).

Strictly accumulates demand onto each traversed ``BUS_RIDE`` / ``METRO_RIDE`` edge
along assigned shortest paths using ``np.add.at(edge_load, ride_edge_ids, demand)``.
Never sums touching routes.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from anvexa import MIN_W
from anvexa.graph.csr_engine import GraphBundle
from anvexa.graph.multimodal import EdgeLayer

CrowdingLabel = Literal["green", "amber", "red"]
CalibrationLabel = Literal["calibrated", "uncalibrated"]
HeadwaySourceLabel = Literal["gtfs", "assumed"]

DEFAULT_BACKGROUND_OCCUPANCY = 0.6
DEFAULT_BUS_VEHICLE_CAPACITY = 60.0
DEFAULT_METRO_VEHICLE_CAPACITY = 900.0
DEFAULT_HEADWAY_S = 900.0
DEFAULT_CROWDING_AMBER = 0.85
DEFAULT_CROWDING_RED = 1.0
DEFAULT_CROWDING_PCTILE = 95.0
CALIBRATION_MAX_FACTOR = 2.0
BASELINE_RED_SHARE_GATE = 0.10


@dataclass
class PatternCrowdingRow:
    """Link-load crowding summary for one directed transit ``route_pattern_id``."""

    route_pattern_id: int
    mode: Literal["bus", "metro"]
    n_segments: int
    headway_s: float
    headway_source: HeadwaySourceLabel
    trips_per_hr: float
    capacity_per_hr: float
    base_max_segment_load: float
    base_p95_segment_load: float
    scen_max_segment_load: float
    scen_p95_segment_load: float
    delta_segment_load: float
    base_total_load: float
    scen_total_load: float
    base_ratio: float
    scen_ratio: float
    base_p95_ratio: float
    scen_p95_ratio: float
    base_status: CrowdingLabel
    scen_status: CrowdingLabel
    status: CrowdingLabel
    busiest_base_edge_id: int
    busiest_scen_edge_id: int


@dataclass
class CalibrationCheckResult:
    """Demand calibration check comparing assigned transit demand to sourced peak ridership."""

    total_base_riders_per_hr: float
    sourced_peak_hr_ridership: float | None
    ratio_to_sourced: float | None
    calibration_status: CalibrationLabel
    reason: str


@dataclass
class NetworkCrowdingResult:
    """Network-wide link-load crowding result across all ride patterns."""

    patterns: list[PatternCrowdingRow]
    base_edge_load: np.ndarray
    scen_edge_load: np.ndarray
    total_base_riders_per_hr: float
    total_origin_demand_per_hr: float
    calibration: CalibrationCheckResult
    calibration_status: CalibrationLabel
    baseline_red_count: int
    baseline_red_share: float
    baseline_red_gate_passed: bool
    scenario_red_count: int
    scenario_amber_count: int
    scenario_red_share: float
    max_base_ratio: float
    max_scen_ratio: float
    background_occupancy: float
    crowding_pctile: float
    amber_threshold: float
    red_threshold: float
    n_patterns_gtfs_headway: int
    n_patterns_assumed_headway: int
    timing_ms: float


def crowding_status(
    ratio: float,
    amber_threshold: float = DEFAULT_CROWDING_AMBER,
    red_threshold: float = DEFAULT_CROWDING_RED,
) -> CrowdingLabel:
    """Classify a load/capacity ratio as green, amber (>0.85), or red (>1.0)."""
    r = float(ratio)
    if math.isnan(r):
        raise ValueError(f"ratio must not be NaN, got {ratio!r}")
    if r > red_threshold:
        return "red"
    if r > amber_threshold:
        return "amber"
    return "green"


def compute_load_ratio(
    segment_load: float,
    capacity_per_hr: float,
    *,
    background_occupancy: float = DEFAULT_BACKGROUND_OCCUPANCY,
) -> tuple[float, float]:
    """Compute ``(total_load, ratio)`` including background occupancy.

    ``total_load = background_occupancy * capacity + max(0, segment_load)``.
    Safely handles ``capacity_per_hr <= 0`` (returns ``inf`` if load > 0 else ``0.0``).
    """
    seg_raw = float(segment_load)
    if not math.isfinite(seg_raw):
        raise ValueError(f"segment_load must be finite, got {segment_load!r}")
    seg = max(0.0, seg_raw)
    cap = float(capacity_per_hr)
    bg = max(0.0, float(background_occupancy))
    if not math.isfinite(cap) or cap <= 0.0:
        return seg, (math.inf if seg > 0.0 else 0.0)
    total_load = bg * cap + seg
    return total_load, total_load / cap


def check_demand_calibration(
    total_base_riders_per_hr: float,
    sourced_peak_hr_ridership: float | None = None,
    *,
    max_factor: float = CALIBRATION_MAX_FACTOR,
) -> CalibrationCheckResult:
    """Check whether assigned base riders/hr are within ``max_factor`` (2x) of sourced peak ridership."""
    total = float(total_base_riders_per_hr)
    factor = max(1.0, float(max_factor))
    if sourced_peak_hr_ridership is None:
        return CalibrationCheckResult(
            total_base_riders_per_hr=total,
            sourced_peak_hr_ridership=None,
            ratio_to_sourced=None,
            calibration_status="uncalibrated",
            reason="No sourced peak-hour ridership provided",
        )
    sourced = float(sourced_peak_hr_ridership)
    if not math.isfinite(sourced) or sourced <= 0.0:
        return CalibrationCheckResult(
            total_base_riders_per_hr=total,
            sourced_peak_hr_ridership=sourced_peak_hr_ridership,
            ratio_to_sourced=None,
            calibration_status="uncalibrated",
            reason="Sourced peak-hour ridership must be positive and finite",
        )
    if not math.isfinite(total) or total <= 0.0:
        return CalibrationCheckResult(
            total_base_riders_per_hr=total,
            sourced_peak_hr_ridership=sourced,
            ratio_to_sourced=0.0 if math.isfinite(total) else None,
            calibration_status="uncalibrated",
            reason="Assigned baseline transit demand is non-positive or non-finite",
        )
    ratio = total / sourced
    lo = 1.0 / factor
    if lo <= ratio <= factor:
        return CalibrationCheckResult(
            total_base_riders_per_hr=total,
            sourced_peak_hr_ridership=sourced,
            ratio_to_sourced=ratio,
            calibration_status="calibrated",
            reason=f"Within {factor:.1f}x of sourced peak-hour ridership (ratio={ratio:.2f}x)",
        )
    return CalibrationCheckResult(
        total_base_riders_per_hr=total,
        sourced_peak_hr_ridership=sourced,
        ratio_to_sourced=ratio,
        calibration_status="uncalibrated",
        reason=f"Outside {factor:.1f}x band of sourced peak-hour ridership (ratio={ratio:.2f}x)",
    )


def extract_pattern_metadata(
    bundle: GraphBundle,
    *,
    bus_vehicle_capacity: float = DEFAULT_BUS_VEHICLE_CAPACITY,
    metro_vehicle_capacity: float = DEFAULT_METRO_VEHICLE_CAPACITY,
    default_headway_s: float = DEFAULT_HEADWAY_S,
    pattern_headway_s: dict[int, float] | None = None,
    pattern_headway_source: dict[int, HeadwaySourceLabel] | None = None,
) -> dict[int, dict[str, Any]]:
    """Extract ride edge indices, mode, headway, headway_source, and hourly capacity per pattern."""
    layers = bundle.layer
    rpids = bundle.route_pattern_id
    w_tr = bundle.w_transit

    ride_mask = ((layers == int(EdgeLayer.BUS_RIDE)) | (layers == int(EdgeLayer.METRO_RIDE))) & (rpids >= 0)
    ride_eids = np.flatnonzero(ride_mask)
    if ride_eids.size == 0:
        return {}

    ride_rpids = rpids[ride_eids]
    order = np.argsort(ride_rpids, kind="mergesort")
    sorted_rpids = ride_rpids[order]
    sorted_eids = ride_eids[order]
    uniq_rpids, split_starts, counts = np.unique(sorted_rpids, return_index=True, return_counts=True)

    # Recover headway_s = 2 * BOARD w_transit when available.
    board_hw: dict[int, float] = {}
    board_mask = (layers == int(EdgeLayer.BOARD)) & (rpids >= 0) & np.isfinite(w_tr) & (w_tr > MIN_W)
    board_eids = np.flatnonzero(board_mask)
    if board_eids.size > 0:
        b_rpids = rpids[board_eids]
        b_order = np.argsort(b_rpids, kind="mergesort")
        b_rp_s = b_rpids[b_order]
        b_wt_s = w_tr[board_eids[b_order]]
        b_uniq, b_starts, b_counts = np.unique(b_rp_s, return_index=True, return_counts=True)
        for p, s, c in zip(b_uniq.tolist(), b_starts.tolist(), b_counts.tolist()):
            med_wait = float(np.median(b_wt_s[s : s + c]))
            if math.isfinite(med_wait) and med_wait > 0.0:
                board_hw[int(p)] = 2.0 * med_wait

    meta: dict[int, dict[str, Any]] = {}
    for p_raw, s, c in zip(uniq_rpids.tolist(), split_starts.tolist(), counts.tolist()):
        pid = int(p_raw)
        seg_eids = sorted_eids[s : s + c].astype(np.int32)
        is_metro = bool(np.any(layers[seg_eids] == int(EdgeLayer.METRO_RIDE)))
        mode: Literal["bus", "metro"] = "metro" if is_metro else "bus"

        if pattern_headway_s is not None and pid in pattern_headway_s:
            hw = float(pattern_headway_s[pid])
            if not math.isfinite(hw) or hw <= 0.0:
                raise ValueError(
                    f"pattern_headway_s[{pid}] must be finite and > 0, got {pattern_headway_s[pid]!r}"
                )
            src: HeadwaySourceLabel = (
                pattern_headway_source[pid]
                if (pattern_headway_source is not None and pid in pattern_headway_source)
                else "assumed"
            )
        elif pid in board_hw:
            hw = board_hw[pid]
            src = (
                pattern_headway_source[pid]
                if (pattern_headway_source is not None and pid in pattern_headway_source)
                else "gtfs"
            )
        else:
            hw = float(default_headway_s)
            src = (
                pattern_headway_source[pid]
                if (pattern_headway_source is not None and pid in pattern_headway_source)
                else "assumed"
            )

        if not math.isfinite(hw) or hw <= 0.0:
            hw = float(default_headway_s)
            src = "assumed"

        trips_per_hr = (3600.0 / hw) if (math.isfinite(hw) and hw > 0.0) else 0.0
        veh_cap = float(metro_vehicle_capacity if is_metro else bus_vehicle_capacity)
        cap_per_hr = max(0.0, veh_cap) * trips_per_hr

        meta[pid] = {
            "edge_ids": seg_eids,
            "mode": mode,
            "headway_s": hw,
            "headway_source": src,
            "trips_per_hr": trips_per_hr,
            "capacity_per_hr": cap_per_hr,
        }
    return meta


def accumulate_link_loads(
    bundle: GraphBundle,
    predecessors: np.ndarray,
    origin_nodes: np.ndarray,
    origin_demand: np.ndarray,
    *,
    active_weights_fwd: np.ndarray | None = None,
    max_hops: int = 1000,
) -> tuple[np.ndarray, float]:
    """Accumulate demand onto every traversed ``BUS_RIDE`` / ``METRO_RIDE`` edge.

    Uses ``np.add.at(edge_load, ride_edge_ids, demand)`` so overlapping segments
    accumulate correctly across origins while non-overlapping segments stay separate.

    ``predecessors`` comes from ``route_reverse_multisource`` on ``WALK_TRANSIT``:
    a predecessor entry ``pred[cur] = nxt`` corresponds to a forward edge ``cur -> nxt``.
    If provided, ``active_weights_fwd`` must be in forward CSR position order
    (as returned by ``build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=False)``).
    """
    n_edges = bundle.n_edges
    edge_load = np.zeros(n_edges, dtype=np.float64)
    if n_edges == 0 or bundle.n_nodes == 0:
        return edge_load, 0.0

    origins = np.asarray(origin_nodes, dtype=np.int32)
    demands = np.asarray(origin_demand, dtype=np.float64)
    pred = np.asarray(predecessors, dtype=np.int32)
    if origins.shape != demands.shape:
        raise ValueError("origin_nodes and origin_demand must share the same shape")
    if pred.shape[0] < bundle.n_nodes:
        raise ValueError("predecessors length must cover bundle.n_nodes")

    if active_weights_fwd is not None:
        w_fwd_csr = np.asarray(active_weights_fwd, dtype=np.float64)
        if w_fwd_csr.shape[0] != n_edges:
            raise ValueError("active_weights_fwd length must equal bundle.n_edges")
        use_edge_weights = False
    else:
        # Default WALK_TRANSIT edge weights indexed by edge_id.
        w_fwd_csr = np.minimum(bundle.w_walk, bundle.w_transit)
        use_edge_weights = True

    indptr = bundle.indptr
    indices = bundle.indices
    pos_to_eid = bundle.edge_id_of_csr_pos
    layers = bundle.layer
    ride_is_transit = (layers == int(EdgeLayer.BUS_RIDE)) | (layers == int(EdgeLayer.METRO_RIDE))

    # Aggregate duplicate origins once so each unique node is traced at most once.
    valid = (origins >= 0) & (origins < bundle.n_nodes) & np.isfinite(demands) & (demands > 0.0)
    if not np.any(valid):
        return edge_load, 0.0

    v_origins = origins[valid]
    v_demands = demands[valid]
    uniq_nodes, inv = np.unique(v_origins, return_inverse=True)
    node_demand = np.zeros(uniq_nodes.shape[0], dtype=np.float64)
    np.add.at(node_demand, inv, v_demands)

    # Cache shortest forward edge_id for each visited node in the predecessor tree.
    parent_edge_cache: np.ndarray = np.full(bundle.n_nodes, -2, dtype=np.int32)

    def _resolve_parent_edge(cur: int, nxt: int) -> int:
        cached = int(parent_edge_cache[cur])
        if cached != -2:
            return cached
        s = int(indptr[cur])
        e = int(indptr[cur + 1])
        best_eid = -1
        best_w = math.inf
        for pos in range(s, e):
            if int(indices[pos]) != nxt:
                continue
            eid = int(pos_to_eid[pos])
            w = float(w_fwd_csr[eid] if use_edge_weights else w_fwd_csr[pos])
            if math.isfinite(w) and w < best_w:
                best_w = w
                best_eid = eid
        parent_edge_cache[cur] = best_eid
        return best_eid

    riders_using_transit = 0.0
    for start_node_raw, dem_raw in zip(uniq_nodes.tolist(), node_demand.tolist()):
        dem = float(dem_raw)
        if dem <= 0.0:
            continue
        cur = int(start_node_raw)
        ride_eids: list[int] = []
        visited: set[int] = set()
        for _ in range(max_hops):
            nxt = int(pred[cur])
            if nxt < 0 or nxt >= bundle.n_nodes or cur in visited:
                break
            visited.add(cur)
            eid = _resolve_parent_edge(cur, nxt)
            if eid >= 0 and bool(ride_is_transit[eid]):
                ride_eids.append(eid)
            cur = nxt
        if ride_eids:
            ride_arr = np.asarray(ride_eids, dtype=np.int32)
            np.add.at(edge_load, ride_arr, dem)
            riders_using_transit += dem

    return edge_load, riders_using_transit


def compute_network_crowding(
    bundle: GraphBundle,
    base_predecessors: np.ndarray,
    scen_predecessors: np.ndarray,
    origin_nodes: np.ndarray,
    origin_demand: np.ndarray,
    *,
    base_weights_fwd: np.ndarray | None = None,
    scen_weights_fwd: np.ndarray | None = None,
    background_occupancy: float = DEFAULT_BACKGROUND_OCCUPANCY,
    crowding_pctile: float = DEFAULT_CROWDING_PCTILE,
    amber_threshold: float = DEFAULT_CROWDING_AMBER,
    red_threshold: float = DEFAULT_CROWDING_RED,
    bus_vehicle_capacity: float = DEFAULT_BUS_VEHICLE_CAPACITY,
    metro_vehicle_capacity: float = DEFAULT_METRO_VEHICLE_CAPACITY,
    default_headway_s: float = DEFAULT_HEADWAY_S,
    pattern_headway_s: dict[int, float] | None = None,
    pattern_headway_source: dict[int, HeadwaySourceLabel] | None = None,
    sourced_peak_hr_ridership: float | None = None,
    max_hops: int = 1000,
) -> NetworkCrowdingResult:
    """Compute per-pattern link-load crowding (max & p95 segment) across baseline and scenario."""
    t0 = time.perf_counter()

    dem_arr = np.maximum(np.asarray(origin_demand, dtype=np.float64), 0.0)
    total_origin_demand = float(np.sum(dem_arr[np.isfinite(dem_arr)]))

    base_edge_load, base_riders = accumulate_link_loads(
        bundle,
        base_predecessors,
        origin_nodes,
        dem_arr,
        active_weights_fwd=base_weights_fwd,
        max_hops=max_hops,
    )
    scen_edge_load, _scen_riders = accumulate_link_loads(
        bundle,
        scen_predecessors,
        origin_nodes,
        dem_arr,
        active_weights_fwd=scen_weights_fwd,
        max_hops=max_hops,
    )

    meta = extract_pattern_metadata(
        bundle,
        bus_vehicle_capacity=bus_vehicle_capacity,
        metro_vehicle_capacity=metro_vehicle_capacity,
        default_headway_s=default_headway_s,
        pattern_headway_s=pattern_headway_s,
        pattern_headway_source=pattern_headway_source,
    )

    pctile = float(np.clip(crowding_pctile, 0.0, 100.0))
    rows: list[PatternCrowdingRow] = []
    n_base_red = 0
    n_scen_red = 0
    n_scen_amber = 0
    n_gtfs = 0
    n_assumed = 0
    max_base_ratio = 0.0
    max_scen_ratio = 0.0

    for pid in sorted(meta.keys()):
        info = meta[pid]
        eids: np.ndarray = info["edge_ids"]
        cap = float(info["capacity_per_hr"])
        hw_src: HeadwaySourceLabel = info["headway_source"]
        if hw_src == "gtfs":
            n_gtfs += 1
        else:
            n_assumed += 1

        b_seg = base_edge_load[eids]
        s_seg = scen_edge_load[eids]

        b_max_idx = int(np.argmax(b_seg))
        s_max_idx = int(np.argmax(s_seg))
        b_max_load = float(b_seg[b_max_idx])
        s_max_load = float(s_seg[s_max_idx])
        b_p95_load = float(np.percentile(b_seg, pctile))
        s_p95_load = float(np.percentile(s_seg, pctile))

        b_total, b_ratio = compute_load_ratio(b_max_load, cap, background_occupancy=background_occupancy)
        s_total, s_ratio = compute_load_ratio(s_max_load, cap, background_occupancy=background_occupancy)
        _bp95_tot, b_p95_ratio = compute_load_ratio(b_p95_load, cap, background_occupancy=background_occupancy)
        _sp95_tot, s_p95_ratio = compute_load_ratio(s_p95_load, cap, background_occupancy=background_occupancy)

        b_stat = crowding_status(b_ratio, amber_threshold=amber_threshold, red_threshold=red_threshold)
        s_stat = crowding_status(s_ratio, amber_threshold=amber_threshold, red_threshold=red_threshold)

        if b_stat == "red":
            n_base_red += 1
        if s_stat == "red":
            n_scen_red += 1
        elif s_stat == "amber":
            n_scen_amber += 1

        if b_ratio > max_base_ratio:
            max_base_ratio = b_ratio
        if s_ratio > max_scen_ratio:
            max_scen_ratio = s_ratio

        rows.append(
            PatternCrowdingRow(
                route_pattern_id=pid,
                mode=info["mode"],
                n_segments=int(eids.size),
                headway_s=float(info["headway_s"]),
                headway_source=hw_src,
                trips_per_hr=float(info["trips_per_hr"]),
                capacity_per_hr=cap,
                base_max_segment_load=b_max_load,
                base_p95_segment_load=b_p95_load,
                scen_max_segment_load=s_max_load,
                scen_p95_segment_load=s_p95_load,
                delta_segment_load=s_max_load - b_max_load,
                base_total_load=b_total,
                scen_total_load=s_total,
                base_ratio=b_ratio,
                scen_ratio=s_ratio,
                base_p95_ratio=b_p95_ratio,
                scen_p95_ratio=s_p95_ratio,
                base_status=b_stat,
                scen_status=s_stat,
                status=s_stat,
                busiest_base_edge_id=int(eids[b_max_idx]) if b_max_load > 0.0 else -1,
                busiest_scen_edge_id=int(eids[s_max_idx]) if s_max_load > 0.0 else -1,
            )
        )

    n_patterns = len(rows)
    base_red_share = (n_base_red / n_patterns) if n_patterns > 0 else 0.0
    scen_red_share = (n_scen_red / n_patterns) if n_patterns > 0 else 0.0
    cal = check_demand_calibration(base_riders, sourced_peak_hr_ridership)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return NetworkCrowdingResult(
        patterns=rows,
        base_edge_load=base_edge_load,
        scen_edge_load=scen_edge_load,
        total_base_riders_per_hr=base_riders,
        total_origin_demand_per_hr=total_origin_demand,
        calibration=cal,
        calibration_status=cal.calibration_status,
        baseline_red_count=n_base_red,
        baseline_red_share=base_red_share,
        baseline_red_gate_passed=base_red_share < BASELINE_RED_SHARE_GATE,
        scenario_red_count=n_scen_red,
        scenario_amber_count=n_scen_amber,
        scenario_red_share=scen_red_share,
        max_base_ratio=max_base_ratio,
        max_scen_ratio=max_scen_ratio,
        background_occupancy=float(background_occupancy),
        crowding_pctile=pctile,
        amber_threshold=float(amber_threshold),
        red_threshold=float(red_threshold),
        n_patterns_gtfs_headway=n_gtfs,
        n_patterns_assumed_headway=n_assumed,
        timing_ms=elapsed_ms,
    )
