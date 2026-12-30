"""Track 3 Core unit & property tests for link-load network crowding (Change Order v2)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from anvexa.graph.csr_engine import build_view_weights, compile_csr_bundle
from anvexa.graph.multimodal import EdgeLayer, ModeView, TransitPattern, build_multimodal_graph
from anvexa.graph.router import MIN_ROUTE_LIMIT_S, route_reverse_multisource
from anvexa.metrics.corridor_crowding import (
    BASELINE_RED_SHARE_GATE,
    accumulate_link_loads,
    check_demand_calibration,
    compute_load_ratio,
    compute_network_crowding,
    crowding_status,
)


def _make_corridor_bundle(*, headway_s: float = 600.0):
    """Build a 3-stop single bus route S0 -> S1 -> S2 with no fast walking shortcut."""
    street_edges = [
        {"u": 0, "v": 1, "len_m": 5000.0, "walk_s": 5000.0, "vehicle_s": 500.0},
        {"u": 1, "v": 2, "len_m": 5000.0, "walk_s": 5000.0, "vehicle_s": 500.0},
    ]
    pat = TransitPattern(
        route_pattern_id=10,
        stop_nodes=[0, 1, 2],
        ride_times_s=[120.0, 120.0],
        headway_s=headway_s,
        is_metro=False,
        seg_road_edges=[[0], [2]],
    )
    edges = build_multimodal_graph(3, street_edges, transit_patterns=[pat])
    bundle = compile_csr_bundle(edges)
    ride_eids = np.flatnonzero(bundle.layer == int(EdgeLayer.BUS_RIDE))
    assert ride_eids.size == 2
    return bundle, ride_eids


def _make_reroute_bundle():
    """Two-corridor network where blocking corridor 0 reroutes demand onto corridor 1."""
    street_edges = [
        # Long slow walk fallback so transit dominates when open
        {"u": 0, "v": 1, "len_m": 8000.0, "walk_s": 8000.0, "vehicle_s": 600.0},
        {"u": 1, "v": 2, "len_m": 8000.0, "walk_s": 8000.0, "vehicle_s": 600.0},
        {"u": 0, "v": 3, "len_m": 8000.0, "walk_s": 8000.0, "vehicle_s": 600.0},
        {"u": 3, "v": 2, "len_m": 8000.0, "walk_s": 8000.0, "vehicle_s": 600.0},
    ]
    # Road edge 0 is street edge (0->1, walk) etc; identify bus ride edges via route_pattern_id.
    pat_a = TransitPattern(
        route_pattern_id=0,
        stop_nodes=[0, 1, 2],
        ride_times_s=[100.0, 100.0],
        headway_s=600.0,  # 6 trips/hr -> cap 360/hr
        is_metro=False,
    )
    pat_b = TransitPattern(
        route_pattern_id=1,
        stop_nodes=[0, 3, 2],
        ride_times_s=[200.0, 200.0],
        headway_s=600.0,  # 6 trips/hr -> cap 360/hr
        is_metro=False,
    )
    edges = build_multimodal_graph(4, street_edges, transit_patterns=[pat_a, pat_b])
    return compile_csr_bundle(edges)


def _make_n_pattern_bundle(n_patterns: int, *, headway_s: float = 600.0):
    """Build n_patterns independent single-segment bus patterns feeding node 0."""
    street_edges = [
        {"u": i + 1, "v": 0, "len_m": 9000.0, "walk_s": 9000.0, "vehicle_s": 900.0}
        for i in range(n_patterns)
    ]
    patterns = [
        TransitPattern(
            route_pattern_id=i,
            stop_nodes=[i + 1, 0],
            ride_times_s=[100.0],
            headway_s=headway_s,
            is_metro=False,
        )
        for i in range(n_patterns)
    ]
    edges = build_multimodal_graph(n_patterns + 1, street_edges, transit_patterns=patterns)
    return compile_csr_bundle(edges)


def test_link_load_distinguishes_non_overlapping_vs_overlapping_segments() -> None:
    """Origin A rides both segments; origin B rides only segment 2 (strictly NO route-sum)."""
    bundle, ride_eids = _make_corridor_bundle(headway_s=600.0)  # 6 trips/hr * 60 = 360 cap/hr
    seg01, seg12 = int(ride_eids[0]), int(ride_eids[1])

    base_rw = build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=True)
    base_fw = build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=False)
    route = route_reverse_multisource(bundle, [2], base_rw, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=True)

    origin_nodes = np.array([0, 1], dtype=np.int32)
    origin_demand = np.array([30.0, 20.0], dtype=np.float64)

    res = compute_network_crowding(
        bundle,
        route.predecessors,
        route.predecessors,
        origin_nodes,
        origin_demand,
        base_weights_fwd=base_fw,
        scen_weights_fwd=base_fw,
        background_occupancy=0.6,
        crowding_pctile=95.0,
    )

    assert len(res.patterns) == 1
    row = res.patterns[0]
    assert res.base_edge_load[seg01] == pytest.approx(30.0)
    assert res.base_edge_load[seg12] == pytest.approx(50.0)
    assert row.base_max_segment_load == pytest.approx(50.0)
    assert row.scen_max_segment_load == pytest.approx(50.0)
    assert row.base_p95_segment_load == pytest.approx(np.percentile([30.0, 50.0], 95.0))
    assert row.capacity_per_hr == pytest.approx(360.0)
    assert row.base_ratio == pytest.approx((0.6 * 360.0 + 50.0) / 360.0)
    assert row.scen_ratio == pytest.approx(row.base_ratio)
    assert row.headway_source == "gtfs"
    assert row.busiest_base_edge_id == seg12
    assert res.total_base_riders_per_hr == pytest.approx(50.0)


def test_duplicate_origins_accumulate_via_add_at() -> None:
    """Two origins sharing the same snap node both contribute full demand."""
    bundle, ride_eids = _make_corridor_bundle()
    base_rw = build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=True)
    base_fw = build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=False)
    route = route_reverse_multisource(bundle, [2], base_rw, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=True)

    loads, riders = accumulate_link_loads(
        bundle,
        route.predecessors,
        np.array([0, 0, 1], dtype=np.int32),
        np.array([15.0, 25.0, 10.0], dtype=np.float64),
        active_weights_fwd=base_fw,
    )
    assert loads[int(ride_eids[0])] == pytest.approx(40.0)
    assert loads[int(ride_eids[1])] == pytest.approx(50.0)
    assert riders == pytest.approx(50.0)


def test_reroute_shifts_load_between_patterns() -> None:
    """Closing pattern 0 shifts assigned link load cleanly onto pattern 1."""
    bundle = _make_reroute_bundle()
    disabled = bundle.route_pattern_id == 0

    base_rw = build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=True)
    base_fw = build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=False)
    scen_rw = build_view_weights(bundle, ModeView.WALK_TRANSIT, disabled_edges=disabled, reverse=True)
    scen_fw = build_view_weights(bundle, ModeView.WALK_TRANSIT, disabled_edges=disabled, reverse=False)

    base_route = route_reverse_multisource(bundle, [2], base_rw, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=True)
    scen_route = route_reverse_multisource(bundle, [2], scen_rw, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=True)

    res = compute_network_crowding(
        bundle,
        base_route.predecessors,
        scen_route.predecessors,
        np.array([0], dtype=np.int32),
        np.array([180.0], dtype=np.float64),
        base_weights_fwd=base_fw,
        scen_weights_fwd=scen_fw,
        background_occupancy=0.6,
    )
    by_id = {p.route_pattern_id: p for p in res.patterns}
    # Baseline uses faster pattern 0 (cap 360): 0.6*360 + 180 = 396 -> 1.10 red.
    assert by_id[0].base_max_segment_load == pytest.approx(180.0)
    assert by_id[0].base_status == "red"
    assert by_id[1].base_max_segment_load == pytest.approx(0.0)
    assert by_id[1].base_status == "green"
    # Scenario reroutes onto pattern 1: pattern 0 drops to 0.60 green, pattern 1 jumps to 1.10 red.
    assert by_id[0].scen_max_segment_load == pytest.approx(0.0)
    assert by_id[0].scen_status == "green"
    assert by_id[1].scen_max_segment_load == pytest.approx(180.0)
    assert by_id[1].scen_status == "red"
    assert by_id[1].delta_segment_load == pytest.approx(180.0)


@settings(max_examples=80, deadline=None)
@given(
    d0=st.floats(min_value=0.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    d1=st.floats(min_value=0.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    bg=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_doubling_demand_never_lowers_any_ratio(d0: float, d1: float, bg: float) -> None:
    """Property: doubling demand never decreases base_ratio, scen_ratio, or p95 ratios."""
    bundle, _ride_eids = _make_corridor_bundle(headway_s=600.0)
    base_rw = build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=True)
    base_fw = build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=False)
    route = route_reverse_multisource(bundle, [2], base_rw, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=True)

    origin_nodes = np.array([0, 1], dtype=np.int32)
    dem1 = np.array([d0, d1], dtype=np.float64)
    dem2 = dem1 * 2.0

    r1 = compute_network_crowding(
        bundle,
        route.predecessors,
        route.predecessors,
        origin_nodes,
        dem1,
        base_weights_fwd=base_fw,
        scen_weights_fwd=base_fw,
        background_occupancy=bg,
    )
    r2 = compute_network_crowding(
        bundle,
        route.predecessors,
        route.predecessors,
        origin_nodes,
        dem2,
        base_weights_fwd=base_fw,
        scen_weights_fwd=base_fw,
        background_occupancy=bg,
    )
    for p1, p2 in zip(r1.patterns, r2.patterns):
        assert p2.base_ratio >= p1.base_ratio - 1e-12
        assert p2.scen_ratio >= p1.scen_ratio - 1e-12
        assert p2.base_p95_ratio >= p1.base_p95_ratio - 1e-12
        assert p2.scen_p95_ratio >= p1.scen_p95_ratio - 1e-12


def test_zero_and_negative_capacity_handled_safely() -> None:
    tot0, r0 = compute_load_ratio(0.0, 0.0, background_occupancy=0.6)
    assert tot0 == 0.0 and r0 == 0.0
    assert crowding_status(r0) == "green"

    tot1, r1 = compute_load_ratio(10.0, 0.0, background_occupancy=0.6)
    assert tot1 == 10.0 and math.isinf(r1)
    assert crowding_status(r1) == "red"

    tot2, r2 = compute_load_ratio(5.0, -50.0, background_occupancy=0.6)
    assert tot2 == 5.0 and math.isinf(r2)
    assert crowding_status(r2) == "red"

    # Boundary threshold checks
    assert crowding_status(0.85) == "green"
    assert crowding_status(0.8501) == "amber"
    assert crowding_status(1.0) == "amber"
    assert crowding_status(1.0001) == "red"


def test_baseline_red_share_gate_flag() -> None:
    """Gate requires baseline_red_share < 0.10 strictly."""
    bundle10 = _make_n_pattern_bundle(10, headway_s=600.0)  # cap 360/hr; red when load > 144 (with bg=0.6)
    base_rw = build_view_weights(bundle10, ModeView.WALK_TRANSIT, reverse=True)
    base_fw = build_view_weights(bundle10, ModeView.WALK_TRANSIT, reverse=False)
    route = route_reverse_multisource(bundle10, [0], base_rw, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=True)
    origins = np.arange(1, 11, dtype=np.int32)

    # 0/10 red -> PASS
    dem_pass = np.full(10, 10.0, dtype=np.float64)
    r_pass = compute_network_crowding(
        bundle10, route.predecessors, route.predecessors, origins, dem_pass,
        base_weights_fwd=base_fw, scen_weights_fwd=base_fw,
    )
    assert r_pass.baseline_red_count == 0
    assert r_pass.baseline_red_share == pytest.approx(0.0)
    assert r_pass.baseline_red_gate_passed is True

    # 1/10 = 0.10 -> FAIL (strictly < 0.10)
    dem_fail = np.full(10, 10.0, dtype=np.float64)
    dem_fail[0] = 200.0
    r_fail = compute_network_crowding(
        bundle10, route.predecessors, route.predecessors, origins, dem_fail,
        base_weights_fwd=base_fw, scen_weights_fwd=base_fw,
    )
    assert r_fail.baseline_red_count == 1
    assert r_fail.baseline_red_share == pytest.approx(BASELINE_RED_SHARE_GATE)
    assert r_fail.baseline_red_gate_passed is False

    # 1/11 = 0.0909 < 0.10 -> PASS
    bundle11 = _make_n_pattern_bundle(11, headway_s=600.0)
    rw11 = build_view_weights(bundle11, ModeView.WALK_TRANSIT, reverse=True)
    fw11 = build_view_weights(bundle11, ModeView.WALK_TRANSIT, reverse=False)
    rt11 = route_reverse_multisource(bundle11, [0], rw11, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=True)
    dem11 = np.full(11, 10.0, dtype=np.float64)
    dem11[0] = 200.0
    r11 = compute_network_crowding(
        bundle11, rt11.predecessors, rt11.predecessors, np.arange(1, 12, dtype=np.int32), dem11,
        base_weights_fwd=fw11, scen_weights_fwd=fw11,
    )
    assert r11.baseline_red_count == 1
    assert r11.baseline_red_share < BASELINE_RED_SHARE_GATE
    assert r11.baseline_red_gate_passed is True


def test_calibration_check_helper() -> None:
    # Unsourced -> uncalibrated
    assert check_demand_calibration(120000.0, None).calibration_status == "uncalibrated"
    assert check_demand_calibration(120000.0, 0.0).calibration_status == "uncalibrated"
    assert check_demand_calibration(0.0, 120000.0).calibration_status == "uncalibrated"

    # Pune uncalibrated example: 343,029 vs ~130,000 peak/hr -> 2.64x (> 2x) -> uncalibrated
    pune_over = check_demand_calibration(343028.7, 130000.0)
    assert pune_over.calibration_status == "uncalibrated"
    assert pune_over.ratio_to_sourced == pytest.approx(343028.7 / 130000.0)

    # Below 0.5x -> uncalibrated
    assert check_demand_calibration(50000.0, 130000.0).calibration_status == "uncalibrated"

    # Within [0.5x, 2.0x] -> calibrated
    assert check_demand_calibration(130000.0, 130000.0).calibration_status == "calibrated"
    assert check_demand_calibration(260000.0, 130000.0).calibration_status == "calibrated"
    assert check_demand_calibration(65000.0, 130000.0).calibration_status == "calibrated"


def test_headway_source_tagging_and_override() -> None:
    bundle, _ride_eids = _make_corridor_bundle(headway_s=600.0)
    base_rw = build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=True)
    base_fw = build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=False)
    route = route_reverse_multisource(bundle, [2], base_rw, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=True)

    # Override as assumed
    res = compute_network_crowding(
        bundle,
        route.predecessors,
        route.predecessors,
        np.array([0], dtype=np.int32),
        np.array([10.0], dtype=np.float64),
        base_weights_fwd=base_fw,
        scen_weights_fwd=base_fw,
        pattern_headway_s={10: 900.0},
        pattern_headway_source={10: "assumed"},
    )
    assert res.patterns[0].headway_source == "assumed"
    assert res.patterns[0].headway_s == pytest.approx(900.0)
    assert res.n_patterns_assumed_headway == 1
    assert res.n_patterns_gtfs_headway == 0


def test_no_hardcoded_city_or_epsg_in_corridor_crowding() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    src = (repo_root / "backend" / "src" / "anvexa" / "metrics" / "corridor_crowding.py").read_text(encoding="utf-8")
    assert re.search(r"EPSG\s*:", src, re.IGNORECASE) is None
    for forbidden in ("pune", "surat", "pmpml", "mutha", "swargate", "khadakwasla"):
        assert forbidden not in src.lower()
