"""Wave 2 tests: T21 bus short-turn extensions & T24 arterial-skeleton betweenness."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from anvexa.graph import (
    EdgeFlag,
    EdgeLayer,
    ModeView,
    TransitPattern,
    build_multimodal_graph,
    build_view_weights,
    compile_csr_bundle,
)
from anvexa.metrics import compute_arterial_edge_betweenness
from anvexa.recovery import (
    BusShortTurnExtension,
    compute_bus_short_turn_extensions,
)


def _make_bus_detour_graph(*, include_detour_open: bool, include_len_m: bool = True):
    """Build a small multimodal graph with a bus corridor 0->1 and optional detour 0->2->1."""
    street = [
        # Direct road 0 <-> 1 (will be blocked)
        {
            "u": 0,
            "v": 1,
            "walk_s": 500.0,
            "vehicle_s": 60.0,
            "len_m": 400.0 if include_len_m else 0.0,
            "osm_way_id": 100,
        },
        # Alternate detour 0 <-> 2 <-> 1 (800m total, 120s total)
        {
            "u": 0,
            "v": 2,
            "walk_s": 500.0,
            "vehicle_s": 60.0,
            "len_m": 400.0 if include_len_m else 0.0,
            "osm_way_id": 200,
        },
        {
            "u": 2,
            "v": 1,
            "walk_s": 500.0,
            "vehicle_s": 60.0,
            "len_m": 400.0 if include_len_m else 0.0,
            "osm_way_id": 201,
        },
    ]
    # Add bus pattern 7 from stop 0 -> stop 1 mapped to direct road edges (osm_way_id 100).
    # In build_multimodal_graph, street edge 0 adds: walk(0,1)=0, walk(1,0)=1, veh(0,1)=2, veh(1,0)=3
    pat = TransitPattern(
        route_pattern_id=7,
        stop_nodes=[0, 1],
        ride_times_s=[80.0],
        headway_s=300.0,
        seg_road_edges=[[2, 3]],
    )
    bundle = compile_csr_bundle(build_multimodal_graph(3, street, transit_patterns=[pat]))

    disabled = np.zeros(bundle.n_edges, dtype=bool)
    # Block direct road (osm_way_id == 100)
    disabled[bundle.osm_way_id == 100] = True
    if not include_detour_open:
        # Also block detour roads so stop 0 and stop 1 are islanded on the scenario vehicle graph
        disabled[bundle.osm_way_id == 200] = True
        disabled[bundle.osm_way_id == 201] = True

    scen_veh_w = build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=disabled, reverse=False)
    # Note: build_view_weights propagates disabled bus edges inside CSR weights; also mark them in blocked mask
    blocked_with_bus = disabled.copy()
    blocked_with_bus[bundle.layer == int(EdgeLayer.BUS_RIDE)] = True
    return bundle, blocked_with_bus, scen_veh_w


def test_bus_short_turn_finds_detour_on_open_scenario_graph() -> None:
    bundle, blocked, scen_veh_w = _make_bus_detour_graph(include_detour_open=True, include_len_m=True)
    exts = compute_bus_short_turn_extensions(bundle, blocked, scen_veh_w, max_detour_m=1500.0)
    assert len(exts) == 1
    ext = exts[0]
    assert isinstance(ext, BusShortTurnExtension)
    assert ext.route_pattern_id == 7
    assert ext.from_node == 0
    assert ext.to_node == 1
    assert ext.detour_dist_m == pytest.approx(800.0)
    assert ext.detour_time_s == pytest.approx(120.0)
    assert int(bundle.layer[ext.edge_id]) == int(EdgeLayer.BUS_RIDE)

    # Tighter distance bound rejects the 800m detour
    assert compute_bus_short_turn_extensions(bundle, blocked, scen_veh_w, max_detour_m=500.0) == []


def test_bus_short_turn_skips_when_islanded_and_never_uses_baseline() -> None:
    bundle, blocked, scen_veh_w = _make_bus_detour_graph(include_detour_open=False, include_len_m=True)
    # All scenario vehicle roads are blocked -> must return empty, never fall back to bundle.w_vehicle
    exts = compute_bus_short_turn_extensions(bundle, blocked, scen_veh_w, max_detour_m=5000.0)
    assert exts == []


def test_bus_short_turn_is_deterministic_and_fallback_time_bound() -> None:
    bundle, blocked, scen_veh_w = _make_bus_detour_graph(include_detour_open=True, include_len_m=False)
    r1 = compute_bus_short_turn_extensions(bundle, blocked, scen_veh_w, max_detour_m=1500.0)
    r2 = compute_bus_short_turn_extensions(bundle, blocked, scen_veh_w, max_detour_m=1500.0)
    assert r1 == r2
    assert len(r1) == 1
    assert r1[0].detour_time_s == pytest.approx(120.0)


def test_bus_short_turn_respects_max_extensions() -> None:
    street = [
        {"u": 0, "v": 1, "walk_s": 200.0, "vehicle_s": 50.0, "len_m": 400.0, "osm_way_id": 10},
        {"u": 0, "v": 2, "walk_s": 200.0, "vehicle_s": 40.0, "len_m": 300.0, "osm_way_id": 20},
        {"u": 2, "v": 1, "walk_s": 200.0, "vehicle_s": 40.0, "len_m": 300.0, "osm_way_id": 21},
    ]
    pats = [
        TransitPattern(route_pattern_id=p, stop_nodes=[0, 1], ride_times_s=[60.0], headway_s=300.0)
        for p in (3, 1, 2)
    ]
    bundle = compile_csr_bundle(build_multimodal_graph(3, street, transit_patterns=pats))
    blocked = np.zeros(bundle.n_edges, dtype=bool)
    blocked[bundle.osm_way_id == 10] = True
    blocked[bundle.layer == int(EdgeLayer.BUS_RIDE)] = True
    scen_w = build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=blocked, reverse=False)

    exts = compute_bus_short_turn_extensions(bundle, blocked, scen_w, max_detour_m=1500.0, max_extensions=2)
    assert len(exts) == 2
    assert [e.route_pattern_id for e in exts] == [1, 2]


def test_arterial_betweenness_skeleton_only_and_deterministic() -> None:
    # Build a barbell of two arterial triangles joined by a river bridge (osm_way_id 999),
    # plus a short slow local street and a bus pattern that MUST be excluded from the skeleton.
    street = [
        # Left triangle (long arterial segments)
        {"u": 0, "v": 1, "walk_s": 300.0, "vehicle_s": 30.0, "len_m": 300.0, "osm_way_id": 1},
        {"u": 1, "v": 2, "walk_s": 300.0, "vehicle_s": 30.0, "len_m": 300.0, "osm_way_id": 2},
        {"u": 0, "v": 2, "walk_s": 300.0, "vehicle_s": 30.0, "len_m": 300.0, "osm_way_id": 3},
        # Single river bridge connecting node 2 <-> node 3 (short, slow, but RIVER_BRIDGE!)
        {
            "u": 2,
            "v": 3,
            "walk_s": 80.0,
            "vehicle_s": 20.0,
            "len_m": 60.0,
            "osm_way_id": 999,
            "flags": int(EdgeFlag.BRIDGE | EdgeFlag.RIVER_BRIDGE),
        },
        # Right triangle (long arterial segments)
        {"u": 3, "v": 4, "walk_s": 300.0, "vehicle_s": 30.0, "len_m": 300.0, "osm_way_id": 4},
        {"u": 4, "v": 5, "walk_s": 300.0, "vehicle_s": 30.0, "len_m": 300.0, "osm_way_id": 5},
        {"u": 3, "v": 5, "walk_s": 300.0, "vehicle_s": 30.0, "len_m": 300.0, "osm_way_id": 6},
        # Short slow local lane 0 <-> 5 (would shortcut the bridge if wrongly included!)
        {"u": 0, "v": 5, "walk_s": 40.0, "vehicle_s": 10.0, "len_m": 40.0, "osm_way_id": 777},
    ]
    pat = TransitPattern(
        route_pattern_id=1,
        stop_nodes=[0, 5],
        ride_times_s=[5.0],
        headway_s=60.0,
    )
    bundle = compile_csr_bundle(build_multimodal_graph(6, street, transit_patterns=[pat]))

    r1 = compute_arterial_edge_betweenness(
        bundle, min_speed_mps=8.0, min_len_m=150.0, include_river_bridges=True, cutoff_s=3600.0
    )
    r2 = compute_arterial_edge_betweenness(
        bundle, min_speed_mps=8.0, min_len_m=150.0, include_river_bridges=True, cutoff_s=3600.0
    )
    assert r1 == r2
    assert len(r1) > 0

    gids = {r.group_id for r in r1}
    # Short local road way:777 must NOT be in the arterial skeleton
    assert "way:777" not in gids
    # Every edge returned must strictly be EdgeLayer.VEHICLE (no walk/bus/board/alight)
    for row in r1:
        for eid in row.edge_ids:
            assert int(bundle.layer[eid]) == int(EdgeLayer.VEHICLE)

    # River bridge way:999 MUST be ranked #1 betweenness bottleneck
    assert r1[0].group_id == "way:999"
    assert r1[0].is_river_bridge is True
    assert r1[0].betweenness > r1[1].betweenness
