"""Tests for flood-aware point-to-point citizen router (Task 3)."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h3
import numpy as np
import pytest

from anvexa import MIN_W
from anvexa.api.loader import load_live_snapshot
from anvexa.api.point_router import (
    RIDER_PROFILE_PARAMS,
    build_citizen_point_weights,
    route_citizen_point_to_point,
)
from anvexa.api.schemas import (
    CitizenPointRouteRequest,
    CitizenPointRouteResponse,
    FacilityItem,
    HexZone,
)
from anvexa.config import AssumptionsConfig, load_assumptions
from anvexa.graph.csr_engine import compile_csr_bundle
from anvexa.graph.multimodal import EdgeFlag, EdgeLayer, TransitPattern, build_multimodal_graph

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSUMPTIONS_PATH = REPO_ROOT / "backend" / "config" / "assumptions.default.json"
PUNE_SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshots" / "pune"

EXPECTED_PRIVACY_NOTE = "Coordinates are not stored or logged."


def _assumptions() -> AssumptionsConfig:
    return load_assumptions(ASSUMPTIONS_PATH)


def _hex_poly(lon: float, lat: float, delta: float = 0.002) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for k in range(6):
        ang = math.radians(60 * k + 30)
        pts.append((lon + delta * math.cos(ang), lat + delta * math.sin(ang)))
    pts.append(pts[0])
    return pts


def _make_live_from_graph(
    graph: Any,
    *,
    facilities: list[FacilityItem] | None = None,
    bridge_edge_ids: dict[str, list[int]] | None = None,
    way_to_edges: dict[int, list[int]] | None = None,
    is_underpass_edge: np.ndarray | None = None,
    flood_hand_m: np.ndarray | None = None,
    metro_stations: list[dict[str, Any]] | None = None,
    hex_ids: list[str] | None = None,
    hex_wards: list[str] | None = None,
    hex_zones: list[HexZone] | None = None,
    crs_epsg: int | None = None,
    snapshot_dir: Path | None = None,
) -> Any:
    if way_to_edges is None:
        wmap: dict[int, list[int]] = {}
        for eid, wid in enumerate(graph.osm_way_id.tolist()):
            if wid > 0:
                wmap.setdefault(int(wid), []).append(eid)
        way_to_edges = wmap
    if flood_hand_m is None:
        flood_hand_m = graph.hand_m.copy()
    if is_underpass_edge is None:
        is_underpass_edge = ((graph.flags & np.uint32(EdgeFlag.UNDERPASS)) != 0).astype(bool)
    node_lon = graph.node_xy[:, 0].astype(np.float64) if crs_epsg is None else None
    node_lat = graph.node_xy[:, 1].astype(np.float64) if crs_epsg is None else None
    facs = facilities or []
    return SimpleNamespace(
        snapshot_dir=snapshot_dir or Path("."),
        manifest={"city_id": "toy"},
        graph=graph,
        crs_epsg=crs_epsg,
        node_lon=node_lon,
        node_lat=node_lat,
        facilities=facs,
        fac_hand_m=np.full(len(facs), np.nan, dtype=np.float32),
        bridge_edge_ids=bridge_edge_ids or {},
        way_to_edges=way_to_edges,
        is_underpass_edge=is_underpass_edge,
        flood_hand_m=flood_hand_m,
        metro_stations=metro_stations or [],
        hex_ids=hex_ids or [],
        hex_wards=hex_wards or [],
        hex_zones=hex_zones or [],
        lock=threading.RLock(),
    )


def _call_router(
    live: Any,
    req: CitizenPointRouteRequest,
    *,
    stage_m: float = 0.0,
    discharge_cusecs: float = 0.0,
    blocked_bridge_ids: list[str] | None = None,
    blocked_edge_ids: list[int] | None = None,
    override_open_bridge_ids: list[str] | None = None,
    blocked_route_pattern_ids: list[str] | None = None,
    blocked_station_ids: list[str] | None = None,
    crowding_by_pattern: dict[str, str] | None = None,
    cut_off_hex_ids: list[str] | None = None,
    open_facilities: list[FacilityItem] | None = None,
    published_at: str | None = "2026-12-30T10:00:00Z",
    assumptions_hash: str = "abc123",
) -> CitizenPointRouteResponse:
    return route_citizen_point_to_point(
        live,
        _assumptions(),
        req=req,
        published_stage_m=stage_m,
        published_discharge_cusecs=discharge_cusecs,
        published_blocked_bridge_ids=blocked_bridge_ids or [],
        published_blocked_edge_ids=blocked_edge_ids or [],
        published_override_open_bridge_ids=override_open_bridge_ids or [],
        published_blocked_route_pattern_ids=blocked_route_pattern_ids or [],
        published_blocked_station_ids=blocked_station_ids or [],
        published_crowding_by_pattern=crowding_by_pattern or {},
        published_cut_off_hex_ids=cut_off_hex_ids or [],
        published_open_facilities=open_facilities,
        published_at=published_at,
        assumptions_hash=assumptions_hash,
    )


def test_rider_profile_params_exact_table() -> None:
    expected = {
        "fastest": dict(step_free=False, max_slope_pct=8.0, well_lit_safe=False, unlit_mult=1.0, unknown_lit_mult=1.0, walk_mult=1.0, transfer_mult=1.0, board_penalty_s=0.0, amber_mult=1.0, red_mult=1.0),
        "step_free": dict(step_free=True, max_slope_pct=8.0, well_lit_safe=False, unlit_mult=1.0, unknown_lit_mult=1.0, walk_mult=1.0, transfer_mult=1.0, board_penalty_s=0.0, amber_mult=1.0, red_mult=1.0),
        "safety_proxy": dict(step_free=False, max_slope_pct=8.0, well_lit_safe=True, unlit_mult=3.5, unknown_lit_mult=1.6, walk_mult=1.0, transfer_mult=1.0, board_penalty_s=0.0, amber_mult=1.0, red_mult=1.0),
        "woman": dict(step_free=False, max_slope_pct=8.0, well_lit_safe=True, unlit_mult=4.0, unknown_lit_mult=1.25, walk_mult=1.0, transfer_mult=1.3, board_penalty_s=0.0, amber_mult=1.15, red_mult=1.5),
        "senior": dict(step_free=True, max_slope_pct=5.0, well_lit_safe=False, unlit_mult=1.0, unknown_lit_mult=1.0, walk_mult=1.35, transfer_mult=1.35, board_penalty_s=120.0, amber_mult=1.3, red_mult=2.0),
        "pregnant": dict(step_free=True, max_slope_pct=4.0, well_lit_safe=False, unlit_mult=1.0, unknown_lit_mult=1.0, walk_mult=1.4, transfer_mult=1.4, board_penalty_s=150.0, amber_mult=1.6, red_mult=3.5),
        "child": dict(step_free=True, max_slope_pct=6.0, well_lit_safe=True, unlit_mult=2.2, unknown_lit_mult=1.0, walk_mult=1.2, transfer_mult=1.25, board_penalty_s=60.0, amber_mult=1.25, red_mult=2.2),
        "wheelchair": dict(step_free=True, max_slope_pct=5.0, well_lit_safe=False, unlit_mult=1.0, unknown_lit_mult=1.0, walk_mult=1.15, transfer_mult=1.2, board_penalty_s=60.0, amber_mult=1.2, red_mult=1.8),
    }
    assert set(RIDER_PROFILE_PARAMS.keys()) == set(expected.keys())
    for name, exp in expected.items():
        actual = RIDER_PROFILE_PARAMS[name]
        assert "non_main_mult" not in actual
        assert "nonMainMult" not in actual
        for k, v in exp.items():
            assert actual[k] == pytest.approx(v) if isinstance(v, float) else actual[k] == v


def test_weights_csr_alignment_dark_crowded_and_transit_penalties() -> None:
    # Deliberately add edges out of (u, v) order so edge_id != csr_pos!
    node_xy = np.array(
        [
            [73.850, 18.520],  # 0
            [73.852, 18.520],  # 1
            [73.854, 18.520],  # 2
            [73.856, 18.520],  # 3
        ],
        dtype=np.float64,
    )
    street_edges = [
        # edge inserted first has higher u so lexsort flips edge_id vs csr_pos
        {"u": 2, "v": 3, "len_m": 100.0, "walk_s": 100.0, "vehicle_s": 20.0, "flags": int(EdgeFlag.LIT), "osm_way_id": 300},
        {"u": 1, "v": 2, "len_m": 100.0, "walk_s": 100.0, "vehicle_s": 20.0, "flags": int(EdgeFlag.LIT), "osm_way_id": 200},
        {"u": 0, "v": 1, "len_m": 100.0, "walk_s": 100.0, "vehicle_s": 20.0, "flags": int(EdgeFlag.LIT), "osm_way_id": 100},
    ]
    pat = TransitPattern(
        route_pattern_id=7,
        stop_nodes=[0, 3],
        ride_times_s=[50.0],
        headway_s=120.0,
        is_metro=False,
    )
    edges = build_multimodal_graph(4, street_edges, transit_patterns=[pat], node_xy=node_xy)
    g = compile_csr_bundle(edges)
    # Confirm CSR order is genuinely permuted relative to edge_id
    assert not np.array_equal(g.edge_id_of_csr_pos, np.arange(g.n_edges))

    live = _make_live_from_graph(g)
    disabled = np.zeros(g.n_edges, dtype=bool)
    assump = _assumptions()

    def _edge_weight_by_pred(weights: np.ndarray, pred: Any) -> list[float]:
        out: list[float] = []
        for pos, eid in enumerate(g.edge_id_of_csr_pos.tolist()):
            if pred(eid):
                out.append(float(weights[pos]))
        return out

    # fastest: local_dark = 1.4x, local_crowded = 1.6x, no board penalty, amber/red = 1.0x
    w_fast = build_citizen_point_weights(
        live,
        assump,
        disabled_edges=disabled,
        profile="fastest",
        travel_mode="walk_transit",
        crowding_by_pattern={"7": "red"},
        local_dark_way_ids=[100],
        local_crowded_way_ids=[200],
    )
    assert w_fast.dtype == np.float64
    assert np.all(w_fast[np.isfinite(w_fast)] >= MIN_W)
    dark_w = _edge_weight_by_pred(w_fast, lambda e: g.layer[e] == EdgeLayer.WALK and g.osm_way_id[e] == 100)
    crowd_w = _edge_weight_by_pred(w_fast, lambda e: g.layer[e] == EdgeLayer.WALK and g.osm_way_id[e] == 200)
    normal_w = _edge_weight_by_pred(w_fast, lambda e: g.layer[e] == EdgeLayer.WALK and g.osm_way_id[e] == 300)
    bus_w = _edge_weight_by_pred(w_fast, lambda e: g.layer[e] == EdgeLayer.BUS_RIDE)
    board_w = _edge_weight_by_pred(w_fast, lambda e: g.layer[e] == EdgeLayer.BOARD)
    assert dark_w and all(math.isclose(x, 140.0) for x in dark_w)
    assert crowd_w and all(math.isclose(x, 160.0) for x in crowd_w)
    assert normal_w and all(math.isclose(x, 100.0) for x in normal_w)
    assert bus_w and all(math.isclose(x, 50.0) for x in bus_w)
    assert board_w and all(math.isclose(x, 60.0) for x in board_w)

    # safety_proxy: local_dark = 3.5x (well_lit_safe=True)
    w_safe = build_citizen_point_weights(
        live,
        assump,
        disabled_edges=disabled,
        profile="safety_proxy",
        travel_mode="walk_transit",
        crowding_by_pattern={},
        local_dark_way_ids=[100],
        local_crowded_way_ids=[],
    )
    safe_dark_w = _edge_weight_by_pred(w_safe, lambda e: g.layer[e] == EdgeLayer.WALK and g.osm_way_id[e] == 100)
    assert safe_dark_w and all(math.isclose(x, 350.0) for x in safe_dark_w)

    # pregnant: walk_mult=1.4, local_dark=1.4 (well_lit_safe=False), local_crowded=1.6*amber_mult(1.6),
    # board_penalty_s=150, red_mult=3.5
    w_preg = build_citizen_point_weights(
        live,
        assump,
        disabled_edges=disabled,
        profile="pregnant",
        travel_mode="walk_transit",
        crowding_by_pattern={"pattern:7": "red"},
        local_dark_way_ids=[100],
        local_crowded_way_ids=[200],
    )
    p_dark = _edge_weight_by_pred(w_preg, lambda e: g.layer[e] == EdgeLayer.WALK and g.osm_way_id[e] == 100)
    p_crowd = _edge_weight_by_pred(w_preg, lambda e: g.layer[e] == EdgeLayer.WALK and g.osm_way_id[e] == 200)
    p_bus = _edge_weight_by_pred(w_preg, lambda e: g.layer[e] == EdgeLayer.BUS_RIDE)
    p_board = _edge_weight_by_pred(w_preg, lambda e: g.layer[e] == EdgeLayer.BOARD)
    assert p_dark and all(math.isclose(x, 100.0 * 1.4 * 1.4) for x in p_dark)
    assert p_crowd and all(math.isclose(x, 100.0 * 1.4 * (1.6 * 1.6)) for x in p_crowd)
    assert p_bus and all(math.isclose(x, 50.0 * 3.5) for x in p_bus)
    assert p_board and all(math.isclose(x, 60.0 + 150.0) for x in p_board)

    # vehicle mode: only VEHICLE layer finite
    w_veh = build_citizen_point_weights(
        live,
        assump,
        disabled_edges=disabled,
        profile="pregnant",
        travel_mode="vehicle",
        crowding_by_pattern={"7": "red"},
        local_dark_way_ids=[100],
        local_crowded_way_ids=[200],
    )
    for pos, eid in enumerate(g.edge_id_of_csr_pos.tolist()):
        if g.layer[eid] == EdgeLayer.VEHICLE:
            assert math.isclose(w_veh[pos], 20.0)
        else:
            assert not np.isfinite(w_veh[pos])


def test_weights_step_free_drops_steps_and_steep_but_keeps_nan_slope() -> None:
    node_xy = np.array([[73.85, 18.52], [73.851, 18.52], [73.852, 18.52], [73.853, 18.52]], dtype=np.float64)
    street_edges = [
        {"u": 0, "v": 1, "len_m": 50.0, "walk_s": 40.0, "flags": int(EdgeFlag.STEPS), "slope_pct": 0.0, "osm_way_id": 1},
        {"u": 1, "v": 2, "len_m": 50.0, "walk_s": 40.0, "flags": 0, "slope_pct": 5.5, "osm_way_id": 2},
        {"u": 2, "v": 3, "len_m": 50.0, "walk_s": 40.0, "flags": 0, "slope_pct": float("nan"), "osm_way_id": 3},
    ]
    g = compile_csr_bundle(build_multimodal_graph(4, street_edges, node_xy=node_xy))
    live = _make_live_from_graph(g)
    w_senior = build_citizen_point_weights(
        live,
        _assumptions(),
        disabled_edges=np.zeros(g.n_edges, dtype=bool),
        profile="senior",  # step_free=True, max_slope_pct=5.0
        travel_mode="walk_transit",
        crowding_by_pattern={},
        local_dark_way_ids=[],
        local_crowded_way_ids=[],
    )
    by_way: dict[int, list[float]] = {}
    for pos, eid in enumerate(g.edge_id_of_csr_pos.tolist()):
        by_way.setdefault(int(g.osm_way_id[eid]), []).append(float(w_senior[pos]))
    assert all(not np.isfinite(x) for x in by_way[1])  # STEPS dropped
    assert all(not np.isfinite(x) for x in by_way[2])  # 5.5 > 5.0 dropped
    assert all(np.isfinite(x) for x in by_way[3])  # NaN slope kept!


def test_same_node_snap_returns_zero_cost_ok_and_gates_red_zone() -> None:
    node_xy = np.array([[73.850, 18.520], [73.852, 18.520]], dtype=np.float64)
    g = compile_csr_bundle(
        build_multimodal_graph(2, [{"u": 0, "v": 1, "len_m": 200.0, "walk_s": 160.0, "osm_way_id": 1}], node_xy=node_xy)
    )
    red_hex = h3.latlng_to_cell(18.520, 73.850, 9)
    live = _make_live_from_graph(g, hex_ids=[red_hex], hex_wards=["Ward A"])

    # Dry same-node
    res = _call_router(
        live,
        CitizenPointRouteRequest(origin_lat=18.520, origin_lon=73.850, dest_lat=18.520, dest_lon=73.850),
    )
    assert res.status == "ok"
    assert res.found is True
    assert res.reached_destination is True
    assert res.time_s == 0.0
    assert res.distance_m == 0.0
    assert res.path == [(73.850, 18.520)]
    assert res.legs == []
    assert res.privacy_note == EXPECTED_PRIVACY_NOTE

    # Same-node inside red zone gates unless allow_red_zone=True
    gated = _call_router(
        live,
        CitizenPointRouteRequest(origin_lat=18.520, origin_lon=73.850, dest_lat=18.520, dest_lon=73.850),
        cut_off_hex_ids=[red_hex],
    )
    assert gated.status == "confirm_red_zone"
    assert gated.found is False
    assert gated.requires_confirmation is True
    assert gated.red_zone_context is not None
    assert gated.red_zone_context.trigger == "dest_red_zone"


def test_flood_reroute_and_override_open_bridge() -> None:
    node_xy = np.array(
        [
            [73.850, 18.520],  # 0 start
            [73.852, 18.520],  # 1 end
            [73.851, 18.522],  # 2 flyover mid
        ],
        dtype=np.float64,
    )
    street_edges = [
        {"u": 0, "v": 1, "len_m": 200.0, "walk_s": 100.0, "hand_m": 2.0, "flags": int(EdgeFlag.RIVER_BRIDGE), "osm_way_id": 10},
        {"u": 0, "v": 2, "len_m": 250.0, "walk_s": 180.0, "hand_m": 15.0, "flags": int(EdgeFlag.DRY_FLYOVER), "osm_way_id": 20},
        {"u": 2, "v": 1, "len_m": 250.0, "walk_s": 180.0, "hand_m": 15.0, "flags": int(EdgeFlag.DRY_FLYOVER), "osm_way_id": 21},
    ]
    g = compile_csr_bundle(build_multimodal_graph(3, street_edges, node_xy=node_xy))
    bridge_eids = [eid for eid, wid in enumerate(g.osm_way_id.tolist()) if wid == 10]
    live = _make_live_from_graph(g, bridge_edge_ids={"br_low": bridge_eids})
    req = CitizenPointRouteRequest(origin_lat=18.520, origin_lon=73.850, dest_lat=18.520, dest_lon=73.852)

    # Flooded stage 5.0 closes br_low (HAND 2.0) -> must detour via node 2 (360s)
    detour = _call_router(live, req, stage_m=5.0, discharge_cusecs=60000.0)
    assert detour.status == "ok"
    assert detour.found is True
    assert detour.time_s == pytest.approx(360.0)
    assert detour.distance_m == pytest.approx(500.0)
    assert len(detour.path) == 3

    # Override re-opens br_low -> back to 100s direct path
    reopened = _call_router(live, req, stage_m=5.0, override_open_bridge_ids=["br_low"])
    assert reopened.status == "ok"
    assert reopened.time_s == pytest.approx(100.0)
    assert reopened.override_open_count == 1
    assert len(reopened.path) == 2

    # local_closed_way_ids closes way 10 -> forces detour even at dry stage
    local_detour = _call_router(
        live,
        CitizenPointRouteRequest(
            origin_lat=18.520,
            origin_lon=73.850,
            dest_lat=18.520,
            dest_lon=73.852,
            local_closed_way_ids=[10],
        ),
    )
    assert local_detour.status == "ok"
    assert local_detour.time_s == pytest.approx(360.0)


def test_transit_bus_propagation_and_metro_station_closures() -> None:
    node_xy = np.array(
        [
            [73.850, 18.520],  # 0
            [73.855, 18.520],  # 1
            [73.860, 18.520],  # 2
        ],
        dtype=np.float64,
    )
    street_edges = [
        {"u": 0, "v": 1, "len_m": 500.0, "walk_s": 400.0, "hand_m": 10.0, "osm_way_id": 1},
        {"u": 1, "v": 2, "len_m": 500.0, "walk_s": 400.0, "hand_m": 10.0, "osm_way_id": 2},
        # Road segment flooded at stage 3.0 that bus 10 uses
        {"u": 0, "v": 2, "len_m": 1000.0, "walk_s": 900.0, "hand_m": 2.0, "osm_way_id": 3},
    ]
    road_eid_low = 4  # edge u=0->v=2 in street_edges (2 walk edges each for 0-1 and 1-2)
    bus = TransitPattern(
        route_pattern_id=10,
        stop_nodes=[0, 2],
        ride_times_s=[60.0],
        headway_s=60.0,
        is_metro=False,
        seg_road_edges=[[road_eid_low]],
    )
    metro = TransitPattern(
        route_pattern_id=20,
        stop_nodes=[0, 2],
        ride_times_s=[40.0],
        headway_s=60.0,
        is_metro=True,
    )
    g = compile_csr_bundle(build_multimodal_graph(3, street_edges, transit_patterns=[bus, metro], node_xy=node_xy))
    # Verify road_eid_low really corresponds to way 3
    assert g.osm_way_id[road_eid_low] == 3

    metro_stations = [
        {
            "station_name": "Central UG",
            "stop_id": "M1",
            "node_id": 0,
            "lon": 73.850,
            "lat": 18.520,
            "hand_m": 2.5,
            "is_underground": True,
        },
        {
            "station_name": "East End",
            "stop_id": "M2",
            "node_id": 2,
            "lon": 73.860,
            "lat": 18.520,
            "hand_m": 12.0,
            "is_underground": False,
        },
    ]
    live = _make_live_from_graph(g, metro_stations=metro_stations)
    req = CitizenPointRouteRequest(origin_lat=18.520, origin_lon=73.850, dest_lat=18.520, dest_lon=73.860)

    # Dry: metro is fastest (30 board + 40 ride + MIN_W alight)
    dry = _call_router(live, req, stage_m=0.0, crowding_by_pattern={"20": "amber"})
    assert dry.status == "ok"
    assert dry.time_s == pytest.approx(70.0 + MIN_W, abs=1e-4)
    assert any(leg.mode == "metro" and leg.crowding == "amber" and leg.coords for leg in dry.legs)

    # Block metro station M1 only (dry): surface bus 10 stays open (30 + 60 + MIN_W)
    metro_blocked = _call_router(live, req, stage_m=0.0, blocked_station_ids=["M1"])
    assert metro_blocked.status == "ok"
    assert metro_blocked.time_s == pytest.approx(90.0 + MIN_W, abs=1e-4)
    assert any(leg.mode == "bus" for leg in metro_blocked.legs)

    # Stage 3.0 floods both underground metro portal (HAND 2.5) AND bus road segment (HAND 2.0) -> walk via node 1 (800s)
    both_flooded = _call_router(live, req, stage_m=3.0)
    assert both_flooded.status == "ok"
    assert both_flooded.time_s == pytest.approx(800.0)
    assert all(leg.mode == "walk" and leg.crowding is None for leg in both_flooded.legs)


def test_uncapped_dijkstra_succeeds_above_7200s() -> None:
    # A dry cross-city trip taking > 7200 s under a heavy rider profile must return status="ok", NOT "partial".
    node_xy = np.array([[73.850, 18.520], [73.900, 18.520]], dtype=np.float64)
    g = compile_csr_bundle(
        build_multimodal_graph(2, [{"u": 0, "v": 1, "len_m": 6000.0, "walk_s": 6000.0, "osm_way_id": 1}], node_xy=node_xy)
    )
    live = _make_live_from_graph(g)
    res = _call_router(
        live,
        CitizenPointRouteRequest(
            origin_lat=18.520,
            origin_lon=73.850,
            dest_lat=18.520,
            dest_lon=73.900,
            profile="pregnant",  # walk_mult=1.4 -> 8400 s > 7200 s
        ),
    )
    assert res.status == "ok"
    assert res.found is True
    assert res.reached_destination is True
    assert res.time_s == pytest.approx(8400.0)


def test_escaping_red_zone_does_not_confirm_but_crossing_other_red_hex_does() -> None:
    # Three distinct H3 res-9 cells along a line
    p0 = (18.520, 73.840)
    p1 = (18.520, 73.850)
    p2 = (18.520, 73.860)
    h0 = h3.latlng_to_cell(p0[0], p0[1], 9)
    h1 = h3.latlng_to_cell(p1[0], p1[1], 9)
    h2 = h3.latlng_to_cell(p2[0], p2[1], 9)
    assert len({h0, h1, h2}) == 3

    node_xy = np.array([[p0[1], p0[0]], [p1[1], p1[0]], [p2[1], p2[0]]], dtype=np.float64)
    street_edges = [
        {"u": 0, "v": 1, "len_m": 1000.0, "walk_s": 800.0, "osm_way_id": 1},
        {"u": 1, "v": 2, "len_m": 1000.0, "walk_s": 800.0, "osm_way_id": 2},
    ]
    g = compile_csr_bundle(build_multimodal_graph(3, street_edges, node_xy=node_xy))
    live = _make_live_from_graph(
        g,
        hex_ids=[h0, h1, h2],
        hex_wards=["OriginWard", "MidWard", "SafeWard"],
    )

    # Escape from red h0 -> safe h1: NO confirmation prompt!
    escape = _call_router(
        live,
        CitizenPointRouteRequest(origin_lat=p0[0], origin_lon=p0[1], dest_lat=p1[0], dest_lon=p1[1]),
        cut_off_hex_ids=[h0],
    )
    assert escape.status == "ok"
    assert escape.found is True
    assert escape.requires_confirmation is False
    assert escape.origin_in_red_zone is True
    assert escape.dest_in_red_zone is False
    assert escape.path_crosses_red_zone is True

    # Safe h0 -> safe h2 crossing red h1: triggers path_enters_red_zone!
    cross = _call_router(
        live,
        CitizenPointRouteRequest(origin_lat=p0[0], origin_lon=p0[1], dest_lat=p2[0], dest_lon=p2[1]),
        cut_off_hex_ids=[h1],
    )
    assert cross.status == "confirm_red_zone"
    assert cross.found is False
    assert cross.requires_confirmation is True
    assert cross.path_crosses_red_zone is True
    assert cross.red_zone_context is not None
    assert cross.red_zone_context.trigger == "path_enters_red_zone"
    assert cross.red_zone_context.ward == "MidWard"

    # Priority: dest_red_zone beats path_enters_red_zone
    dest_red = _call_router(
        live,
        CitizenPointRouteRequest(origin_lat=p0[0], origin_lon=p0[1], dest_lat=p2[0], dest_lon=p2[1]),
        cut_off_hex_ids=[h1, h2],
    )
    assert dest_red.status == "confirm_red_zone"
    assert dest_red.red_zone_context is not None
    assert dest_red.red_zone_context.trigger == "dest_red_zone"

    # allow_red_zone=True bypasses gate
    forced = _call_router(
        live,
        CitizenPointRouteRequest(origin_lat=p0[0], origin_lon=p0[1], dest_lat=p2[0], dest_lon=p2[1], allow_red_zone=True),
        cut_off_hex_ids=[h1, h2],
    )
    assert forced.status == "ok"
    assert forced.found is True
    assert forced.dest_in_red_zone is True
    assert forced.path_crosses_red_zone is True


def test_closed_facility_and_closed_metro_trigger_confirmation() -> None:
    node_xy = np.array([[73.850, 18.520], [73.855, 18.520]], dtype=np.float64)
    g = compile_csr_bundle(
        build_multimodal_graph(2, [{"u": 0, "v": 1, "len_m": 500.0, "walk_s": 400.0, "osm_way_id": 1}], node_xy=node_xy)
    )
    fac_closed = FacilityItem(id="h_closed", name="River Clinic", type="hospital", lon=73.8552, lat=18.5202, open=False)
    live = _make_live_from_graph(
        g,
        facilities=[fac_closed],
        metro_stations=[
            {"station_name": "Flooded Metro", "stop_id": "M9", "node_id": 1, "lon": 73.855, "lat": 18.520, "hand_m": 1.0, "is_underground": True}
        ],
    )
    req = CitizenPointRouteRequest(origin_lat=18.520, origin_lon=73.850, dest_lat=18.520, dest_lon=73.855)

    res_fac = _call_router(live, req, open_facilities=[])
    assert res_fac.status == "confirm_red_zone"
    assert res_fac.red_zone_context is not None
    assert res_fac.red_zone_context.trigger == "dest_closed_or_flooded"
    assert "River Clinic" in (res_fac.red_zone_context.status_reason or "")

    res_metro = _call_router(live, req, stage_m=2.0, open_facilities=[fac_closed])
    assert res_metro.status == "confirm_red_zone"
    assert res_metro.red_zone_context is not None
    assert res_metro.red_zone_context.trigger == "dest_closed_or_flooded"
    assert "Flooded Metro" in (res_metro.red_zone_context.status_reason or "")


def test_partial_fallback_and_unreachable_isolated_origin() -> None:
    node_xy = np.array(
        [
            [73.840, 18.520],  # 0 start
            [73.850, 18.520],  # 1 closer reachable node
            [73.860, 18.520],  # 2 isolated destination island
        ],
        dtype=np.float64,
    )
    street_edges = [
        {"u": 0, "v": 1, "len_m": 1000.0, "walk_s": 800.0, "hand_m": 10.0, "osm_way_id": 1},
        # Bridge flooded at stage 3.0 cuts node 2 off
        {"u": 1, "v": 2, "len_m": 1000.0, "walk_s": 800.0, "hand_m": 1.0, "osm_way_id": 2},
    ]
    g = compile_csr_bundle(build_multimodal_graph(3, street_edges, node_xy=node_xy))
    live = _make_live_from_graph(g)

    # Without allow_red_zone, dest node 2 has all incident edges flooded -> confirm_red_zone with is_dest_flooded_or_isolated=True
    gated = _call_router(
        live,
        CitizenPointRouteRequest(origin_lat=18.520, origin_lon=73.840, dest_lat=18.520, dest_lon=73.860),
        stage_m=3.0,
    )
    assert gated.status == "confirm_red_zone"
    assert gated.red_zone_context is not None
    assert gated.red_zone_context.trigger == "dest_closed_or_flooded"
    assert gated.red_zone_context.is_dest_flooded_or_isolated is True

    # With allow_red_zone=True -> partial route stopping at node 1
    part = _call_router(
        live,
        CitizenPointRouteRequest(
            origin_lat=18.520,
            origin_lon=73.840,
            dest_lat=18.520,
            dest_lon=73.860,
            allow_red_zone=True,
        ),
        stage_m=3.0,
    )
    assert part.status == "partial"
    assert part.found is True
    assert part.reached_destination is False
    assert part.closest_reachable_point == (73.850, 18.520)
    assert part.shortfall_m is not None and 900.0 < part.shortfall_m < 1200.0
    assert part.time_s == pytest.approx(800.0)
    assert part.reason

    # Completely isolated origin (all edges disabled) -> unreachable
    unreach = _call_router(
        live,
        CitizenPointRouteRequest(
            origin_lat=18.520,
            origin_lon=73.840,
            dest_lat=18.520,
            dest_lon=73.860,
            allow_red_zone=True,
        ),
        stage_m=20.0,
    )
    assert unreach.status == "unreachable"
    assert unreach.found is False
    assert unreach.reached_destination is False
    assert unreach.reason


def test_steps_avoided_and_safety_proxy_dark_detour() -> None:
    node_xy = np.array(
        [
            [73.850, 18.520],  # 0
            [73.852, 18.520],  # 1
            [73.851, 18.522],  # 2
        ],
        dtype=np.float64,
    )
    street_edges = [
        {"u": 0, "v": 1, "len_m": 100.0, "walk_s": 100.0, "flags": int(EdgeFlag.STEPS), "osm_way_id": 10},
        {"u": 0, "v": 2, "len_m": 120.0, "walk_s": 120.0, "flags": int(EdgeFlag.LIT), "osm_way_id": 20},
        {"u": 2, "v": 1, "len_m": 120.0, "walk_s": 120.0, "flags": int(EdgeFlag.LIT), "osm_way_id": 21},
    ]
    g = compile_csr_bundle(build_multimodal_graph(3, street_edges, node_xy=node_xy))
    live = _make_live_from_graph(g)

    step_free = _call_router(
        live,
        CitizenPointRouteRequest(origin_lat=18.520, origin_lon=73.850, dest_lat=18.520, dest_lon=73.852, profile="step_free"),
    )
    assert step_free.status == "ok"
    assert step_free.time_s == pytest.approx(240.0)
    assert step_free.steps_avoided >= 1

    # safety_proxy with local_dark_way_ids=[10] -> 100*1.6*3.5=560 > 240 -> detours via lit node 2
    safe = _call_router(
        live,
        CitizenPointRouteRequest(
            origin_lat=18.520,
            origin_lon=73.850,
            dest_lat=18.520,
            dest_lon=73.852,
            profile="safety_proxy",
            local_dark_way_ids=[10],
        ),
    )
    assert safe.status == "ok"
    assert safe.time_s == pytest.approx(240.0)
    assert len(safe.path) == 3


def test_flooded_isolated_origin_returns_unreachable_instead_of_jumping() -> None:
    node_xy = np.array(
        [
            [73.840, 18.520],  # 0 flooded isolated origin
            [73.850, 18.520],  # 1 nearby dry node (within k=16)
            [73.860, 18.520],  # 2 dry destination
        ],
        dtype=np.float64,
    )
    street_edges = [
        {"u": 0, "v": 1, "len_m": 1000.0, "walk_s": 800.0, "hand_m": 1.0, "osm_way_id": 1},
        {"u": 1, "v": 2, "len_m": 1000.0, "walk_s": 800.0, "hand_m": 10.0, "osm_way_id": 2},
    ]
    g = compile_csr_bundle(build_multimodal_graph(3, street_edges, node_xy=node_xy))
    live = _make_live_from_graph(g)

    res = _call_router(
        live,
        CitizenPointRouteRequest(
            origin_lat=18.520,
            origin_lon=73.840,
            dest_lat=18.520,
            dest_lon=73.860,
            allow_red_zone=True,
        ),
        stage_m=3.0,
    )
    assert res.status == "unreachable"
    assert res.found is False
    assert res.reached_destination is False
    assert res.path == []
    assert res.reason


def test_zero_length_transit_ride_edge_uses_haversine_distance() -> None:
    from anvexa.api.place_search import _haversine_m

    node_xy = np.array(
        [
            [73.850, 18.520],  # 0 origin
            [73.865, 18.520],  # 1 dest (~1.58 km east)
            [73.880, 18.520],  # 2 isolated island for partial check
        ],
        dtype=np.float64,
    )
    street_edges = [
        {"u": 0, "v": 1, "len_m": 1600.0, "walk_s": 5000.0, "hand_m": 10.0, "osm_way_id": 1},
        {"u": 1, "v": 2, "len_m": 1600.0, "walk_s": 5000.0, "hand_m": 10.0, "osm_way_id": 2},
    ]
    bus = TransitPattern(
        route_pattern_id=33,
        stop_nodes=[0, 1],
        ride_times_s=[60.0],
        headway_s=60.0,
        is_metro=False,
    )
    g = compile_csr_bundle(build_multimodal_graph(3, street_edges, transit_patterns=[bus], node_xy=node_xy))
    bus_eids = np.flatnonzero(g.layer == int(EdgeLayer.BUS_RIDE))
    assert bus_eids.size > 0
    g.len_m[bus_eids] = 0.0
    live = _make_live_from_graph(g)

    expected_m = _haversine_m(18.520, 73.850, 18.520, 73.865)
    assert expected_m > 1000.0

    res_ok = _call_router(
        live,
        CitizenPointRouteRequest(origin_lat=18.520, origin_lon=73.850, dest_lat=18.520, dest_lon=73.865),
    )
    assert res_ok.status == "ok"
    assert any(leg.mode == "bus" for leg in res_ok.legs)
    assert res_ok.distance_m == pytest.approx(expected_m, abs=1.0)

    # Same fallback in the partial branch when destination is isolated by local closure
    res_part = _call_router(
        live,
        CitizenPointRouteRequest(
            origin_lat=18.520,
            origin_lon=73.850,
            dest_lat=18.520,
            dest_lon=73.880,
            local_closed_way_ids=[2],
            allow_red_zone=True,
        ),
    )
    assert res_part.status == "partial"
    assert any(leg.mode == "bus" for leg in res_part.legs)
    assert res_part.distance_m == pytest.approx(expected_m, abs=1.0)


def test_dry_stage_manual_local_closure_isolation_does_not_jump() -> None:
    node_xy = np.array(
        [
            [73.840, 18.520],  # 0 origin
            [73.850, 18.520],  # 1 middle dry node (within k=16)
            [73.860, 18.520],  # 2 dest
        ],
        dtype=np.float64,
    )
    street_edges = [
        {"u": 0, "v": 1, "len_m": 1000.0, "walk_s": 800.0, "hand_m": 10.0, "osm_way_id": 1},
        {"u": 1, "v": 2, "len_m": 1000.0, "walk_s": 800.0, "hand_m": 10.0, "osm_way_id": 2},
    ]
    g = compile_csr_bundle(build_multimodal_graph(3, street_edges, node_xy=node_xy))
    live = _make_live_from_graph(g)

    # Dry-stage local closure isolating origin must return unreachable rather than jumping to node 1
    origin_iso = _call_router(
        live,
        CitizenPointRouteRequest(
            origin_lat=18.520,
            origin_lon=73.840,
            dest_lat=18.520,
            dest_lon=73.860,
            local_closed_way_ids=[1],
            allow_red_zone=True,
        ),
        stage_m=0.0,
    )
    assert origin_iso.status == "unreachable"
    assert origin_iso.found is False
    assert origin_iso.reached_destination is False
    assert origin_iso.path == []

    # Dry-stage local closure isolating destination must gate with dest_closed_or_flooded
    dest_iso = _call_router(
        live,
        CitizenPointRouteRequest(
            origin_lat=18.520,
            origin_lon=73.840,
            dest_lat=18.520,
            dest_lon=73.860,
            local_closed_way_ids=[2],
        ),
        stage_m=0.0,
    )
    assert dest_iso.status == "confirm_red_zone"
    assert dest_iso.red_zone_context is not None
    assert dest_iso.red_zone_context.trigger == "dest_closed_or_flooded"
    assert dest_iso.red_zone_context.is_dest_flooded_or_isolated is True


def test_pune_snapshot_smoke() -> None:
    if not (PUNE_SNAPSHOT_DIR / "graph.npz").is_file():
        pytest.skip("Pune snapshot not available")
    assump = _assumptions()
    live = load_live_snapshot(PUNE_SNAPSHOT_DIR, assump)
    assert len(live.facilities) >= 2
    f0, f1 = live.facilities[0], live.facilities[min(5, len(live.facilities) - 1)]
    res = route_citizen_point_to_point(
        live,
        assump,
        req=CitizenPointRouteRequest(
            origin_lat=f0.lat,
            origin_lon=f0.lon,
            dest_lat=f1.lat,
            dest_lon=f1.lon,
            profile="fastest",
            travel_mode="walk_transit",
            allow_red_zone=True,
        ),
        published_stage_m=0.0,
        published_discharge_cusecs=0.0,
        published_blocked_bridge_ids=[],
        published_blocked_edge_ids=[],
        published_override_open_bridge_ids=[],
        published_blocked_route_pattern_ids=[],
        published_blocked_station_ids=[],
        published_crowding_by_pattern={},
        published_cut_off_hex_ids=[],
        published_open_facilities=live.facilities,
        published_at=None,
        assumptions_hash=live.assumptions_hash,
    )
    assert res.status == "ok"
    assert res.found is True
    assert res.reached_destination is True
    assert res.time_s is not None and res.time_s > 0.0
    assert len(res.path) >= 2
    assert len(res.legs) >= 1
    assert all(leg.coords and len(leg.coords) >= 2 for leg in res.legs)
    assert res.privacy_note == EXPECTED_PRIVACY_NOTE
