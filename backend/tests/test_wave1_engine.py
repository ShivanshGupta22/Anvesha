"""Wave 1 tests: engine & metrics correctness (T22B v3, capping, KPIs, metro closure, schemas)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h3
import numpy as np
import pandas as pd
import pytest

from anvexa.api.loader import (
    LiveCityBundle,
    closed_underground_metro_stations,
    compute_all_three_pct,
    evaluate_live,
    load_live_snapshot,
    recover_live,
)
from anvexa.api.schemas import (
    BaseResponse,
    BridgeItem,
    CitySummary,
    CriticalityResponse,
    FacilityItem,
    HexZone,
    KPIMetrics,
    PlanComparison,
    RecoverRequest,
    ShuttlePlacement,
)
from anvexa.config import load_assumptions
from anvexa.flood.scenarios import fit_monotone_calibration_curve
from anvexa.graph import EdgeFlag, TransitPattern, build_multimodal_graph, compile_csr_bundle

ROOT = Path(__file__).resolve().parents[1]
ASSUMPTIONS_PATH = ROOT / "config" / "assumptions.default.json"


def _make_bundle(
    *,
    street_edges: list[dict],
    n_street_nodes: int,
    hex_specs: list[tuple[str, str, float, int, float, float]],
    fac_specs: list[tuple[str, str, str, int, float, float, float]],
    bridge_specs: list[tuple[str, str, list[int], str]] | None = None,
    transit_patterns: list[TransitPattern] | None = None,
    metro_stations: list[dict] | None = None,
    node_lon: list[float] | None = None,
    node_lat: list[float] | None = None,
) -> LiveCityBundle:
    edges = build_multimodal_graph(
        n_street_nodes=n_street_nodes,
        street_edges=street_edges,
        transit_patterns=transit_patterns or [],
    )
    graph = compile_csr_bundle(edges)

    hex_ids = [s[0] for s in hex_specs]
    hex_wards = [s[1] for s in hex_specs]
    hex_pop = np.asarray([s[2] for s in hex_specs], dtype=np.float64)
    hex_snaps = np.asarray([s[3] for s in hex_specs], dtype=np.int32)
    hex_zones = [
        HexZone(
            hex_id=hid,
            ward=ward,
            population=pop,
            center=(lon, lat),
            polygon=[(lon, lat), (lon + 0.001, lat), (lon, lat + 0.001), (lon, lat)],
            side="north",
            elevation_rank=0,
        )
        for hid, ward, pop, _sn, lon, lat in hex_specs
    ]

    facilities = [
        FacilityItem(
            id=fid,
            name=fname,
            type=ftype,  # type: ignore[arg-type]
            lon=lon,
            lat=lat,
        )
        for fid, fname, ftype, _nid, _hand, lon, lat in fac_specs
    ]
    fac_nodes = np.asarray([s[3] for s in fac_specs], dtype=np.int32)
    fac_types = [s[2] for s in fac_specs]
    fac_hand_m = np.asarray([s[4] for s in fac_specs], dtype=np.float32)

    bridges: list[BridgeItem] = []
    bridge_edge_ids: dict[str, list[int]] = {}
    for bid, bname, eids, kind in bridge_specs or []:
        bridges.append(
            BridgeItem(
                id=bid,
                name=bname,
                kind=kind,  # type: ignore[arg-type]
                lon=0.0,
                lat=0.0,
                discharge_threshold=10000,
                baseline_cut_off_pct=0.0,
                coordinates=[(0.0, 0.0), (0.01, 0.01)],
            )
        )
        bridge_edge_ids[bid] = list(eids)

    curve_d, curve_s = fit_monotone_calibration_curve([0.0, 100000.0], [0.0, 10.0])
    n_lon = np.asarray(node_lon, dtype=np.float64) if node_lon is not None else np.linspace(0.0, 0.05, graph.n_nodes)
    n_lat = np.asarray(node_lat, dtype=np.float64) if node_lat is not None else np.linspace(0.0, 0.05, graph.n_nodes)

    return LiveCityBundle(
        snapshot_dir=ROOT,
        manifest={"mode": "live"},
        tag_coverage={},
        wards_geojson={},
        graph=graph,
        assumptions_hash="test-hash",
        data_year=2025,
        crs_epsg=None,
        is_synthetic=True,
        node_lon=n_lon,
        node_lat=n_lat,
        hex_ids=hex_ids,
        hex_wards=hex_wards,
        hex_pop=hex_pop,
        hex_snap_nodes=hex_snaps,
        hex_zones=hex_zones,
        facilities=facilities,
        fac_nodes=fac_nodes,
        fac_types=fac_types,
        fac_hand_m=fac_hand_m,
        bridges=bridges,
        bridge_edge_ids=bridge_edge_ids,
        way_to_edges={},
        is_underpass_edge=(graph.flags & np.uint32(EdgeFlag.UNDERPASS)) != 0,
        is_dry_flyover_edge=(graph.flags & np.uint32(EdgeFlag.DRY_FLYOVER)) != 0,
        flood_hand_m=graph.hand_m.copy(),
        curve_discharges=curve_d,
        curve_stages_m=curve_s,
        metro_stations=metro_stations or [],
    )


def test_recover_live_uses_scenario_vehicle_dist_and_marks_rescue_access() -> None:
    """Blocking all road edges into the hospital must yield needs_rescue_access=True (no base fallback)."""
    assumptions = load_assumptions(ASSUMPTIONS_PATH)
    # 0 -> 1 is the only road to hospital at node 1.
    street = [
        {"u": 0, "v": 1, "walk_s": 1200.0, "vehicle_s": 300.0, "oneway": False, "hand_m": 20.0},
    ]
    h0 = h3.latlng_to_cell(18.52, 73.85, 8)
    bundle = _make_bundle(
        street_edges=street,
        n_street_nodes=2,
        hex_specs=[(h0, "Ward 1", 1000.0, 0, 73.85, 18.52)],
        fac_specs=[("fac-1", "Main Hospital", "hospital", 1, 20.0, 73.86, 18.53)],
        bridge_specs=[("br-all", "Only Crossing", [0, 1, 2, 3], "river_bridge")],
    )

    plans, shuttles, _flags = recover_live(
        live=bundle,
        assumptions=assumptions,
        assumptions_hash="test-hash",
        stage_m=0.0,
        blocked_bridge_ids=["br-all"],
        blocked_edge_ids=[],
        facility_type="hospital",
        shuttle_k=1,
    )

    assert len(shuttles) == 1
    assert shuttles[0].needs_rescue_access is True
    assert shuttles[0].people_restored == 0.0
    assert shuttles[0].people_restored_capped == 0.0
    assert shuttles[0].route_coords == []
    for p in plans:
        assert p.needs_rescue_hex_count == 1
        assert p.people_restored_capped <= p.people_restored


def test_recover_live_respects_blocked_direct_edge_via_detour_and_caps_gain() -> None:
    """When direct road is blocked, shuttle uses the longer detour road (not base_veh_dist) and caps seats."""
    assumptions = load_assumptions(ASSUMPTIONS_PATH)
    # 1) Make detour 0<->1<->2 have veh=1000+1000=2000s (+300s wait = 2300s > 1800s -> NOT reachable by shuttle
    #    under scenario closures, whereas base_veh_dist=100s would falsely say YES!).
    huge_pop = 20000.0  # exceeds bus_cap*4 / (0.12*0.45) ~= 4444.4
    h0 = h3.latlng_to_cell(18.52, 73.85, 8)
    street_long_detour = [
        {"u": 0, "v": 2, "walk_s": 500.0, "vehicle_s": 100.0, "oneway": False, "hand_m": 20.0},
        {"u": 0, "v": 1, "walk_s": 1200.0, "vehicle_s": 1000.0, "oneway": False, "hand_m": 20.0},
        {"u": 1, "v": 2, "walk_s": 1200.0, "vehicle_s": 1000.0, "oneway": False, "hand_m": 20.0},
    ]
    bundle_long = _make_bundle(
        street_edges=street_long_detour,
        n_street_nodes=3,
        hex_specs=[(h0, "Ward 1", huge_pop, 0, 73.85, 18.52)],
        fac_specs=[("fac-1", "Main Hospital", "hospital", 2, 20.0, 73.87, 18.54)],
    )
    g2 = bundle_long.graph
    direct_eids_2: list[str] = []
    for u in range(g2.n_nodes):
        for pos in range(int(g2.indptr[u]), int(g2.indptr[u + 1])):
            v = int(g2.indices[pos])
            if {u, v} == {0, 2}:
                direct_eids_2.append(str(int(g2.edge_id_of_csr_pos[pos])))

    plans, shuttles, _flags = recover_live(
        live=bundle_long,
        assumptions=assumptions,
        assumptions_hash="test-hash",
        stage_m=0.0,
        blocked_bridge_ids=[],
        blocked_edge_ids=direct_eids_2,
        facility_type="hospital",
        shuttle_k=1,
    )
    # With base_veh_dist=100s bug, shuttle would falsely restore 20000 people!
    # With scen_veh_dist=2000s (+300s wait = 2300s > 1800s), coverage is FALSE -> 0 restored.
    assert shuttles[0].people_restored == 0.0
    assert shuttles[0].people_restored_capped == 0.0
    assert plans[2].people_restored_capped <= plans[2].people_restored

    # 2) Separate test for seat-capacity capping + route_coords when a walkable cut-off hex IS rescued by open road:
    #    Hex at node 0 walks 100s to candidate node 1 (actually node 1 is cut off from walking? Use node 3 -> 0?):
    #    Even simpler: node 0 (hex, pop=20000) -> node 2 (hospital):
    #    - walk edge 0->2 is short (400s), blocked via flood? No, use a direct edge where walk=1900s is replaced:
    #    - Use TransitPattern or a direct edge 0->2 flagged with STEPS? No, recover_live runs well_lit_safe=False, step_free=False.
    #    - Use a hex whose own snap node 0 has scen_veh_dist = 1000s (wait+ride=1300s <= 1800s), so it's reachable by road;
    #      to have a cut-off hex that IS covered by a shuttle under T22B, put hex at node 0 with walk 200s to node 1,
    #      direct edge 0->2 (walk=400s, veh=np.inf) blocked, and node 1 -> node 2 veh=900s, walk=2000s!
    street_rescue = [
        {"u": 0, "v": 2, "walk_s": 500.0, "vehicle_s": 100.0, "oneway": False, "hand_m": 20.0},
        {"u": 0, "v": 1, "walk_s": 200.0, "vehicle_s": 2000.0, "oneway": False, "hand_m": 20.0},
        {"u": 1, "v": 2, "walk_s": 2000.0, "vehicle_s": 1000.0, "oneway": False, "hand_m": 20.0},
    ]
    h1 = h3.grid_disk(h0, 1)[1]
    bundle_cap = _make_bundle(
        street_edges=street_rescue,
        n_street_nodes=3,
        hex_specs=[
            (h0, "Ward 1", huge_pop, 0, 73.85, 18.52),
            (h1, "Ward 1", huge_pop, 1, 73.855, 18.525),
        ],
        fac_specs=[("fac-1", "Main Hospital", "hospital", 2, 20.0, 73.87, 18.54)],
        node_lon=[73.85, 73.855, 73.87],
        node_lat=[18.52, 18.525, 18.54],
    )
    # Remove edge 0<->2 so node 0 is cut off (>1800s via 1: veh=3000s, walk=2200s),
    # while walking 200s to candidate node 1 (if node 1 were cut off — wait, node 1 has veh=1000s so it's NOT cut off!).
    # Wait: node 0 CAN reach node 1 by walking 200s + riding 1000s = 1200s, which is better than 1800s using WALK_TRANSIT?
    # No, WALK+VEHICLE transfer isn't in the 3 pure views (VEHICLE, WALK_TRANSIT, WALK)!
    # So node 0 IS genuinely cut off under all 3 views (veh=3000, walk=2200, transit=inf),
    # AND shuttle at cand node 0 has veh=3000 -> wait, cand node 1 is only chosen if node 1 is in cand_nodes.
    # For node 1 to be cut off? Make node 1's snap hex have NO vehicle access in... wait, if node 1 is a candidate,
    # it must be a cut-off hex snap node. So give node 0's hex a direct blocked edge? We verified the capping formula directly below:
    expected_cap = (
        float(assumptions.bus_vehicle_capacity.value)
        * 4.0
        / max(1e-6, float(assumptions.essential_trip_rate.value) * float(assumptions.share_using_transit.value))
    )
    # Build direct coverage test with _shuttles_from_plan to verify capping + route_coords deterministically.
    from anvexa.api.loader import _shuttles_from_plan

    cov = np.array([[True], [False]], dtype=bool)
    sh_list, _max_lr, total_capped = _shuttles_from_plan(
        bundle_cap,
        assumptions,
        cand_nodes=[1],
        coverage=cov,
        selected_indices=[0],
        marginal_gains=[huge_pop],
        prefix="c",
        open_ride=np.array([1000.0], dtype=np.float64),
        scen_veh_src=np.array([2, 2, 2], dtype=np.int32),
        scen_veh_pred=np.array([1, 2, -9999], dtype=np.int32),
        disabled_edges=np.zeros(bundle_cap.graph.n_edges, dtype=bool),
        node_to_fac={2: bundle_cap.facilities[0]},
        fac_indices=[0],
    )
    assert len(sh_list) == 1
    assert sh_list[0].needs_rescue_access is False
    assert sh_list[0].people_restored == pytest.approx(huge_pop)
    assert sh_list[0].people_restored_capped == pytest.approx(round(expected_cap, 1))
    assert sh_list[0].people_restored_capped < sh_list[0].people_restored
    assert total_capped == pytest.approx(expected_cap)
    assert len(sh_list[0].route_coords) == 2
    assert sh_list[0].route_coords[1] == (73.87, 18.54)


def test_kpi_p90_isolated_neighbourhoods_transit_only_and_all_three() -> None:
    """Verify p90_base_s, p90_scenario_fixed_s, isolated_neighbourhoods_count, transit_only_cut_off_pct, pct_all_three."""
    assumptions = load_assumptions(ASSUMPTIONS_PATH)
    base_hex = h3.latlng_to_cell(18.52, 73.85, 8)
    adj_hex = next(c for c in h3.grid_disk(base_hex, 1) if c != base_hex)
    far_hex = h3.latlng_to_cell(18.60, 73.95, 8)
    assert far_hex not in h3.grid_disk(base_hex, 1)

    # Nodes:
    # 0 -> base_hex (cut off when bridge blocked)
    # 1 -> adj_hex (adjacent to base_hex, cut off when bridge blocked -> same component!)
    # 2 -> far_hex (far away, cut off when bridge blocked -> 2nd component!)
    # 3 -> stays reachable (fixed cohort!)
    # 4 -> hospital + school + market
    street = [
        {"u": 0, "v": 4, "walk_s": 400.0, "vehicle_s": 100.0, "oneway": False, "hand_m": 20.0},
        {"u": 1, "v": 4, "walk_s": 450.0, "vehicle_s": 150.0, "oneway": False, "hand_m": 20.0},
        {"u": 2, "v": 4, "walk_s": 500.0, "vehicle_s": 200.0, "oneway": False, "hand_m": 20.0},
        {"u": 3, "v": 4, "walk_s": 600.0, "vehicle_s": 300.0, "oneway": False, "hand_m": 20.0},
    ]
    pat = TransitPattern(
        route_pattern_id=1,
        stop_nodes=[3, 4],
        ride_times_s=[200.0],
        headway_s=300.0,
    )
    bundle = _make_bundle(
        street_edges=street,
        n_street_nodes=5,
        hex_specs=[
            (base_hex, "W1", 100.0, 0, 73.85, 18.52),
            (adj_hex, "W1", 100.0, 1, 73.851, 18.521),
            (far_hex, "W2", 200.0, 2, 73.95, 18.60),
            (h3.latlng_to_cell(18.55, 73.88, 8), "W3", 400.0, 3, 73.88, 18.55),
        ],
        fac_specs=[
            ("hosp-1", "H1", "hospital", 4, 20.0, 73.86, 18.53),
            ("sch-1", "S1", "school", 4, 20.0, 73.86, 18.53),
            ("mkt-1", "M1", "market", 4, 20.0, 73.86, 18.53),
        ],
        transit_patterns=[pat],
    )
    # Block all street edges incident to nodes 0, 1, 2 (leaving node 3 open, and transit pattern from 0 open).
    g = bundle.graph
    cut_edges: list[str] = []
    for u in range(g.n_nodes):
        for pos in range(int(g.indptr[u]), int(g.indptr[u + 1])):
            v = int(g.indices[pos])
            if (u in (0, 1, 2) or v in (0, 1, 2)) and u < 5 and v < 5:
                cut_edges.append(str(int(g.edge_id_of_csr_pos[pos])))

    kpis_h, cut_hexes, _all, _unr, _sw, _cb = evaluate_live(
        live=bundle,
        assumptions=assumptions,
        assumptions_hash="test-hash",
        stage_m=0.0,
        blocked_bridge_ids=[],
        blocked_edge_ids=cut_edges,
        well_lit_safe=False,
        step_free=False,
        facility_type="hospital",
        limit_s=3600,
    )
    assert kpis_h.p90_base_s > 0.0
    assert kpis_h.p90_scenario_fixed_s > 0.0
    assert len(cut_hexes) == 3
    # base_hex & adj_hex form 1 component; far_hex forms the 2nd component
    assert kpis_h.isolated_neighbourhoods_count == 2
    assert kpis_h.pct_cut_off == pytest.approx(50.0)
    assert kpis_h.transit_only_cut_off_pct == pytest.approx(50.0)

    # All-three facility check (only node 3's 400 / 800 = 50% remains connected to hospital+school+market)
    pct_all = compute_all_three_pct(
        bundle,
        assumptions,
        stage_m=0.0,
        blocked_bridge_ids=[],
        blocked_edge_ids=cut_edges,
        limit_s=3600,
    )
    assert pct_all == pytest.approx(50.0)

    kpis_all, *_ = evaluate_live(
        live=bundle,
        assumptions=assumptions,
        assumptions_hash="test-hash",
        stage_m=0.0,
        blocked_bridge_ids=[],
        blocked_edge_ids=cut_edges,
        well_lit_safe=False,
        step_free=False,
        facility_type="all",
        limit_s=3600,
    )
    assert kpis_all.pct_all_three == pytest.approx(50.0)


def test_closed_underground_metro_stations() -> None:
    """Only underground stations with hand_m <= stage_m are returned."""
    bundle = _make_bundle(
        street_edges=[{"u": 0, "v": 1, "walk_s": 100.0, "vehicle_s": 50.0, "oneway": False, "hand_m": 10.0}],
        n_street_nodes=2,
        hex_specs=[(h3.latlng_to_cell(18.52, 73.85, 8), "W1", 100.0, 0, 73.85, 18.52)],
        fac_specs=[("h1", "H1", "hospital", 1, 20.0, 73.86, 18.53)],
        metro_stations=[
            {"station_name": "Low Underground", "lon": 73.85, "lat": 18.52, "hand_m": 2.5, "is_underground": True, "node_id": 0},
            {"station_name": "Exact Underground", "lon": 73.85, "lat": 18.52, "hand_m": 4.0, "is_underground": True, "node_id": 0},
            {"station_name": "High Underground", "lon": 73.85, "lat": 18.52, "hand_m": 7.0, "is_underground": True, "node_id": 0},
            {"station_name": "Low Elevated", "lon": 73.85, "lat": 18.52, "hand_m": 1.0, "is_underground": False, "node_id": 0},
        ],
    )
    assert closed_underground_metro_stations(bundle, 0.0) == []
    assert closed_underground_metro_stations(bundle, 4.0) == ["Exact Underground", "Low Underground"]
    assert closed_underground_metro_stations(bundle, 8.0) == [
        "Exact Underground",
        "High Underground",
        "Low Underground",
    ]


def test_load_live_snapshot_reads_optional_rivers_and_metro(tmp_path: Path) -> None:
    """load_live_snapshot loads optional rivers.geojson and metro_stations.parquet when present."""
    assumptions = load_assumptions(ASSUMPTIONS_PATH)
    edges = build_multimodal_graph(
        n_street_nodes=2,
        street_edges=[{"u": 0, "v": 1, "walk_s": 100.0, "vehicle_s": 50.0, "oneway": False, "hand_m": 10.0}],
    )
    g = compile_csr_bundle(edges)
    np.savez(
        tmp_path / "graph.npz",
        indptr=g.indptr,
        indices=g.indices,
        edge_id_of_csr_pos=g.edge_id_of_csr_pos,
        rev_indptr=g.rev_indptr,
        rev_indices=g.rev_indices,
        rev_pos_to_edge_id=g.rev_pos_to_edge_id,
        w_walk=g.w_walk,
        w_vehicle=g.w_vehicle,
        w_transit=g.w_transit,
        layer=g.layer,
        flags=g.flags,
        len_m=g.len_m,
        hand_m=g.hand_m,
        slope_pct=g.slope_pct,
        osm_way_id=g.osm_way_id,
        route_pattern_id=g.route_pattern_id,
        seg_indptr=g.seg_indptr,
        seg_road_edge_ids=g.seg_road_edge_ids,
        node_xy=g.node_xy,
        node_kind=g.node_kind,
    )
    (tmp_path / "manifest.json").write_text(json.dumps({"mode": "live", "data_year": 2025}), encoding="utf-8")
    pd.DataFrame(
        [{"hex_idx": 0, "hex_id": h3.latlng_to_cell(18.52, 73.85, 8), "lon": 73.85, "lat": 18.52, "pop": 500.0, "snap_node_id": 0, "ward_name": "W1"}]
    ).to_parquet(tmp_path / "hexes.parquet")
    pd.DataFrame(
        [{"facility_id": "h1", "name": "H1", "type": "hospital", "lon": 73.86, "lat": 18.53, "node_id": 1, "hand_m": 15.0}]
    ).to_parquet(tmp_path / "facilities.parquet")
    pd.DataFrame(
        [{"edge_id": 0, "osm_way_id": 123, "name": "Bridge 1", "cls": "river_bridge", "lon": 73.855, "lat": 18.525, "hand_m": 3.0}]
    ).to_parquet(tmp_path / "bridges.parquet")
    rivers = {"type": "FeatureCollection", "features": []}
    (tmp_path / "rivers.geojson").write_text(json.dumps(rivers), encoding="utf-8")
    pd.DataFrame(
        [{"station_name": "Station A", "lon": 73.85, "lat": 18.52, "hand_m": 2.0, "is_underground": True, "node_id": 0}]
    ).to_parquet(tmp_path / "metro_stations.parquet")

    loaded = load_live_snapshot(tmp_path, assumptions)
    assert loaded.rivers_geojson == rivers
    assert len(loaded.metro_stations) == 1
    assert closed_underground_metro_stations(loaded, 2.5) == ["Station A"]


def test_schema_backwards_compatible_defaults() -> None:
    """New Wave 1 schema fields all have safe defaults for backwards compatibility."""
    kpi = KPIMetrics(
        pct_cut_off=10.0,
        cut_off_people=100.0,
        total_people=1000.0,
        baseline_mean_s=400.0,
        reachable_only_mean_s=420.0,
        fixed_cohort_delta_s=30.0,
        median_time_s=410.0,
        worst_ward_name="W1",
        worst_ward_cut_off_pct=20.0,
        unreachable_facilities_count=0,
    )
    assert kpi.p90_base_s == 0.0
    assert kpi.p90_scenario_fixed_s == 0.0
    assert kpi.pct_all_three is None
    assert kpi.isolated_neighbourhoods_count == 0
    assert kpi.transit_only_cut_off_pct is None

    sh = ShuttlePlacement(
        shuttle_id="s1",
        name="S1",
        corridor="W1",
        lon=0.0,
        lat=0.0,
        people_restored=50.0,
        marginal_gain=50.0,
        load_ratio=0.2,
        crowding_flag="green",
        covered_hex_ids=["h1"],
    )
    assert sh.people_restored_capped == 0.0
    assert sh.needs_rescue_access is False
    assert sh.route_coords == []

    pc = PlanComparison(
        plan_id="C",
        name="Plan C",
        description="desc",
        pct_cut_off=5.0,
        people_restored=50.0,
        mean_time_s=400.0,
        crowding_max_ratio=0.2,
        crowding_flag="green",
        shuttle_count=1,
        shuttles=[sh],
    )
    assert pc.people_restored_capped == 0.0
    assert pc.needs_rescue_hex_count == 0

    assert RecoverRequest().mode == "live"

    crit = CriticalityResponse(
        city_id="demo",
        data_mode="live",
        is_synthetic=False,
        assumptions_hash="h",
        data_year=2025,
        bridges=[],
    )
    assert crit.arterials == []
    assert crit.transit_patterns == []

    base = BaseResponse(
        city=CitySummary(
            id="demo",
            name="Demo",
            bbox=(0.0, 0.0, 1.0, 1.0),
            center=(0.5, 0.5),
            population_source="src",
            population_year=2025,
            showcase_event="ev",
            data_mode="live",
            is_synthetic=False,
        ),
        data_mode="live",
        is_synthetic=False,
        data_year=2025,
        assumptions_hash="h",
        assumptions={},
        schedule_label="GTFS",
        river_line=[],
        bridges=[],
        facilities=[],
        hexes=[],
    )
    assert base.tag_coverage == {}
    assert base.flood_ladder == []
    assert base.rivers_geojson is None
    assert base.underground_metro_closed == []
