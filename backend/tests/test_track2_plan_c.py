"""Track 2 Core tests: uncapped short-turns, real Plan C (short-turns + CELF), and open-path validation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from anvexa import MIN_W
from anvexa.graph import (
    EdgeFlag,
    EdgeLayer,
    ModeView,
    TransitPattern,
    build_multimodal_graph,
    build_view_weights,
    compile_csr_bundle,
    route_all_views,
)
from anvexa.recovery.baselines import (
    compute_bus_short_turn_extensions,
    evaluate_plan_c_short_turns_and_celf,
    plan_b_heuristic,
    reconstruct_node_path,
    validate_open_vehicle_path,
)


def _make_toy_plan_c_city():
    """Deterministic Toy City where a bus detour restores node 0 and CELF beats naive Plan B.

    Topology (street nodes 0..5, hospital at node 5):
      - Node 0 (pop 300): served by bus pattern 10 across Bridge X (0 <-> 1, blocked).
        An open detour road 0 <-> 4 <-> 1 allows the bus to short-turn to 1 -> 5 within 1800s.
        Direct personal vehicle walk/drive from 0 -> 4 -> 1 is slightly over 1800s unless
        the bus short-turn bridges segment (0 -> 1) — Wait: keep vehicle edge slow or walk-only?
        To keep VEHICLE open for buses (which can bridge) while cut-off in scenario:
        Make hospital node 5 reachable from node 1 via rapid transit (1 -> 5, 100s) and
        make street walk 0 -> 4 -> 1 take 2500s, road 0 -> 4 -> 1 take 160s/160s (320s),
        and block ONLY Bridge X (0 <-> 1, osm_way_id=900) plus restrict private vehicle
        direct access from 1 -> 5 (transit-only trunk link, e.g. metro/BRT corridor).
        Result:
          - Baseline: node 0 reaches hospital 5 via bus pattern 10 (board 30s + ride 100s + ride 100s = 230s <= 1800s).
          - Scenario (Bridge X blocked): bus segment 0->1 is blocked by propagation; node 0
            would have to walk 2500s (> 1800s), so node 0 IS CUT OFF!
          - Short-turn patch on bus pattern 10 bridges 0 -> 1 via open road 0 -> 4 -> 1 (320s),
            restoring node 0 (300 people) inside 1800s (30 + 320 + 100 = 450s <= 1800s)!
      - Nodes 2 (pop 120), 3 (pop 120): cut off from hospital 5 and unreachable by bus detour.
      - Node 6 (pop 110): cut off from hospital 5 and unreachable by bus detour.
      - Candidate shuttle hubs (k=2):
          * hub 0 covers {2, 3} -> standalone 240
          * hub 1 covers {2}    -> standalone 120 (overlaps hub 0!)
          * hub 2 covers {3}    -> standalone 120 (overlaps hub 0!)
          * hub 3 covers {6}    -> standalone 110 (non-overlapping!)
          * hub 4 covers {2, 3} -> standalone 240 (EXACT duplicate of hub 0 -> redundant when picked after 0!)
        Plan B (naive top-2 standalone): picks [0, 4] -> restores 240 (overlapping hubs, 2nd hub gain = 0!).
        Plan C (short-turns + CELF k=2): short-turn restores node 0 (300), then CELF on remaining
          cut-off {2, 3, 6} picks [0, 3] -> restores 240 + 110 = 350! Total = 650 > 240!
    """
    street = [
        # Direct Bridge X: 0 <-> 1 (blocked in scenario)
        {
            "u": 0,
            "v": 1,
            "walk_s": 400.0,
            "vehicle_s": 100.0,
            "len_m": 400.0,
            "osm_way_id": 900,
            "flags": int(EdgeFlag.BRIDGE | EdgeFlag.RIVER_BRIDGE),
        },
        # Open vehicle detour: 0 <-> 4 <-> 1 (800m total, 320s vehicle; slow walk 2500s total)
        {"u": 0, "v": 4, "walk_s": 1250.0, "vehicle_s": 160.0, "len_m": 400.0, "osm_way_id": 101},
        {"u": 4, "v": 1, "walk_s": 1250.0, "vehicle_s": 160.0, "len_m": 400.0, "osm_way_id": 102},
        # Isolated nodes 2, 3, 6 disconnected from 5 by blocked bridge / long walk
        {"u": 2, "v": 3, "walk_s": 300.0, "vehicle_s": 120.0, "len_m": 300.0, "osm_way_id": 201},
        {"u": 3, "v": 6, "walk_s": 2500.0, "vehicle_s": 2500.0, "len_m": 1500.0, "osm_way_id": 202},
    ]
    # Find vehicle edge IDs for Bridge X (street edge 0 -> walk 0,1; veh 2,3)
    # Bus pattern 10: stops [0, 1, 5], mapped to Bridge X vehicle edges [2, 3] on segment 0
    pat = TransitPattern(
        route_pattern_id=10,
        stop_nodes=[0, 1, 5],
        ride_times_s=[100.0, 100.0],
        headway_s=60.0,  # BOARD wait = 30s
        seg_road_edges=[[2, 3], []],
    )
    bundle = compile_csr_bundle(build_multimodal_graph(7, street, transit_patterns=[pat]))

    blocked = np.zeros(bundle.n_edges, dtype=bool)
    blocked[bundle.osm_way_id == 900] = True  # Block Bridge X (walk + vehicle)
    # Propagate bus closures explicitly only inside helper; pass blocked road edges here
    scen_veh_fwd = build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=blocked, reverse=False)

    base_times_all, _ = route_all_views(bundle, [5], disabled_edges=None, limit_s=3600.0)
    scen_times_all, _ = route_all_views(bundle, [5], disabled_edges=blocked, limit_s=3600.0)

    # Hexes at nodes [0, 2, 3, 6]; force 2, 3, 6 to be baseline-reachable cut-off hexes too
    hex_snap = np.array([0, 2, 3, 6], dtype=np.int32)
    hex_pop = np.array([300.0, 120.0, 120.0, 110.0], dtype=np.float64)
    base_hex = np.array([float(base_times_all[0]), 600.0, 600.0, 600.0], dtype=np.float64)
    scen_hex = np.array([float(scen_times_all[0]), 5000.0, 5000.0, 5000.0], dtype=np.float64)

    # Coverage matrix (4 hexes x 5 shuttle hub candidates)
    # Rows correspond to hexes [0, 2, 3, 6]
    coverage = np.array(
        [
            [True, False, False, False, True],   # hex 0 (restored by short-turn! must NOT double count)
            [True, True, False, False, True],    # hex 2
            [True, False, True, False, True],    # hex 3
            [False, False, False, True, False],  # hex 6
        ],
        dtype=bool,
    )
    return bundle, blocked, scen_veh_fwd, hex_snap, hex_pop, base_hex, scen_hex, coverage


def test_default_max_extensions_is_uncapped_over_25() -> None:
    """Default max_extensions=None must return ALL feasible detours (never silently cap at 25)."""
    street = [
        {"u": 0, "v": 1, "walk_s": 500.0, "vehicle_s": 50.0, "len_m": 400.0, "osm_way_id": 10},
        {"u": 0, "v": 2, "walk_s": 500.0, "vehicle_s": 60.0, "len_m": 300.0, "osm_way_id": 20},
        {"u": 2, "v": 1, "walk_s": 500.0, "vehicle_s": 60.0, "len_m": 300.0, "osm_way_id": 21},
    ]
    n_patterns = 32
    pats = [
        TransitPattern(
            route_pattern_id=100 + i,
            stop_nodes=[0, 1],
            ride_times_s=[60.0],
            headway_s=300.0,
            seg_road_edges=[[2, 3]],
        )
        for i in range(n_patterns)
    ]
    bundle = compile_csr_bundle(build_multimodal_graph(3, street, transit_patterns=pats))
    blocked = np.zeros(bundle.n_edges, dtype=bool)
    blocked[bundle.osm_way_id == 10] = True
    blocked[bundle.layer == int(EdgeLayer.BUS_RIDE)] = True
    scen_w = build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=blocked, reverse=False)

    exts_default = compute_bus_short_turn_extensions(bundle, blocked, scen_w, max_detour_m=1500.0)
    assert len(exts_default) == n_patterns
    for ext in exts_default:
        assert ext.node_path == (0, 2, 1)
        assert validate_open_vehicle_path(bundle, blocked, ext.node_path, scen_veh_weights=scen_w)

    # Explicit cap still honored for backward compatibility
    exts_capped = compute_bus_short_turn_extensions(
        bundle, blocked, scen_w, max_detour_m=1500.0, max_extensions=5
    )
    assert len(exts_capped) == 5


def test_plan_c_beats_plan_b_zero_double_count_and_immutable_bundle() -> None:
    bundle, blocked, scen_veh_fwd, hex_snap, hex_pop, base_hex, scen_hex, coverage = (
        _make_toy_plan_c_city()
    )
    w_transit_before = bundle.w_transit.copy()
    cut_off_mask = (base_hex <= 1800.0) & (scen_hex > 1800.0)
    assert np.all(cut_off_mask)
    total_cut_off = float(np.sum(hex_pop[cut_off_mask]))
    assert total_cut_off == pytest.approx(650.0)

    # Plan B (naive top-2 standalone hubs, no short-turns)
    # Hub 0 covers {0, 2, 3} = 540; Hub 4 covers {0, 2, 3} = 540 -> exact overlap, gain_2 == 0!
    pb = plan_b_heuristic(coverage, hex_pop, k=2)
    assert pb.selected_indices == [0, 4]
    assert pb.people_recovered == pytest.approx(540.0)
    assert pb.marginal_gains[1] == pytest.approx(0.0)

    # Plan C: uncapped short-turns + residual CELF (k=2)
    pc = evaluate_plan_c_short_turns_and_celf(
        bundle,
        blocked,
        scen_veh_fwd,
        facility_nodes=[5],
        hex_snap_nodes=hex_snap,
        hex_pop=hex_pop,
        base_times=base_hex,
        scen_times=scen_hex,
        connect_limit_s=1800.0,
        max_detour_m=1500.0,
        apply_cap=None,
        coverage=coverage,
        shuttle_k=2,
    )

    # Immutable GraphBundle must never be mutated
    np.testing.assert_array_equal(bundle.w_transit, w_transit_before)

    # Short-turn really restored node 0 (300 people) via open detour (0 -> 4 -> 1)
    assert pc.short_turns_feasible_total == 1
    assert pc.short_turns_applied_count == 1
    assert pc.applied_extensions[0].node_path == (0, 4, 1)
    assert validate_open_vehicle_path(
        bundle, blocked, pc.applied_extensions[0].node_path, scen_veh_weights=scen_veh_fwd
    )
    assert pc.people_restored_by_short_turns == pytest.approx(300.0)
    assert pc.people_restored_by_shuttles == pytest.approx(350.0)
    assert pc.total_people_restored == pytest.approx(650.0)
    assert pc.total_people_restored > pb.people_recovered

    # Zero double-counting invariants
    assert pc.people_restored_by_short_turns + pc.people_restored_by_shuttles == pytest.approx(
        pc.total_people_restored
    )
    assert pc.total_people_restored <= pc.total_cut_off + 1e-9
    assert pc.remaining_cut_off == pytest.approx(0.0)
    assert not np.any(pc.restored_by_short_turn_mask & pc.remaining_cut_off_mask)
    np.testing.assert_array_equal(
        pc.restored_by_short_turn_mask | pc.remaining_cut_off_mask, cut_off_mask
    )

    # Fleet stats and formula disclosure
    assert pc.fleet_needed_patterns == 1
    # added_detour_s = 320 - 100 = 220s; headway_s = 60s -> ceil(1 + 220/60) = 5
    assert pc.fleet_needed_buses == 5
    assert "headway_s" in pc.fleet_needed_formula
    assert pc.redundant_hub_flags == [False, False]

    # Adding a 3rd hub when all remaining cut-off residents are covered yields redundant_hub == True
    pc_extra = evaluate_plan_c_short_turns_and_celf(
        bundle,
        blocked,
        scen_veh_fwd,
        facility_nodes=[5],
        hex_snap_nodes=hex_snap,
        hex_pop=hex_pop,
        base_times=base_hex,
        scen_times=scen_hex,
        connect_limit_s=1800.0,
        max_detour_m=1500.0,
        coverage=coverage,
        shuttle_k=3,
    )
    assert pc_extra.marginal_gains[2] == pytest.approx(0.0)
    assert pc_extra.redundant_hub_flags == [False, False, True]


def test_short_turn_ranking_by_people_restored_and_apply_cap() -> None:
    """With apply_cap=1, detour serving larger cut-off pop is picked even with larger pattern/edge ID."""
    street = [
        # Corridor A (stop 0 -> 2, blocked bridge) with detour 0 -> 4 -> 2
        {"u": 0, "v": 2, "walk_s": 2500.0, "vehicle_s": 100.0, "len_m": 400.0, "osm_way_id": 10},
        {"u": 0, "v": 4, "walk_s": 2500.0, "vehicle_s": 100.0, "len_m": 300.0, "osm_way_id": 11},
        {"u": 4, "v": 2, "walk_s": 2500.0, "vehicle_s": 100.0, "len_m": 300.0, "osm_way_id": 12},
        # Corridor B (stop 1 -> 2, blocked bridge) with detour 1 -> 5 -> 2
        {"u": 1, "v": 2, "walk_s": 2500.0, "vehicle_s": 100.0, "len_m": 400.0, "osm_way_id": 20},
        {"u": 1, "v": 5, "walk_s": 2500.0, "vehicle_s": 100.0, "len_m": 300.0, "osm_way_id": 21},
        {"u": 5, "v": 2, "walk_s": 2500.0, "vehicle_s": 100.0, "len_m": 300.0, "osm_way_id": 22},
    ]
    # Note: pattern 1 (lower ID) serves small pop (50); pattern 99 (higher ID) serves large pop (400).
    # In build_multimodal_graph, street 0 veh edges are 2,3; street 3 veh edges are 14,15.
    pats = [
        TransitPattern(
            route_pattern_id=1, stop_nodes=[0, 2], ride_times_s=[100.0], headway_s=60.0, seg_road_edges=[[2, 3]]
        ),
        TransitPattern(
            route_pattern_id=99, stop_nodes=[1, 2], ride_times_s=[100.0], headway_s=60.0, seg_road_edges=[[14, 15]]
        ),
    ]
    bundle = compile_csr_bundle(build_multimodal_graph(6, street, transit_patterns=pats))
    blocked = np.zeros(bundle.n_edges, dtype=bool)
    blocked[bundle.osm_way_id == 10] = True
    blocked[bundle.osm_way_id == 20] = True
    scen_veh_fwd = build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=blocked, reverse=False)

    hex_snap = np.array([0, 1], dtype=np.int32)
    hex_pop = np.array([50.0, 400.0], dtype=np.float64)
    base_hex = np.array([200.0, 200.0], dtype=np.float64)
    scen_hex = np.array([5000.0, 5000.0], dtype=np.float64)

    res = evaluate_plan_c_short_turns_and_celf(
        bundle,
        blocked,
        scen_veh_fwd,
        facility_nodes=[2],
        hex_snap_nodes=hex_snap,
        hex_pop=hex_pop,
        base_times=base_hex,
        scen_times=scen_hex,
        connect_limit_s=1800.0,
        max_detour_m=1500.0,
        apply_cap=1,
    )
    assert res.short_turns_feasible_total == 2
    assert res.short_turns_applied_count == 1
    assert res.applied_extensions[0].route_pattern_id == 99
    assert res.people_restored_by_short_turns == pytest.approx(400.0)
    assert res.remaining_cut_off == pytest.approx(50.0)

    # Also verify patched weight never shortens below original bus segment weight (and >= MIN_W)
    assert res.ranked_extensions[0].patched_weight_s >= max(
        MIN_W, float(bundle.w_transit[res.ranked_extensions[0].extension.edge_id])
    )


def test_patched_weight_never_shortens_below_original_segment() -> None:
    """Even when open-road detour is faster than scheduled bus ride, patched weight >= orig bus weight."""
    street = [
        {"u": 0, "v": 1, "walk_s": 2500.0, "vehicle_s": 50.0, "len_m": 400.0, "osm_way_id": 10},
        {"u": 0, "v": 2, "walk_s": 2500.0, "vehicle_s": 10.0, "len_m": 200.0, "osm_way_id": 20},
        {"u": 2, "v": 1, "walk_s": 2500.0, "vehicle_s": 10.0, "len_m": 200.0, "osm_way_id": 21},
    ]
    pat = TransitPattern(
        route_pattern_id=7, stop_nodes=[0, 1], ride_times_s=[500.0], headway_s=60.0, seg_road_edges=[[2, 3]]
    )
    bundle = compile_csr_bundle(build_multimodal_graph(3, street, transit_patterns=[pat]))
    blocked = np.zeros(bundle.n_edges, dtype=bool)
    blocked[bundle.osm_way_id == 10] = True
    scen_veh_fwd = build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=blocked, reverse=False)

    res = evaluate_plan_c_short_turns_and_celf(
        bundle,
        blocked,
        scen_veh_fwd,
        facility_nodes=[1],
        hex_snap_nodes=np.array([0], dtype=np.int32),
        hex_pop=np.array([100.0], dtype=np.float64),
        base_times=np.array([530.0], dtype=np.float64),
        scen_times=np.array([5000.0], dtype=np.float64),
        connect_limit_s=1800.0,
    )
    assert res.short_turns_applied_count == 1
    assert res.applied_extensions[0].detour_time_s == pytest.approx(20.0)
    assert res.ranked_extensions[0].patched_weight_s == pytest.approx(500.0)
    assert res.fleet_needed_buses == 1  # added_detour_s == 0 -> 1 bus


def test_reconstruct_and_validate_open_vehicle_path() -> None:
    bundle, blocked, scen_veh_fwd, *_ = _make_toy_plan_c_city()

    # Valid open detour path 0 -> 4 -> 1
    pred = np.array([-9999, 4, -9999, -9999, 0, -9999, -9999], dtype=np.int32)
    path = reconstruct_node_path(pred, 1, max_hops=400)
    assert path == [0, 4, 1]
    assert validate_open_vehicle_path(bundle, blocked, path, scen_veh_weights=scen_veh_fwd)

    # Rejects direct path crossing blocked Bridge X (0 -> 1)
    assert not validate_open_vehicle_path(bundle, blocked, [0, 1])
    assert not validate_open_vehicle_path(bundle, blocked, [0, 1], scen_veh_weights=scen_veh_fwd)

    # Rejects path even if only VEHICLE edge is blocked while parallel WALK edge remains open
    veh_only_blocked = np.zeros(bundle.n_edges, dtype=bool)
    veh_only_blocked[(bundle.osm_way_id == 900) & (bundle.layer == int(EdgeLayer.VEHICLE))] = True
    assert not validate_open_vehicle_path(bundle, veh_only_blocked, [0, 1])

    # Rejects non-existent hop, empty path, and single-node path
    assert not validate_open_vehicle_path(bundle, blocked, [0, 6])
    assert not validate_open_vehicle_path(bundle, blocked, [])
    assert not validate_open_vehicle_path(bundle, blocked, [0])

    # Hop cap and cycle guards in reconstruct_node_path
    assert reconstruct_node_path(pred, 1, max_hops=1) == []
    assert reconstruct_node_path(pred, 99, max_hops=400) == []
    cyclic = np.array([1, 0], dtype=np.int32)
    assert reconstruct_node_path(cyclic, 0, max_hops=400) == []


def test_pct_all_three_le_min_per_type_toy_city() -> None:
    """Real `compute_all_three_metrics` guarantees all-three share <= min(per-type share)."""
    from anvexa.api.loader import LiveCityBundle, compute_all_three_metrics
    from anvexa.api.schemas import FacilityItem, HexZone
    from anvexa.config import load_assumptions

    # Hex nodes 0, 1, 2, 3 with pops [100, 200, 300, 400] (total = 1000).
    # Facilities: hospital at 10, school at 11, market at 12.
    # - Hex 0 (100): reaches H, S, M within 1800s -> all-three OK
    # - Hex 1 (200): reaches H, M only (S > 1800s)
    # - Hex 2 (300): reaches S, M only (H > 1800s)
    # - Hex 3 (400): reaches H, S only (M > 1800s)
    # Each direct edge is 900s walk/vehicle (<= 1800s); any 3-hop detour via another hex is 2700s (> 1800s).
    street = [
        {"u": 0, "v": 10, "walk_s": 900.0, "vehicle_s": 900.0, "len_m": 900.0, "osm_way_id": 1},
        {"u": 0, "v": 11, "walk_s": 900.0, "vehicle_s": 900.0, "len_m": 900.0, "osm_way_id": 2},
        {"u": 0, "v": 12, "walk_s": 900.0, "vehicle_s": 900.0, "len_m": 900.0, "osm_way_id": 3},
        {"u": 1, "v": 10, "walk_s": 900.0, "vehicle_s": 900.0, "len_m": 900.0, "osm_way_id": 4},
        {"u": 1, "v": 12, "walk_s": 900.0, "vehicle_s": 900.0, "len_m": 900.0, "osm_way_id": 5},
        {"u": 2, "v": 11, "walk_s": 900.0, "vehicle_s": 900.0, "len_m": 900.0, "osm_way_id": 6},
        {"u": 2, "v": 12, "walk_s": 900.0, "vehicle_s": 900.0, "len_m": 900.0, "osm_way_id": 7},
        {"u": 3, "v": 10, "walk_s": 900.0, "vehicle_s": 900.0, "len_m": 900.0, "osm_way_id": 8},
        {"u": 3, "v": 11, "walk_s": 900.0, "vehicle_s": 900.0, "len_m": 900.0, "osm_way_id": 9},
    ]
    bundle = compile_csr_bundle(build_multimodal_graph(13, street))
    pop = np.array([100.0, 200.0, 300.0, 400.0], dtype=np.float64)
    snap = np.array([0, 1, 2, 3], dtype=np.int32)
    hex_ids = [f"h{i}" for i in range(4)]
    hex_zones = [
        HexZone(
            hex_id=f"h{i}",
            ward="W1",
            population=float(pop[i]),
            center=(0.0, 0.0),
            polygon=[(0.0, 0.0), (0.01, 0.0), (0.01, 0.01), (0.0, 0.0)],
            side="north",
            elevation_rank=i,
        )
        for i in range(4)
    ]
    facilities = [
        FacilityItem(id="f_h", name="H", type="hospital", lon=0.0, lat=0.0, open=True),
        FacilityItem(id="f_s", name="S", type="school", lon=0.0, lat=0.0, open=True),
        FacilityItem(id="f_m", name="M", type="market", lon=0.0, lat=0.0, open=True),
    ]
    live = LiveCityBundle(
        snapshot_dir=Path("."),
        manifest={"mode": "toy"},
        tag_coverage={},
        wards_geojson={},
        graph=bundle,
        assumptions_hash="toyhash",
        data_year=2025,
        crs_epsg=None,
        is_synthetic=True,
        node_lon=None,
        node_lat=None,
        hex_ids=hex_ids,
        hex_wards=["W1"] * 4,
        hex_pop=pop,
        hex_snap_nodes=snap,
        hex_zones=hex_zones,
        facilities=facilities,
        fac_nodes=np.array([10, 11, 12], dtype=np.int32),
        fac_types=["hospital", "school", "market"],
        fac_hand_m=np.full(3, np.nan, dtype=np.float64),
        bridges=[],
        bridge_edge_ids={},
        way_to_edges={},
        is_underpass_edge=np.zeros(bundle.n_edges, dtype=bool),
        is_dry_flyover_edge=np.zeros(bundle.n_edges, dtype=bool),
        flood_hand_m=np.full(bundle.n_edges, np.nan, dtype=np.float64),
        curve_discharges=np.array([0.0, 100000.0], dtype=np.float64),
        curve_stages_m=np.array([0.0, 10.0], dtype=np.float64),
    )
    assumptions = load_assumptions(Path(__file__).resolve().parents[1] / "config" / "assumptions.default.json")
    base_pct, scen_pct, loss_pp, share = compute_all_three_metrics(
        live,
        assumptions,
        stage_m=0.0,
        blocked_bridge_ids=[],
        blocked_edge_ids=[],
        limit_s=1800,
        connect_limit_override=1800,
    )
    # Per-type reachable shares: H={0,1,3}=70%, S={0,2,3}=80%, M={0,1,2}=60%; min=60%
    assert base_pct == pytest.approx(10.0)
    assert scen_pct == pytest.approx(10.0)
    assert loss_pp == pytest.approx(0.0)
    assert share == pytest.approx(0.0)
    assert scen_pct <= 60.0 + 1e-12
