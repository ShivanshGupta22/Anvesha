"""T19 + T26 + Part G Toy City: Core graph, routing, metrics, criticality, and CELF tests."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import scipy.sparse as sp
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.sparse.csgraph import dijkstra

from anvexa import MIN_W
from anvexa.graph import (
    EdgeFlag,
    ModeView,
    TransitPattern,
    apply_edge_mask,
    build_multimodal_graph,
    build_view_weights,
    compile_csr_bundle,
    csr_matrix_view,
    edges_from_simple,
    propagate_bus_closures,
    reconstruct_path,
    route_all_views,
    route_reverse_multisource,
)
from anvexa.metrics import (
    CrowdingStatus,
    compute_crowding,
    compute_kpis,
    estimate_corridor_demand,
    monte_carlo_criticality,
    paired_criticality,
    rank_single_edge_criticality,
)
from anvexa.recovery import (
    build_coverage_matrix,
    celf_select,
    greedy_select,
    plan_a_do_nothing,
    plan_b_heuristic,
    plan_c_celf,
)
from tests.fixtures.toy_city import (
    CELF_TOY_COVERAGE,
    CELF_TOY_EXPECTED_GAIN,
    CELF_TOY_EXPECTED_INDICES,
    CELF_TOY_K,
    CELF_TOY_POP,
    EXPECTED_BASELINE_MEAN_S,
    EXPECTED_BASELINE_TIMES,
    EXPECTED_BLOCK_X_CUT_OFF_PCT,
    EXPECTED_BLOCK_X_FIXED_COHORT_DELTA_S,
    EXPECTED_BLOCK_X_REACHABLE_MEAN_S,
    EXPECTED_BLOCK_X_TIMES,
    TOY_EDGES,
    TOY_HEX_POP,
    TOY_HOSPITAL_LIMIT_S,
    TOY_HOSPITAL_NODE,
    build_toy_csr,
)


def _toy_bundle():
    simple = [(u, v, w) for u, v, w, _name in TOY_EDGES]
    edges = edges_from_simple(6, simple, directed=False)
    bundle = compile_csr_bundle(edges)
    # Bridge X is toy edge index 2 -> directed edges 4 and 5
    bridge_x_eids = [4, 5]
    bridge_y_eids = [10, 11]
    return bundle, bridge_x_eids, bridge_y_eids


# --- Part G: Hand-checked Toy City Oracle ---


def test_toy_city_exact_oracle() -> None:
    bundle, bridge_x_eids, _ = _toy_bundle()
    rev_base = build_view_weights(bundle, ModeView.VEHICLE, reverse=True)
    res_base = route_reverse_multisource(bundle, [TOY_HOSPITAL_NODE], rev_base, limit_s=3600.0)

    for node, expected_s in EXPECTED_BASELINE_TIMES.items():
        assert res_base.dist[node] == pytest.approx(expected_s)

    # Block Bridge X with np.inf mask (no transpose, no rebuild)
    disabled = np.zeros(bundle.n_edges, dtype=bool)
    disabled[bridge_x_eids] = True
    rev_x = build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=disabled, reverse=True)
    res_x = route_reverse_multisource(bundle, [TOY_HOSPITAL_NODE], rev_x, limit_s=3600.0)

    for node, expected_s in EXPECTED_BLOCK_X_TIMES.items():
        assert res_x.dist[node] == pytest.approx(expected_s)

    hex_nodes = np.array(list(TOY_HEX_POP.keys()), dtype=np.int32)
    hex_pop = np.array(list(TOY_HEX_POP.values()), dtype=np.float64)
    kpi = compute_kpis(
        res_base.dist[hex_nodes],
        res_x.dist[hex_nodes],
        hex_pop,
        limit_s=TOY_HOSPITAL_LIMIT_S,
    )
    assert kpi.baseline_mean_s == pytest.approx(EXPECTED_BASELINE_MEAN_S)
    assert kpi.pct_cut_off == pytest.approx(EXPECTED_BLOCK_X_CUT_OFF_PCT)
    assert kpi.reachable_only_mean_s == pytest.approx(EXPECTED_BLOCK_X_REACHABLE_MEAN_S)
    assert kpi.fixed_cohort_delta_s == pytest.approx(EXPECTED_BLOCK_X_FIXED_COHORT_DELTA_S)

    # Verify path reconstruction reaches hospital
    path = reconstruct_path(res_base.predecessors, 0)
    assert path[0] == 0 and path[-1] == TOY_HOSPITAL_NODE

    # Verify sensitivity sweep covers 15/30/45/60m accurately (3300 s <= 3600 s!)
    sens_by_limit = {s["limit_s"]: s for s in kpi.sensitivity}
    assert sens_by_limit[3600.0]["pct_cut_off"] == pytest.approx(0.0)
    assert sens_by_limit[1800.0]["pct_cut_off"] == pytest.approx(0.80)


def test_toy_city_celf_oracle() -> None:
    res = celf_select(CELF_TOY_COVERAGE, CELF_TOY_POP, CELF_TOY_K)
    assert res.selected_indices == CELF_TOY_EXPECTED_INDICES
    assert res.total_gain == pytest.approx(CELF_TOY_EXPECTED_GAIN)


# --- CSR / Weight / Reverse Permutation Invariants ---


def test_zero_weight_rejected_and_inf_allowed() -> None:
    edges = edges_from_simple(2, [(0, 1, 10.0)], directed=True)
    edges.w_walk[0] = 0.0
    with pytest.raises(ValueError, match="zero-weight"):
        compile_csr_bundle(edges)

    edges.w_walk[0] = np.inf
    bundle = compile_csr_bundle(edges)
    assert np.isinf(bundle.w_walk[0])


def test_reverse_permutation_matches_transpose_exactly() -> None:
    raw_csr, _ = build_toy_csr()
    bundle, bridge_x_eids, _ = _toy_bundle()

    disabled = np.zeros(bundle.n_edges, dtype=bool)
    disabled[bridge_x_eids] = True
    rev_w = build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=disabled, reverse=True)
    rev_mat = csr_matrix_view(bundle, rev_w, reverse=True)

    # Compare against explicit transpose only inside the test oracle
    fwd_w = build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=disabled, reverse=False)
    fwd_mat = csr_matrix_view(bundle, fwd_w, reverse=False)
    trans_mat = fwd_mat.T.tocsr()

    d_rev = dijkstra(rev_mat, directed=True, indices=TOY_HOSPITAL_NODE, limit=3600.0)
    d_trans = dijkstra(trans_mat, directed=True, indices=TOY_HOSPITAL_NODE, limit=3600.0)
    assert np.allclose(d_rev, d_trans)
    assert raw_csr.shape == (6, 6)


def test_route_stop_nodes_prevent_free_transfers() -> None:
    """Two bus routes share physical stop 1; switching requires alighting and waiting headway/2."""
    pat_a = TransitPattern(route_pattern_id=10, stop_nodes=[0, 1], ride_times_s=[100.0], headway_s=600.0)
    pat_b = TransitPattern(route_pattern_id=20, stop_nodes=[1, 2], ride_times_s=[100.0], headway_s=600.0)
    edges = build_multimodal_graph(n_street_nodes=3, street_edges=[], transit_patterns=[pat_a, pat_b])
    bundle = compile_csr_bundle(edges)

    rev_w = build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=True)
    res = route_reverse_multisource(bundle, [2], rev_w, limit_s=3600.0)
    # board A (300) + ride A (100) + alight A (MIN_W) + board B (300) + ride B (100) + alight B (MIN_W)
    expected = 300.0 + 100.0 + MIN_W + 300.0 + 100.0 + MIN_W
    assert res.dist[0] == pytest.approx(expected)


def test_mode_views_oneway_and_walk_modifiers() -> None:
    street = [
        {"u": 0, "v": 1, "walk_s": 100.0, "vehicle_s": 10.0, "oneway": True, "flags": int(EdgeFlag.UNLIT)},
        {"u": 1, "v": 2, "walk_s": 100.0, "vehicle_s": 10.0, "oneway": False, "flags": int(EdgeFlag.STEPS | EdgeFlag.LIT)},
    ]
    bundle = compile_csr_bundle(build_multimodal_graph(3, street))

    # Vehicle respects oneway: 0->1 works, 1->0 is unreachable
    veh_w = build_view_weights(bundle, ModeView.VEHICLE, reverse=True)
    assert np.isclose(route_reverse_multisource(bundle, [1], veh_w).dist[0], 10.0)
    assert np.isinf(route_reverse_multisource(bundle, [0], veh_w).dist[1])

    # Walk is bidirectional even on oneway road
    walk_w = build_view_weights(bundle, ModeView.WALK, reverse=True)
    assert np.isclose(route_reverse_multisource(bundle, [0], walk_w).dist[1], 100.0)

    # Step-free disables STEPS edge
    sf_w = build_view_weights(bundle, ModeView.WALK, reverse=True, step_free=True)
    assert np.isinf(route_reverse_multisource(bundle, [2], sf_w).dist[1])

    # Safety mode penalizes UNLIT relative to LIT
    safe_w = build_view_weights(bundle, ModeView.WALK, reverse=True, safety_mode=True, steps_multiplier=1.0)
    assert route_reverse_multisource(bundle, [1], safe_w).dist[0] == pytest.approx(350.0)
    assert route_reverse_multisource(bundle, [2], safe_w).dist[1] == pytest.approx(100.0)

    # Element-wise minimum across all views
    best, _ = route_all_views(bundle, [2])
    assert best[0] == pytest.approx(20.0)


def test_bus_segment_closure_propagation() -> None:
    street = [{"u": 0, "v": 1, "walk_s": 500.0, "vehicle_s": 50.0}]
    # Directed street edge 2 is u=0->v=1 vehicle
    pat = TransitPattern(
        route_pattern_id=1,
        stop_nodes=[0, 1],
        ride_times_s=[60.0],
        headway_s=120.0,
        seg_road_edges=[[2]],
    )
    bundle = compile_csr_bundle(build_multimodal_graph(2, street, transit_patterns=[pat]))
    disabled = np.zeros(bundle.n_edges, dtype=bool)
    disabled[2] = True
    prop = propagate_bus_closures(bundle, disabled)
    assert int(np.sum(prop)) >= 2  # road edge + mapped bus ride edge


# --- Metrics: Crowding & Criticality ---


def test_crowding_thresholds() -> None:
    dem = np.array([0.0, 50.0, 86.0, 101.0], dtype=np.float64)
    cap = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
    res = compute_crowding(dem, cap)
    assert res.labels() == ["green", "green", "amber", "red"]
    assert res.n_amber == 1
    assert res.n_red == 1
    assert res.status[2] == CrowdingStatus.AMBER
    assert res.status[3] == CrowdingStatus.RED

    est = estimate_corridor_demand(1000.0, essential_trip_rate=0.12, share_using_transit=0.45)
    assert float(est) == pytest.approx(54.0)


def test_toy_city_criticality_ranking_and_mc() -> None:
    bundle, bx, by = _toy_bundle()
    groups = {"bridge_x": bx, "bridge_y": by}
    hnodes = np.array(list(TOY_HEX_POP.keys()), dtype=np.int32)
    hpop = np.array(list(TOY_HEX_POP.values()), dtype=np.float64)

    rows = rank_single_edge_criticality(bundle, groups, [TOY_HOSPITAL_NODE], hnodes, hpop, bundle.w_vehicle)
    assert rows[0].group_id == "bridge_x"
    assert rows[0].people_cut_off == pytest.approx(400.0)
    assert rows[1].group_id == "bridge_y"

    paired = paired_criticality(bundle, groups, [TOY_HOSPITAL_NODE], hnodes, hpop, bundle.w_vehicle)
    assert len(paired) == 1
    assert paired[0].people_cut_off == pytest.approx(500.0)

    mc1 = monte_carlo_criticality(bundle, groups, [TOY_HOSPITAL_NODE], hnodes, hpop, bundle.w_vehicle, n_samples=20, seed=20270101)
    mc2 = monte_carlo_criticality(bundle, groups, [TOY_HOSPITAL_NODE], hnodes, hpop, bundle.w_vehicle, n_samples=20, seed=20270101)
    assert mc1 == mc2


# --- Recovery: T22B Coverage + Plans A/B/C ---


def test_coverage_matrix_and_recovery_plans() -> None:
    cut_off = np.array([True, True, True, False], dtype=bool)
    walk = np.array(
        [
            [200.0, 900.0],
            [200.0, 200.0],
            [900.0, 200.0],
            [100.0, 100.0],
        ]
    )
    open_ride = np.array([1000.0, 1000.0])  # + 300 wait = 1300; <= 1800 if walk <= 500
    cov = build_coverage_matrix(cut_off, walk, open_ride, shuttle_wait_s=300.0, limit_s=1800.0)
    assert cov.tolist() == [[True, False], [True, True], [False, True], [False, False]]

    weights = np.array([30.0, 20.0, 30.0, 100.0])
    pa = plan_a_do_nothing(weights[cut_off])
    pb = plan_b_heuristic(cov[cut_off], weights[cut_off], k=2)
    pc = plan_c_celf(cov[cut_off], weights[cut_off], k=2)
    assert pa.people_recovered == 0.0
    assert pc.people_recovered >= pb.people_recovered
    assert pc.people_recovered == pytest.approx(80.0)


# --- Hypothesis Property Tests (T19 & T26) ---


@settings(max_examples=40, deadline=None)
@given(
    n=st.integers(min_value=3, max_value=8),
    seed=st.integers(min_value=1, max_value=10000),
)
def test_hypothesis_edge_removal_never_decreases_travel_time(n: int, seed: int) -> None:
    """T19: Disabling any subset of edges must never decrease shortest-path travel time."""
    rng = np.random.default_rng(seed)
    edges_raw: list[tuple[int, int, float]] = []
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < 0.5:
                edges_raw.append((u, v, float(rng.uniform(MIN_W, 500.0))))
    if not edges_raw:
        return
    bundle = compile_csr_bundle(edges_from_simple(n, edges_raw, directed=False))
    base_rev = apply_edge_mask(bundle.w_vehicle, None, bundle.rev_pos_to_edge_id)
    d_base = route_reverse_multisource(bundle, [0], base_rev, limit_s=3600.0, return_predecessors=False).dist

    disabled = rng.random(bundle.n_edges) < 0.4
    scen_rev = apply_edge_mask(bundle.w_vehicle, disabled, bundle.rev_pos_to_edge_id)
    d_scen = route_reverse_multisource(bundle, [0], scen_rev, limit_s=3600.0, return_predecessors=False).dist

    assert np.all(d_scen >= d_base - 1e-9)


@settings(max_examples=50, deadline=None)
@given(
    n_h=st.integers(min_value=1, max_value=12),
    n_c=st.integers(min_value=1, max_value=10),
    k=st.integers(min_value=0, max_value=10),
    seed=st.integers(min_value=1, max_value=10000),
)
def test_hypothesis_celf_equals_plain_greedy_and_submodular(n_h: int, n_c: int, k: int, seed: int) -> None:
    """T26: CELF must equal plain greedy exactly and have non-increasing marginal gains."""
    rng = np.random.default_rng(seed)
    cov = rng.random((n_h, n_c)) < 0.35
    weights = rng.uniform(0.0, 100.0, size=n_h)

    res_celf = celf_select(cov, weights, k)
    res_greedy = greedy_select(cov, weights, k)

    assert res_celf.selected_indices == res_greedy.selected_indices
    assert res_celf.total_gain == pytest.approx(res_greedy.total_gain)
    gains = res_celf.marginal_gains
    for i in range(1, len(gains)):
        assert gains[i] <= gains[i - 1] + 1e-9


@settings(max_examples=40, deadline=None)
@given(
    d1=st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    cap=st.floats(min_value=0.1, max_value=500.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_crowding_monotone_in_demand(d1: float, delta: float, cap: float) -> None:
    """T26: Crowding load ratio and status are monotone non-decreasing in demand."""
    r1 = compute_crowding(np.array([d1]), np.array([cap]))
    r2 = compute_crowding(np.array([d1 + delta]), np.array([cap]))
    assert r2.load_ratio[0] >= r1.load_ratio[0] - 1e-12
    assert r2.status[0] >= r1.status[0]
