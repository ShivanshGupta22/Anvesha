"""Track 0.3: Two Limits (connect_limit_s vs search_limit_s) and excess-time KPI tests."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from anvexa.graph import ModeView, build_view_weights, compile_csr_bundle, edges_from_simple
from anvexa.graph.router import (
    DEFAULT_SEARCH_LIMIT_S as ROUTER_DEFAULT_SEARCH_LIMIT_S,
    route_all_views,
    route_reverse_multisource,
)
from anvexa.metrics.accessibility import (
    DEFAULT_CONNECT_LIMITS_S,
    DEFAULT_SEARCH_LIMIT_S,
    KPIReport,
    compute_kpis,
)
from tests.fixtures.toy_city import (
    TOY_EDGES,
    TOY_HEX_POP,
    TOY_HOSPITAL_LIMIT_S,
    TOY_HOSPITAL_NODE,
)


def test_default_limit_constants() -> None:
    assert DEFAULT_CONNECT_LIMITS_S == {
        "hospital": 1800.0,
        "school": 1500.0,
        "market": 1800.0,
    }
    assert DEFAULT_SEARCH_LIMIT_S == 7200.0
    assert ROUTER_DEFAULT_SEARCH_LIMIT_S == 7200.0


def test_toy_city_gate_1500_to_2500_cutoff_and_excess_time() -> None:
    """Gate: hex pushed 1500 s -> 2500 s counts as cut off AND shows +1000 s excess time."""
    # Node 0 (hex, pop=120) -> Node 1 (hospital) via:
    #   - direct bridge: 1500 s (directed edge IDs 0, 1)
    #   - detour via node 2: 1200 s + 1300 s = 2500 s
    simple = [
        (0, 1, 1500.0),
        (0, 2, 1200.0),
        (2, 1, 1300.0),
    ]
    bundle = compile_csr_bundle(edges_from_simple(3, simple, directed=False))
    rev_base = build_view_weights(bundle, ModeView.VEHICLE, reverse=True)
    res_base = route_reverse_multisource(
        bundle, [1], rev_base, search_limit_s=7200.0, return_predecessors=False
    )
    assert res_base.limit_s == 7200.0
    assert res_base.dist[0] == pytest.approx(1500.0)

    # Disable direct bridge (edges 0 and 1); detour keeps arrival finite at 2500 s
    disabled = np.zeros(bundle.n_edges, dtype=bool)
    disabled[[0, 1]] = True
    rev_scen = build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=disabled, reverse=True)
    res_scen = route_reverse_multisource(
        bundle, [1], rev_scen, search_limit_s=7200.0, return_predecessors=False
    )
    assert res_scen.limit_s == 7200.0
    assert np.isfinite(res_scen.dist[0])
    assert res_scen.dist[0] == pytest.approx(2500.0)

    pop = np.array([120.0], dtype=np.float64)
    kpi = compute_kpis(
        res_base.dist[[0]],
        res_scen.dist[[0]],
        pop,
        connect_limit_s=1800.0,
        search_limit_s=7200.0,
    )
    assert isinstance(kpi, KPIReport)
    assert kpi.connect_limit_s == 1800.0
    assert kpi.search_limit_s == 7200.0
    # Cut off because 2500 > connect_limit_s (1800)
    assert kpi.people_cut_off == pytest.approx(120.0)
    assert kpi.pct_cut_off == pytest.approx(1.0)
    # NOT truncated to inf because 2500 <= search_limit_s (7200)
    assert kpi.newly_unreachable_pop == pytest.approx(0.0)
    # Excess time preserved in all delay metrics
    assert kpi.fixed_cohort_delta_s == pytest.approx(1000.0)
    assert kpi.excess_time_p90_s == pytest.approx(1000.0)
    assert kpi.person_minutes_lost == pytest.approx(120.0 * 1000.0 / 60.0)
    assert kpi.share_delayed_gt_600s == pytest.approx(1.0)
    assert kpi.p50_scenario_fixed_s == pytest.approx(2500.0)
    assert kpi.p90_scenario_fixed_s == pytest.approx(2500.0)


def test_router_default_search_limit_preserves_late_arrivals() -> None:
    """Default Dijkstra limit is 7200 s so a 5000 s path stays finite unless capped."""
    bundle = compile_csr_bundle(edges_from_simple(2, [(0, 1, 5000.0)], directed=False))
    rev_w = build_view_weights(bundle, ModeView.VEHICLE, reverse=True)

    res_default = route_reverse_multisource(bundle, [1], rev_w, return_predecessors=False)
    assert res_default.limit_s == 7200.0
    assert res_default.dist[0] == pytest.approx(5000.0)

    # Explicit search_limit_s overrides limit_s
    res_override = route_reverse_multisource(
        bundle, [1], rev_w, limit_s=1800.0, search_limit_s=7200.0, return_predecessors=False
    )
    assert res_override.limit_s == 7200.0
    assert res_override.dist[0] == pytest.approx(5000.0)

    # Explicit legacy limit_s=3600.0 stays backwards compatible
    res_legacy = route_reverse_multisource(bundle, [1], rev_w, limit_s=3600.0, return_predecessors=False)
    assert res_legacy.limit_s == 3600.0
    assert np.isinf(res_legacy.dist[0])

    # route_all_views defaults to 7200 s and forwards search_limit_s
    best, views = route_all_views(bundle, [1], views=(ModeView.VEHICLE,))
    assert best[0] == pytest.approx(5000.0)
    assert views[ModeView.VEHICLE.value].limit_s == 7200.0


def test_mixed_cohort_excess_kpis_and_wards() -> None:
    """Verify exact weighted P90, person-minutes lost, >600s share, and unreachable exclusion."""
    # Hex 0: 1000 -> 1400 (pop 100, connected, delay +400 <= 600)
    # Hex 1: 1500 -> 2500 (pop 200, cut off, delay +1000 > 600)
    # Hex 2: 1200 -> inf  (pop 100, newly unreachable, excluded from finite delay)
    # Hex 3: 2000 -> 3000 (pop 500, always unreachable, excluded from base_reach)
    # Hex 4: 1500 -> 1200 (pop 100, hypothetical faster arrival, clamped excess 0)
    base = np.array([1000.0, 1500.0, 1200.0, 2000.0, 1500.0], dtype=np.float64)
    scen = np.array([1400.0, 2500.0, np.inf, 3000.0, 1200.0], dtype=np.float64)
    pop = np.array([100.0, 200.0, 100.0, 500.0, 100.0], dtype=np.float64)
    wards = ["W1", "W1", "W2", "W2", "W1"]

    kpi = compute_kpis(
        base,
        scen,
        pop,
        connect_limit_s=1800.0,
        search_limit_s=7200.0,
        ward_ids=wards,
    )
    # base_reach: hex 0,1,2,4 -> pop_base = 500
    assert kpi.reachable_pop_base == pytest.approx(500.0)
    # cut_off: hex 1 (200) + hex 2 (100) = 300
    assert kpi.people_cut_off == pytest.approx(300.0)
    assert kpi.pct_cut_off == pytest.approx(0.6)
    assert kpi.newly_unreachable_pop == pytest.approx(100.0)
    assert kpi.always_unreachable_pop == pytest.approx(500.0)
    # delayed_cohort: hex 0 (excess 400, pop 100), hex 1 (excess 1000, pop 200), hex 4 (excess 0, pop 100)
    # total delay pop = 400 -> sorted: (0, 100) cum 0.25, (400, 100) cum 0.50, (1000, 200) cum 1.00 -> P90 = 1000
    assert kpi.excess_time_p90_s == pytest.approx(1000.0)
    assert kpi.person_minutes_lost == pytest.approx((100 * 400 + 200 * 1000 + 100 * 0) / 60.0)
    # share_delayed_gt_600s = pop(hex 1) / pop_base = 200 / 500 = 0.4
    assert kpi.share_delayed_gt_600s == pytest.approx(0.4)
    # fixed_cohort_delta_s uses finite signed deltas over delayed_cohort: (40000 + 200000 - 30000) / 400 = 525.0
    assert kpi.fixed_cohort_delta_s == pytest.approx(525.0)
    assert kpi.by_ward["W1"]["excess_time_p90_s"] == pytest.approx(1000.0)
    assert kpi.by_ward["W1"]["share_delayed_gt_600s"] == pytest.approx(0.5)
    assert np.isnan(kpi.by_ward["W2"]["excess_time_p90_s"])
    assert kpi.by_ward["W2"]["person_minutes_lost"] == pytest.approx(0.0)


def test_canonical_toy_city_legacy_vs_two_limit() -> None:
    """Legacy call keeps 0s fixed delta; explicit search_limit_s includes late arrivals (3300s)."""
    simple = [(u, v, w) for u, v, w, _name in TOY_EDGES]
    bundle = compile_csr_bundle(edges_from_simple(6, simple, directed=False))
    rev_base = build_view_weights(bundle, ModeView.VEHICLE, reverse=True)
    res_base = route_reverse_multisource(bundle, [TOY_HOSPITAL_NODE], rev_base, search_limit_s=7200.0)

    disabled = np.zeros(bundle.n_edges, dtype=bool)
    disabled[[4, 5]] = True
    rev_x = build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=disabled, reverse=True)
    res_x = route_reverse_multisource(bundle, [TOY_HOSPITAL_NODE], rev_x, search_limit_s=7200.0)

    hex_nodes = np.array(list(TOY_HEX_POP.keys()), dtype=np.int32)
    hex_pop = np.array(list(TOY_HEX_POP.values()), dtype=np.float64)

    # Legacy signature (no search_limit_s kwarg): fixed_cohort_delta_s stays 0.0 for backwards compat,
    # while new excess-time KPIs still reflect the 3300 s late arrivals.
    legacy = compute_kpis(res_base.dist[hex_nodes], res_x.dist[hex_nodes], hex_pop, limit_s=TOY_HOSPITAL_LIMIT_S)
    assert legacy.fixed_cohort_delta_s == pytest.approx(0.0)
    assert legacy.excess_time_p90_s == pytest.approx(2700.0)
    assert legacy.person_minutes_lost == pytest.approx((300 * 1500 + 100 * 2700) / 60.0)
    assert legacy.share_delayed_gt_600s == pytest.approx(0.80)

    # Explicit two-limit call: fixed_cohort_delta_s includes nodes 0 (+1500) & 2 (+2700)
    two_lim = compute_kpis(
        res_base.dist[hex_nodes],
        res_x.dist[hex_nodes],
        hex_pop,
        connect_limit_s=1800.0,
        search_limit_s=7200.0,
    )
    assert two_lim.pct_cut_off == pytest.approx(0.80)
    assert two_lim.fixed_cohort_delta_s == pytest.approx((300 * 1500 + 100 * 2700) / 500.0)
    assert two_lim.excess_time_p90_s == pytest.approx(2700.0)
    assert two_lim.person_minutes_lost == pytest.approx(12000.0)
    assert two_lim.share_delayed_gt_600s == pytest.approx(0.80)


def test_school_limit_and_search_limit_truncation_edge_cases() -> None:
    # School connect_limit=1500: 1200 -> 1700 is cut off, +500 s excess (<= 600 s so share_delayed == 0)
    kpi_school = compute_kpis(
        np.array([1200.0]),
        np.array([1700.0]),
        np.array([50.0]),
        connect_limit_s=DEFAULT_CONNECT_LIMITS_S["school"],
        search_limit_s=7200.0,
    )
    assert kpi_school.pct_cut_off == pytest.approx(1.0)
    assert kpi_school.fixed_cohort_delta_s == pytest.approx(500.0)
    assert kpi_school.excess_time_p90_s == pytest.approx(500.0)
    assert kpi_school.person_minutes_lost == pytest.approx(50.0 * 500.0 / 60.0)
    assert kpi_school.share_delayed_gt_600s == pytest.approx(0.0)

    # Precomputed time above search_limit_s (8000 > 7200) is excluded from finite delay cohort
    kpi_over = compute_kpis(
        np.array([1000.0]),
        np.array([8000.0]),
        np.array([50.0]),
        connect_limit_s=1800.0,
        search_limit_s=7200.0,
    )
    assert kpi_over.newly_unreachable_pop == pytest.approx(50.0)
    assert np.isnan(kpi_over.excess_time_p90_s)
    assert kpi_over.person_minutes_lost == pytest.approx(0.0)
    assert kpi_over.share_delayed_gt_600s == pytest.approx(0.0)
