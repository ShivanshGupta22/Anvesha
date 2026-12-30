"""Track 0.6 & 0.7 tests: vectorized propagate_bus_closures + depth-speed/congestion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from anvexa import MIN_W
from anvexa.flood.depth_speed import (
    DEFAULT_CLOSURE_DEPTH_M,
    apply_congestion_factor,
    apply_depth_speed_weights,
    compute_water_depth_m,
    depth_to_speed_factor,
)
from anvexa.flood.scenarios import build_flood_closure_mask
from anvexa.graph.csr_engine import (
    GraphBundle,
    build_view_weights,
    compile_csr_bundle,
    propagate_bus_closures,
)
from anvexa.graph.multimodal import EdgeFlag, ModeView, TransitPattern, build_multimodal_graph

_PUNE_GRAPH_NPZ = Path(__file__).resolve().parents[2] / "data" / "snapshots" / "pune" / "graph.npz"


def _ref_propagate_bus_closures(bundle: GraphBundle, disabled_edges: np.ndarray) -> np.ndarray:
    """Original Python reference implementation (pre-Track 0.7)."""
    out = np.asarray(disabled_edges, dtype=bool).copy()
    if len(bundle.seg_road_edge_ids) == 0 or len(bundle.seg_indptr) <= 1:
        return out
    n_check = min(bundle.n_edges, len(bundle.seg_indptr) - 1)
    for eid in range(n_check):
        s, e = int(bundle.seg_indptr[eid]), int(bundle.seg_indptr[eid + 1])
        if s < e and np.any(out[bundle.seg_road_edge_ids[s:e]]):
            out[eid] = True
    return out


def _make_stub_bundle(n_edges: int, seg_indptr: np.ndarray, seg_road_edge_ids: np.ndarray) -> GraphBundle:
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_f64 = np.empty(0, dtype=np.float64)
    w = np.full(n_edges, 10.0, dtype=np.float64)
    return GraphBundle(
        n_nodes=1,
        indptr=np.zeros(2, dtype=np.int32),
        indices=empty_i32,
        edge_id_of_csr_pos=empty_i32,
        rev_indptr=np.zeros(2, dtype=np.int32),
        rev_indices=empty_i32,
        rev_pos_to_edge_id=empty_i32,
        w_walk=w,
        w_vehicle=w,
        w_transit=w,
        layer=np.zeros(n_edges, dtype=np.uint8),
        flags=np.zeros(n_edges, dtype=np.uint32),
        len_m=np.zeros(n_edges, dtype=np.float32),
        hand_m=np.zeros(n_edges, dtype=np.float32),
        slope_pct=np.zeros(n_edges, dtype=np.float32),
        osm_way_id=np.zeros(n_edges, dtype=np.int64),
        route_pattern_id=np.full(n_edges, -1, dtype=np.int32),
        seg_indptr=np.asarray(seg_indptr, dtype=np.int32),
        seg_road_edge_ids=np.asarray(seg_road_edge_ids, dtype=np.int32),
        node_xy=np.zeros((1, 2), dtype=np.float64),
        node_kind=np.zeros(1, dtype=np.uint8),
    )


# --- Track 0.7: Vectorized propagate_bus_closures ---


def test_propagate_bus_closures_edge_cases() -> None:
    # Empty segments & empty mask
    b_empty = _make_stub_bundle(5, np.zeros(6, dtype=np.int32), np.empty(0, dtype=np.int32))
    m_false = np.zeros(5, dtype=bool)
    assert np.array_equal(propagate_bus_closures(b_empty, m_false), m_false)

    # Zero-length segments at start, middle, and end (classic reduceat trap!)
    # Road edges: 0, 1; transit segments: eid 2=[], eid 3=[0, 1], eid 4=[], eid 5=[1], eid 6=[]
    seg_indptr = np.array([0, 0, 0, 0, 2, 2, 3, 3], dtype=np.int32)
    seg_ids = np.array([0, 1, 1], dtype=np.int32)
    b_zeros = _make_stub_bundle(7, seg_indptr, seg_ids)
    for mask in [
        np.array([False, False, False, False, False, False, False]),
        np.array([True, False, False, False, False, False, False]),
        np.array([False, True, False, False, False, False, False]),
        np.array([False, False, True, False, False, False, False]),
        np.array([True, True, True, True, True, True, True]),
    ]:
        expected = _ref_propagate_bus_closures(b_zeros, mask)
        got = propagate_bus_closures(b_zeros, mask)
        assert got.dtype == bool
        assert np.array_equal(got, expected)

    # Leading/middle/trailing empty segments with distinct road refs
    seg_indptr_gap = np.array([0, 0, 0, 0, 2, 4, 6, 6], dtype=np.int32)
    seg_ids_gap = np.array([0, 0, 0, 0, 1, 0], dtype=np.int32)
    b_gap = _make_stub_bundle(7, seg_indptr_gap, seg_ids_gap)
    m_gap = np.array([False, True, False, False, False, False, False])
    assert np.array_equal(propagate_bus_closures(b_gap, m_gap), _ref_propagate_bus_closures(b_gap, m_gap))

    # Empty disabled_edges array
    assert len(propagate_bus_closures(b_zeros, np.empty(0, dtype=bool))) == 0


def test_propagate_bus_closures_non_contiguous_slices() -> None:
    """Explicitly exercise non-contiguous segment fallback in propagate_bus_closures."""
    # Road edges: 0, 1, 2; transit segments:
    # eid 0..2 -> empty [0, 0)
    # eid 3 -> [0, 2), eid 4 -> [2, 0) (empty, skipped), eid 5 -> [0, 1), eid 6 -> [1, 3)
    seg_indptr = np.array([0, 0, 0, 0, 2, 0, 1, 3], dtype=np.int32)
    seg_ids = np.array([0, 1, 2], dtype=np.int32)
    b = _make_stub_bundle(7, seg_indptr, seg_ids)
    for mask in [
        np.array([True, False, False, False, False, False, False]),
        np.array([False, True, False, False, False, False, False]),
        np.array([False, False, True, False, False, False, False]),
        np.array([False, False, False, False, True, False, False]),
    ]:
        assert np.array_equal(propagate_bus_closures(b, mask), _ref_propagate_bus_closures(b, mask))


def test_propagate_bus_closures_matches_ref_on_full_pune() -> None:
    if not _PUNE_GRAPH_NPZ.exists():
        pytest.skip("Pune snapshot not on disk")
    d = np.load(_PUNE_GRAPH_NPZ)
    n_edges = len(d["w_walk"])
    b = _make_stub_bundle(n_edges, d["seg_indptr"], d["seg_road_edge_ids"])
    is_up = (d["flags"] & np.uint32(EdgeFlag.UNDERPASS)) != 0
    mask_q40k = build_flood_closure_mask(n_edges, d["hand_m"], stage_m=8.009, is_underpass=is_up)

    rng = np.random.default_rng(20270101)
    for mask in [
        np.zeros(n_edges, dtype=bool),
        mask_q40k,
        rng.random(n_edges) < 0.001,
        rng.random(n_edges) < 0.01,
        rng.random(n_edges) < 0.15,
    ]:
        expected = _ref_propagate_bus_closures(b, mask)
        got = propagate_bus_closures(b, mask)
        assert np.array_equal(got, expected)


@settings(max_examples=80, deadline=None)
@given(
    n_road=st.integers(min_value=1, max_value=25),
    n_transit=st.integers(min_value=0, max_value=20),
    p_block=st.floats(min_value=0.0, max_value=1.0),
    seed=st.integers(min_value=1, max_value=100000),
)
def test_hypothesis_propagate_bus_closures_exact_equality(
    n_road: int,
    n_transit: int,
    p_block: float,
    seed: int,
) -> None:
    """Vectorized propagate_bus_closures equals the Python reference on random CSR graphs."""
    rng = np.random.default_rng(seed)
    n_edges = n_road + n_transit

    seg_indptr = np.zeros(n_edges + 1, dtype=np.int32)
    seg_chunks: list[np.ndarray] = []
    cursor = 0
    for eid in range(n_edges):
        if eid >= n_road and rng.random() < 0.65:
            # Mix of zero-length and multi-edge segments referencing road edges
            k = int(rng.integers(0, min(8, n_road) + 1))
            if k > 0:
                seg_chunks.append(rng.integers(0, n_road, size=k, dtype=np.int32))
                cursor += k
        seg_indptr[eid + 1] = cursor

    seg_ids = np.concatenate(seg_chunks) if seg_chunks else np.empty(0, dtype=np.int32)
    bundle = _make_stub_bundle(n_edges, seg_indptr, seg_ids)
    mask = rng.random(n_edges) < p_block

    expected = _ref_propagate_bus_closures(bundle, mask)
    got = propagate_bus_closures(bundle, mask)
    assert np.array_equal(got, expected)
    # Input array must never be mutated
    assert np.array_equal(bundle.seg_indptr, seg_indptr)


def test_build_view_weights_skips_propagation_for_non_transit_views(monkeypatch: pytest.MonkeyPatch) -> None:
    street = [{"u": 0, "v": 1, "walk_s": 500.0, "vehicle_s": 50.0}]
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

    calls = {"count": 0}
    import anvexa.graph.csr_engine as csr_mod

    orig = csr_mod.propagate_bus_closures

    def counting(b: GraphBundle, d: np.ndarray) -> np.ndarray:
        calls["count"] += 1
        return orig(b, d)

    monkeypatch.setattr(csr_mod, "propagate_bus_closures", counting)
    build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=disabled)
    build_view_weights(bundle, ModeView.WALK, disabled_edges=disabled)
    assert calls["count"] == 0

    build_view_weights(bundle, ModeView.WALK_TRANSIT, disabled_edges=disabled)
    assert calls["count"] == 1


# --- Track 0.6: Depth-Speed & Congestion ---


def test_depth_speed_basics_and_nan_honesty() -> None:
    hand = np.array([0.0, 0.15, 0.30, 1.0, np.nan], dtype=np.float64)
    depth = compute_water_depth_m(hand, stage_m=0.30)
    assert depth[0] == pytest.approx(0.30)
    assert depth[1] == pytest.approx(0.15)
    assert depth[2] == pytest.approx(0.0)
    assert depth[3] == pytest.approx(0.0)
    assert np.isnan(depth[4])

    factors = depth_to_speed_factor(depth)
    assert factors[0] == 0.0  # >= 0.30 m -> closed
    assert 0.0 < factors[1] < 1.0
    assert factors[2] == 1.0
    assert factors[3] == 1.0
    assert factors[4] == 1.0  # NaN/unknown HAND keeps speed factor 1.0 honestly

    # Default depth_speed_enabled=False leaves weights intact (binary closure view)
    base_w = np.array([10.0, 20.0, 30.0, np.inf, 40.0], dtype=np.float64)
    w_off = apply_depth_speed_weights(base_w, hand, stage_m=0.30)
    assert np.array_equal(w_off, base_w)

    # Enabled: depth >= 0.30 -> np.inf, 0.15 -> slowed, NaN HAND -> unchanged
    w_on = apply_depth_speed_weights(base_w, hand, stage_m=0.30, depth_speed_enabled=True)
    assert np.isinf(w_on[0])
    assert w_on[1] > base_w[1] and np.isfinite(w_on[1])
    assert w_on[2] == pytest.approx(base_w[2])
    assert np.isinf(w_on[3])
    assert w_on[4] == pytest.approx(base_w[4])

    # stage_m <= 0.0 -> all finite depths 0.0, NaN preserved
    d_zero = compute_water_depth_m(np.array([-1.0, 0.0, np.nan]), stage_m=0.0)
    assert d_zero[0] == 0.0 and d_zero[1] == 0.0 and np.isnan(d_zero[2])


def test_depth_speed_validation() -> None:
    w = np.array([1.0, np.inf], dtype=np.float64)
    h = np.array([0.0, 1.0], dtype=np.float64)
    with pytest.raises(ValueError, match="congestion_factor"):
        apply_congestion_factor(w, 0.9)
    with pytest.raises(ValueError, match="congestion_factor"):
        apply_depth_speed_weights(w, h, 0.1, congestion_factor=float("nan"))
    with pytest.raises(ValueError, match="closure_depth_m"):
        depth_to_speed_factor(np.array([0.1]), closure_depth_m=0.0)
    with pytest.raises(ValueError, match="NaN"):
        apply_congestion_factor(np.array([np.nan, 1.0]), 1.0)
    with pytest.raises(ValueError, match="shape"):
        apply_depth_speed_weights(w, np.array([0.0]), 0.1)


@settings(max_examples=80, deadline=None)
@given(
    hand_vals=st.lists(
        st.one_of(
            st.floats(min_value=-2.0, max_value=20.0, allow_nan=False, allow_infinity=False),
            st.just(float("nan")),
        ),
        min_size=1,
        max_size=25,
    ),
    base_vals=st.lists(
        st.one_of(
            st.floats(min_value=MIN_W, max_value=1000.0, allow_nan=False, allow_infinity=False),
            st.just(float("inf")),
        ),
        min_size=1,
        max_size=25,
    ),
    stage1=st.floats(min_value=0.0, max_value=15.0, allow_nan=False, allow_infinity=False),
    d_stage=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    cong1=st.floats(min_value=1.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    d_cong=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_depth_speed_and_congestion_monotonicity(
    hand_vals: list[float],
    base_vals: list[float],
    stage1: float,
    d_stage: float,
    cong1: float,
    d_cong: float,
) -> None:
    """Raising stage_m never raises speed factor; raising congestion_factor never lowers travel time; MIN_W holds."""
    n = min(len(hand_vals), len(base_vals))
    hand = np.asarray(hand_vals[:n], dtype=np.float64)
    base = np.asarray(base_vals[:n], dtype=np.float64)
    stage2 = stage1 + d_stage
    cong2 = cong1 + d_cong

    # 1. Speed factor monotone non-increasing in stage_m
    d1 = compute_water_depth_m(hand, stage1)
    d2 = compute_water_depth_m(hand, stage2)
    f1 = depth_to_speed_factor(d1, closure_depth_m=DEFAULT_CLOSURE_DEPTH_M)
    f2 = depth_to_speed_factor(d2, closure_depth_m=DEFAULT_CLOSURE_DEPTH_M)
    assert np.all((f1 >= 0.0) & (f1 <= 1.0))
    assert np.all((f2 >= 0.0) & (f2 <= 1.0))
    assert np.all(f2 <= f1 + 1e-15)

    # 2. Travel time monotone non-decreasing in stage_m (with depth_speed_enabled=True)
    w_s1 = apply_depth_speed_weights(base, hand, stage1, depth_speed_enabled=True, congestion_factor=cong1)
    w_s2 = apply_depth_speed_weights(base, hand, stage2, depth_speed_enabled=True, congestion_factor=cong1)
    assert not np.any(np.isnan(w_s1))
    assert not np.any(np.isnan(w_s2))
    assert np.all(w_s2 >= w_s1 - 1e-12)

    # 3. Travel time monotone non-decreasing in congestion_factor (both off & on)
    for enabled in (False, True):
        wc1 = apply_depth_speed_weights(base, hand, stage1, depth_speed_enabled=enabled, congestion_factor=cong1)
        wc2 = apply_depth_speed_weights(base, hand, stage1, depth_speed_enabled=enabled, congestion_factor=cong2)
        assert not np.any(np.isnan(wc1))
        assert not np.any(np.isnan(wc2))
        assert np.all(wc2 >= wc1 - 1e-12)
        # 4. MIN_W preserved on every finite edge
        fin1 = np.isfinite(wc1)
        fin2 = np.isfinite(wc2)
        assert np.all(wc1[fin1] >= MIN_W)
        assert np.all(wc2[fin2] >= MIN_W)
