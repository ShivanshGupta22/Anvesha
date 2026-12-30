"""Invariant unit tests for Track 0.1 (bridge approach HAND) and Track 0.2 (connected inundation).

Note: NEVER assert flood precision/recall metrics in pytest — validation accuracy is
reported descriptively in docs/validation/flood_extent.md.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.transform import from_origin

from anvexa.flood.hand_model import (
    compute_connected_inundation_mask,
    compute_raw_inundation_mask,
    raster_pixel_areas_km2,
    resample_bridge_endpoints_hand,
    resample_single_bridge_approach_hand,
    trace_approach_points_from_graph,
)
from anvexa.flood.scenarios import build_flood_closure_mask
from anvexa.ingest.bridges import find_asset_threshold_override


def test_approach_hand_ignores_misaligned_zero_and_picks_min_positive() -> None:
    # Endpoints (0 m) hit misaligned 0.0 channel pixels; approach samples at 30/60/100 m are positive.
    pts = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [-30.0, 0.0],
            [40.0, 0.0],
            [-60.0, 0.0],
            [70.0, 0.0],
            [-100.0, 0.0],
            [110.0, 0.0],
        ],
        dtype=np.float64,
    )
    dists = [0.0, 0.0, 30.0, 30.0, 60.0, 60.0, 100.0, 100.0]
    vals = np.array([0.0, 0.0, 0.0, 4.2, 2.5, 5.1, np.nan, 3.8], dtype=np.float32)

    res = resample_single_bridge_approach_hand(pts, dists, lambda _xy: vals, sample_method="test")
    assert res.hand_unreliable is False
    assert res.hand_m == pytest.approx(2.5)
    assert res.n_zero == 3
    assert res.n_nonfinite == 1
    assert res.n_positive == 4
    assert "fixed_from_approach_resample" in res.reason


def test_approach_hand_all_zero_or_nonfinite_sets_hand_unreliable() -> None:
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [-30.0, 0.0], [40.0, 0.0]], dtype=np.float64)
    dists = [0.0, 0.0, 30.0, 30.0]
    vals_zero = np.array([0.0, 0.0, 0.0, np.nan], dtype=np.float32)

    res = resample_single_bridge_approach_hand(pts, dists, lambda _xy: vals_zero, sample_method="test")
    assert res.hand_unreliable is True
    assert math.isnan(res.hand_m)
    assert res.n_positive == 0
    assert res.n_zero == 3
    assert res.n_nonfinite == 1
    assert "all_samples_zero_or_nonfinite" in res.reason

    # Scenario closure mask must NOT auto-close edges marked hand_unreliable=True
    mask = build_flood_closure_mask(
        n_edges=2,
        edge_hand_m=np.array([0.0, 1.0], dtype=np.float32),
        stage_m=5.0,
        hand_unreliable=np.array([True, False], dtype=bool),
    )
    assert bool(mask[0]) is False
    assert bool(mask[1]) is True

    # Manual closures still override hand_unreliable
    mask_manual = build_flood_closure_mask(
        n_edges=2,
        edge_hand_m=np.array([0.0, 1.0], dtype=np.float32),
        stage_m=5.0,
        manual_closed_edges=[0],
        hand_unreliable=np.array([True, False], dtype=bool),
    )
    assert bool(mask_manual[0]) is True


def test_trace_approach_points_graph_and_fallback() -> None:
    # Linear road: 0 --(50m)-- 1 --(bridge 20m)-- 2 --(40m)-- 3 --(80m)-- 4
    node_xy = np.array([[0.0, 0.0], [50.0, 0.0], [70.0, 0.0], [110.0, 0.0], [190.0, 0.0]], dtype=np.float64)
    adj = [
        [(1, 50.0)],
        [(0, 50.0)],  # bridge edge 1-2 excluded via exclude_nodes
        [(3, 40.0)],
        [(2, 40.0), (4, 80.0)],
        [(3, 80.0)],
    ]
    pts, dists, method = trace_approach_points_from_graph(1, 2, adj, node_xy, distances_m=(30.0, 60.0, 100.0))
    assert method == "graph_approach+deck_ext_fallback"
    assert len(pts) == 8  # 2 endpoints + 3 distances * 2 sides
    assert list(dists[:2]) == [0.0, 0.0]

    # Convenience deck-extension wrapper also samples at 0, 30, 60, 100 m on both ends
    res = resample_bridge_endpoints_hand(
        (50.0, 0.0),
        (70.0, 0.0),
        lambda xy: np.where(np.abs(xy[:, 0] - 60.0) <= 15.0, 0.0, 3.5),
    )
    assert res.hand_unreliable is False
    assert res.hand_m == pytest.approx(3.5)


def test_connected_inundation_never_floods_isolated_pond() -> None:
    # 7x7 grid: river channel runs along column 1; isolated pond sits at (5, 5) behind a 20 m ridge.
    hand = np.full((7, 7), 20.0, dtype=np.float32)
    channel = np.zeros((7, 7), dtype=bool)
    channel[:, 1] = True
    hand[:, 1] = 0.0
    hand[:, 2] = 2.0  # connected floodplain next to channel
    hand[5, 5] = 0.0  # isolated low-lying pond disconnected from channel
    hand[4, 5] = 1.0  # connected only to the isolated pond

    raw = compute_raw_inundation_mask(hand, stage_m=3.0)
    conn = compute_connected_inundation_mask(hand, stage_m=3.0, channel_mask=channel, connectivity=8)

    # Raw floods the isolated pond; connected must NOT.
    assert bool(raw[5, 5]) is True
    assert bool(raw[4, 5]) is True
    assert bool(conn[5, 5]) is False
    assert bool(conn[4, 5]) is False
    # Connected DOES flood the river channel and adjacent floodplain
    assert bool(conn[:, 1].all()) is True
    assert bool(conn[:, 2].all()) is True
    # Zero stage floods nothing
    assert not bool(compute_connected_inundation_mask(hand, stage_m=0.0, channel_mask=channel).any())


def test_connected_inundation_connectivity_and_area() -> None:
    hand = np.full((4, 4), 10.0, dtype=np.float32)
    channel = np.zeros((4, 4), dtype=bool)
    channel[0, 0] = True
    hand[0, 0] = 0.0
    hand[1, 1] = 1.0  # diagonal only

    conn8 = compute_connected_inundation_mask(hand, stage_m=2.0, channel_mask=channel, connectivity=8)
    conn4 = compute_connected_inundation_mask(hand, stage_m=2.0, channel_mask=channel, connectivity=4)
    assert bool(conn8[1, 1]) is True
    assert bool(conn4[1, 1]) is False

    tr_m = from_origin(0.0, 1000.0, 100.0, 100.0)
    areas = raster_pixel_areas_km2((4, 4), tr_m, is_geographic=False)
    assert float(areas[0, 0]) == pytest.approx(0.01)


@settings(max_examples=80, deadline=None)
@given(
    grid_vals=st.lists(st.floats(min_value=0.0, max_value=15.0, allow_nan=False, allow_infinity=False), min_size=25, max_size=25),
    s1=st.floats(min_value=0.0, max_value=15.0, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=0.0, max_value=15.0, allow_nan=False, allow_infinity=False),
    connectivity=st.sampled_from([4, 8]),
)
def test_connected_inundation_monotone_in_stage(
    grid_vals: list[float],
    s1: float,
    delta: float,
    connectivity: int,
) -> None:
    s2 = s1 + delta
    hand = np.asarray(grid_vals, dtype=np.float32).reshape((5, 5))
    channel = np.zeros((5, 5), dtype=bool)
    channel[:, 0] = True

    raw1 = compute_raw_inundation_mask(hand, s1)
    raw2 = compute_raw_inundation_mask(hand, s2)
    conn1 = compute_connected_inundation_mask(hand, s1, channel, connectivity=connectivity)
    conn2 = compute_connected_inundation_mask(hand, s2, channel, connectivity=connectivity)

    # Subset invariant: connected <= raw at every stage
    assert np.all(raw1[conn1])
    assert np.all(raw2[conn2])
    # Monotonicity invariant: raising stage never un-floods any pixel
    assert np.all(raw2[raw1])
    assert np.all(conn2[conn1])


def test_asset_threshold_override_matching_generic() -> None:
    overrides = [
        {"name": "Alpha Crossing", "discharge_cusecs": 18000, "source": "news_report"},
        {"name": "Beta Bridge", "discharge_cusecs": 54000, "source": "agency_gauge"},
    ]
    hit = find_asset_threshold_override("Saint Alpha Crossing", overrides)
    assert hit == ("Alpha Crossing", 18000.0, "news_report")
    assert find_asset_threshold_override("Gamma Flyover", overrides) is None
