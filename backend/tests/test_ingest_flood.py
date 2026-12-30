"""Self-contained tests for ingestion (T06B, T08, T09/T09B, T10) and flood (T13, T14/T14B)."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon

from anvexa.flood.hand_model import (
    assign_bridge_approach_hand,
    compute_hand_euclidean,
    sample_dem_points,
)
from anvexa.flood.scenarios import (
    build_flood_closure_mask,
    discharge_scenario_mask,
    discharge_to_stage_m,
    fit_monotone_calibration_curve,
)
from anvexa.ingest.bridges import classify_bridges_and_underpasses
from anvexa.ingest.demand_h3 import aggregate_worldpop_to_h3
from anvexa.ingest.gtfs_validate import (
    map_bus_segments_to_road_edges,
    snap_stops_to_nodes,
    validate_and_extract_gtfs,
)
from anvexa.ingest.organizer_import import import_organizer_file


def _write_synthetic_gtfs_no_shapes(zip_path: Path) -> None:
    stops = (
        "stop_id,stop_name,stop_lat,stop_lon\n"
        "S1,Stop One,18.5100,73.8400\n"
        "S2,Stop Two,18.5150,73.8450\n"
        "S3,Stop Three,18.5200,73.8500\n"
    )
    routes = "route_id,route_short_name,route_type\nR1,101,3\n"
    trips = "route_id,service_id,trip_id\nR1,WK,T1\nR1,WK,T2\n"
    stop_times = (
        "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
        "T1,08:00:00,08:00:00,S1,1\n"
        "T1,08:05:00,08:05:00,S2,2\n"
        "T1,08:10:00,08:10:00,S3,3\n"
        "T2,09:00:00,09:00:00,S1,1\n"
        "T2,09:06:00,09:06:00,S2,2\n"
        "T2,09:12:00,09:12:00,S3,3\n"
    )
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("stops.txt", stops)
        zf.writestr("routes.txt", routes)
        zf.writestr("trips.txt", trips)
        zf.writestr("stop_times.txt", stop_times)


def _write_synthetic_raster(path: Path, data: np.ndarray, lon0: float = 73.80, lat_top: float = 18.56, px: float = 0.01) -> None:
    transform = from_origin(lon0, lat_top, px, px)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs="OGC:CRS84",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(data, 1)


def test_t08_classify_bridges_flyovers_underpasses_and_negatives() -> None:
    waterways = gpd.GeoDataFrame(
        [
            # Major river
            {"waterway": "river", "name": "Alpha River", "geometry": LineString([(73.840, 18.510), (73.860, 18.510)])},
            # Unnamed nallah / drain (should NOT make a river_bridge)
            {"waterway": "drain", "name": "Small Nallah", "geometry": LineString([(73.840, 18.530), (73.860, 18.530)])},
        ],
        geometry="geometry",
        crs="OGC:CRS84",
    )
    ways = gpd.GeoDataFrame(
        [
            # 0: river_bridge crossing Alpha River
            {"highway": "primary", "bridge": "yes", "tunnel": "", "layer": "1", "railway": "", "geometry": LineString([(73.850, 18.509), (73.850, 18.511)])},
            # 1: dry_flyover far from any river
            {"highway": "trunk", "bridge": "yes", "tunnel": "", "layer": "1", "railway": "", "geometry": LineString([(73.850, 18.520), (73.850, 18.522)])},
            # 2: highway underpass (tunnel=yes)
            {"highway": "secondary", "bridge": "", "tunnel": "yes", "layer": "-1", "railway": "", "geometry": LineString([(73.845, 18.515), (73.846, 18.515)])},
            # 3: highway underpass via layer < 0 only
            {"highway": "tertiary", "bridge": "", "tunnel": "", "layer": "-1", "railway": "", "geometry": LineString([(73.847, 18.515), (73.848, 18.515)])},
            # 4: NEGATIVE railway tunnel (no highway tag)
            {"highway": "", "bridge": "", "tunnel": "yes", "layer": "-1", "railway": "rail", "geometry": LineString([(73.852, 18.515), (73.854, 18.515)])},
            # 5: NEGATIVE bridge over unnamed nallah/drain (must be dry_flyover, NOT river_bridge)
            {"highway": "residential", "bridge": "yes", "tunnel": "", "layer": "1", "railway": "", "geometry": LineString([(73.850, 18.529), (73.850, 18.531)])},
        ],
        geometry="geometry",
        crs="OGC:CRS84",
    )

    out = classify_bridges_and_underpasses(ways, waterways, named_rivers=["Alpha River"], river_buffer_m=40.0)
    assert out["structure_kind"].tolist() == [
        "river_bridge",
        "dry_flyover",
        "underpass",
        "underpass",
        "road",
        "dry_flyover",
    ]
    assert bool(out.loc[0, "is_river_bridge"]) is True
    assert bool(out.loc[1, "is_dry_flyover"]) is True
    assert bool(out.loc[2, "is_underpass"]) is True
    assert bool(out.loc[3, "is_underpass"]) is True
    assert bool(out.loc[4, "is_underpass"]) is False
    assert bool(out.loc[5, "is_river_bridge"]) is False
    assert bool(out.loc[5, "is_dry_flyover"]) is True


def test_t09_t09b_synthetic_gtfs_without_shapes(tmp_path: Path) -> None:
    zpath = tmp_path / "synthetic_bus.zip"
    _write_synthetic_gtfs_no_shapes(zpath)

    res = validate_and_extract_gtfs(zpath, peak_window_s=(7 * 3600.0, 10 * 3600.0))
    assert res["valid"] is True
    assert res["has_shapes"] is False
    assert len(res["stops"]) == 3
    assert len(res["patterns"]) == 1
    assert res["patterns"][0]["headway_s"] == pytest.approx(5400.0)  # 3h / 2 trips
    assert len(res["segments"]) == 2
    assert res["segments"]["ride_s"].iloc[0] == pytest.approx(330.0)  # median(300, 360)

    # Stop snap
    metric_crs = res["stops"].estimate_utm_crs()
    stops_m = res["stops"].to_crs(metric_crs)
    nodes_xy = np.column_stack([stops_m.geometry.x.to_numpy(), stops_m.geometry.y.to_numpy()])
    snapped = snap_stops_to_nodes(res["stops"], nodes_xy, metric_crs, max_snap_m=10.0)
    assert snapped["within_limit"].all()
    assert snapped["snap_dist_m"].max() == pytest.approx(0.0, abs=1e-6)

    # T09B bus_segment_edges CSR mapping
    roads = gpd.GeoDataFrame(
        [
            {"edge_id": 10, "geometry": LineString([(73.8400, 18.5100), (73.8450, 18.5150)])},
            {"edge_id": 20, "geometry": LineString([(73.8450, 18.5150), (73.8500, 18.5200)])},
            {"edge_id": 30, "geometry": LineString([(73.9000, 18.6000), (73.9050, 18.6050)])},
        ],
        geometry="geometry",
        crs="OGC:CRS84",
    )
    seg_indptr, seg_road_edge_ids = map_bus_segments_to_road_edges(res["segments"], roads, buffer_m=50.0)
    assert len(seg_indptr) == len(res["segments"]) + 1
    assert 10 in seg_road_edge_ids[seg_indptr[0] : seg_indptr[1]]
    assert 20 in seg_road_edge_ids[seg_indptr[1] : seg_indptr[2]]
    assert 30 not in seg_road_edge_ids


def test_t09_existing_metro_gtfs_if_present() -> None:
    metro_zip = Path(__file__).resolve().parents[2] / "data" / "raw" / "pune_metro.zip"
    if not metro_zip.exists():
        pytest.skip("Optional raw metro GTFS not present")
    res = validate_and_extract_gtfs(metro_zip)
    assert res["valid"] is True
    assert len(res["stops"]) >= 10
    assert len(res["patterns"]) >= 1


def test_t10_worldpop_h3_aggregation(tmp_path: Path) -> None:
    tif = tmp_path / "pop.tif"
    arr = np.full((6, 6), 100.0, dtype=np.float32)
    _write_synthetic_raster(tif, arr, lon0=73.80, lat_top=18.56, px=0.01)
    wards = gpd.GeoDataFrame(
        [{"ward_id": "W1", "geometry": Polygon([(73.79, 18.49), (73.87, 18.49), (73.87, 18.57), (73.79, 18.57)])}],
        geometry="geometry",
        crs="OGC:CRS84",
    )
    hexes = aggregate_worldpop_to_h3(tif, bbox=(73.80, 18.50, 73.86, 18.56), resolution=8, wards_gdf=wards)
    assert len(hexes) > 0
    assert float(hexes["population"].sum()) == pytest.approx(3600.0)
    assert (hexes["ward_id"] == "W1").all()


def test_t06b_organizer_import_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "closures.csv"
    csv_path.write_text("name,lon,lat\nCrossing A,73.85,18.52\n", encoding="utf-8")
    res = import_organizer_file(csv_path, source_label="agency_csv", required_columns=("name",))
    assert res["rows"] == 1
    assert res["source"] == "agency_csv"
    assert res["data"]["source"].iloc[0] == "agency_csv"
    with pytest.raises(ValueError):
        import_organizer_file(csv_path, required_columns=("missing_col",))


def test_t13_hand_channel_zero_and_bridge_approach_min(tmp_path: Path) -> None:
    # Channel points queried against themselves MUST have HAND == 0.0
    channel_xy = np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]], dtype=np.float64)
    channel_el = np.array([500.0, 499.0, 498.0], dtype=np.float32)
    channel_hand = compute_hand_euclidean(channel_xy, channel_el, channel_xy, channel_el)
    assert np.allclose(channel_hand, 0.0)

    # Bank point 2 m above nearest channel point
    q_xy = np.array([[100.0, 10.0], [100.0, 50.0]], dtype=np.float64)
    q_el = np.array([501.0, 509.0], dtype=np.float32)
    q_hand = compute_hand_euclidean(q_xy, q_el, channel_xy, channel_el)
    assert np.allclose(q_hand, [2.0, 10.0])

    # Trap T-6: bridge deck elevation is ignored; edge hand_m = min(approach_u, approach_v)
    node_hand = np.array([1.2, 4.5, np.nan], dtype=np.float32)
    edge_hand = assign_bridge_approach_hand(
        edge_u=np.array([0, 1], dtype=np.int32),
        edge_v=np.array([1, 2], dtype=np.int32),
        node_hand_m=node_hand,
        is_bridge=np.array([True, False], dtype=bool),
    )
    assert float(edge_hand[0]) == pytest.approx(1.2)
    assert float(edge_hand[1]) == pytest.approx(4.5)

    # Windowed DEM sampling
    dem_tif = tmp_path / "dem.tif"
    _write_synthetic_raster(dem_tif, np.full((5, 5), 512.5, dtype=np.float32), lon0=73.80, lat_top=18.55, px=0.01)
    sampled = sample_dem_points(dem_tif, np.array([73.825]), np.array([18.525]))
    assert float(sampled[0]) == pytest.approx(512.5)


@settings(max_examples=80, deadline=None)
@given(
    q1=st.floats(min_value=0.0, max_value=100_000.0, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=0.0, max_value=100_000.0, allow_nan=False, allow_infinity=False),
    raw_stages=st.lists(st.floats(min_value=0.0, max_value=12.0, allow_nan=False, allow_infinity=False), min_size=3, max_size=8),
    hand_vals=st.lists(st.floats(min_value=0.0, max_value=12.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=30),
)
def test_t14_hypothesis_monotone_in_discharge(
    q1: float,
    delta: float,
    raw_stages: list[float],
    hand_vals: list[float],
) -> None:
    q2 = q1 + delta
    discharges = np.linspace(0.0, 100_000.0, len(raw_stages))
    cd, cs = fit_monotone_calibration_curve(discharges, raw_stages)

    # Curve itself must be non-decreasing
    assert np.all(np.diff(cs) >= 0.0)
    s1 = discharge_to_stage_m(q1, cd, cs)
    s2 = discharge_to_stage_m(q2, cd, cs)
    assert s2 >= s1

    edge_hand = np.asarray(hand_vals, dtype=np.float32)
    is_up = np.zeros(len(edge_hand), dtype=bool)
    is_up[0] = True
    manual = [0] if len(edge_hand) > 0 else []

    _, m1 = discharge_scenario_mask(q1, edge_hand, cd, cs, manual_closed_edges=manual, is_underpass=is_up)
    _, m2 = discharge_scenario_mask(q2, edge_hand, cd, cs, manual_closed_edges=manual, is_underpass=is_up)

    # Monotonicity: every edge closed at q1 remains closed at q2 >= q1
    assert np.all(m2[m1])
    # Manual closures are always enforced
    assert bool(m1[0]) is True


def test_t14_manual_closure_at_zero_stage() -> None:
    mask = build_flood_closure_mask(n_edges=5, stage_m=0.0, manual_closed_edges=[2, 4])
    assert mask.tolist() == [False, False, True, False, True]


def test_no_hardcoded_city_or_epsg_in_owned_src() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "anvexa"
    owned = [
        *sorted((root / "ingest").glob("*.py")),
        *sorted((root / "flood").glob("*.py")),
        root / "ingest_snapshot.py",
    ]
    forbidden = re.compile(r"\b(Pune|Bhide|Swargate)\b|EPSG:\d+", re.IGNORECASE)
    hits = []
    for f in owned:
        text = f.read_text(encoding="utf-8")
        for m in forbidden.finditer(text):
            hits.append((f.name, m.group(0)))
    assert hits == [], f"Forbidden city/EPSG literals found: {hits}"
