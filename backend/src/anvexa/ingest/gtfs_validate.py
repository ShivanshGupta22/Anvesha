"""T09 + T09B: GTFS validator, route patterns, headways, stop snapping, and bus_segment_edges."""

from __future__ import annotations

import csv
import io
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point


def _parse_hhmmss(raw: str) -> float | None:
    if not raw:
        return None
    parts = raw.strip().split(":")
    if len(parts) != 3:
        return None
    try:
        h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None
    return float(h * 3600 + m * 60 + s)


def _empty_gdf(cols: list[str]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(columns=cols, geometry="geometry", crs="OGC:CRS84")


def _read_zip_csv(zf: zipfile.ZipFile, name: str) -> list[dict[str, str]]:
    if name not in zf.namelist():
        return []
    with zf.open(name) as fh:
        text = io.TextIOWrapper(fh, encoding="utf-8-sig", newline="")
        return list(csv.DictReader(text))


def validate_and_extract_gtfs(
    zip_path: Path,
    peak_window_s: tuple[float, float] = (7 * 3600.0, 10 * 3600.0),
    default_headway_s: float = 900.0,
) -> dict[str, Any]:
    """Validate a GTFS zip and extract stops, route patterns, and peak headways.

    Handles feeds missing ``shapes.txt`` cleanly (synthesizes stop-to-stop straight segments).
    """
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        required = {"stops.txt", "routes.txt", "trips.txt", "stop_times.txt"}
        missing_required = sorted(required - names)
        has_shapes = "shapes.txt" in names

        stops_rows = _read_zip_csv(zf, "stops.txt")
        routes_rows = _read_zip_csv(zf, "routes.txt")
        trips_rows = _read_zip_csv(zf, "trips.txt")
        st_rows = _read_zip_csv(zf, "stop_times.txt")

    route_meta = {r.get("route_id", ""): r for r in routes_rows if r.get("route_id")}
    trip_to_route = {t.get("trip_id", ""): t.get("route_id", "") for t in trips_rows if t.get("trip_id")}

    # Stops GeoDataFrame
    stop_records = []
    stop_xy: dict[str, tuple[float, float]] = {}
    for s in stops_rows:
        sid = s.get("stop_id", "").strip()
        if not sid:
            continue
        try:
            lat = float(s["stop_lat"])
            lon = float(s["stop_lon"])
        except (KeyError, TypeError, ValueError):
            continue
        stop_xy[sid] = (lon, lat)
        stop_records.append(
            {
                "stop_id": sid,
                "stop_name": s.get("stop_name", "").strip(),
                "lon": lon,
                "lat": lat,
                "geometry": Point(lon, lat),
            }
        )
    stops_gdf = (
        gpd.GeoDataFrame(stop_records, geometry="geometry", crs="OGC:CRS84")
        if stop_records
        else _empty_gdf(["stop_id", "stop_name", "lon", "lat", "geometry"])
    )

    # Group stop_times by trip_id
    trip_stops: dict[str, list[tuple[int, str, float | None, float | None]]] = defaultdict(list)
    for row in st_rows:
        tid = row.get("trip_id", "").strip()
        sid = row.get("stop_id", "").strip()
        if not tid or sid not in stop_xy:
            continue
        try:
            seq = int(row.get("stop_sequence", 0))
        except ValueError:
            seq = 0
        arr = _parse_hhmmss(row.get("arrival_time", ""))
        dep = _parse_hhmmss(row.get("departure_time", ""))
        trip_stops[tid].append((seq, sid, arr, dep))

    # Build route patterns: (route_id, tuple(stop_ids))
    pattern_trips: dict[tuple[str, tuple[str, ...]], list[list[tuple[int, str, float | None, float | None]]]] = (
        defaultdict(list)
    )
    for tid, seq_list in trip_stops.items():
        seq_list.sort(key=lambda x: x[0])
        if len(seq_list) < 2:
            continue
        rid = trip_to_route.get(tid, "")
        stop_sig = tuple(x[1] for x in seq_list)
        pattern_trips[(rid, stop_sig)].append(seq_list)

    win_lo, win_hi = peak_window_s
    win_span = max(win_hi - win_lo, 60.0)
    patterns: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []

    for pat_id, ((rid, stop_sig), trips) in enumerate(sorted(pattern_trips.items())):
        # Peak headway: count trips whose first departure falls in peak window.
        first_deps = []
        for tr in trips:
            t0 = tr[0][3] if tr[0][3] is not None else tr[0][2]
            if t0 is not None and win_lo <= t0 <= win_hi:
                first_deps.append(t0)
        headway_s = win_span / len(first_deps) if first_deps else float(default_headway_s)
        headway_s = max(60.0, headway_s)

        rmeta = route_meta.get(rid, {})
        route_type = rmeta.get("route_type", "3")
        patterns.append(
            {
                "route_pattern_id": int(pat_id),
                "route_id": rid,
                "route_short_name": rmeta.get("route_short_name", ""),
                "route_type": str(route_type),
                "stop_ids": list(stop_sig),
                "n_trips": len(trips),
                "headway_s": round(headway_s, 2),
                "has_shapes": has_shapes,
            }
        )

        # Median segment runtime in seconds between consecutive stops.
        for idx in range(len(stop_sig) - 1):
            a_id, b_id = stop_sig[idx], stop_sig[idx + 1]
            dts = []
            for tr in trips:
                t_a = tr[idx][3] if tr[idx][3] is not None else tr[idx][2]
                t_b = tr[idx + 1][2] if tr[idx + 1][2] is not None else tr[idx + 1][3]
                if t_a is not None and t_b is not None and t_b > t_a:
                    dts.append(t_b - t_a)
            ride_s = float(np.median(dts)) if dts else 120.0
            # ponytail: when shapes.txt is absent, use straight stop-to-stop LineString.
            seg_geom = LineString([stop_xy[a_id], stop_xy[b_id]])
            segments.append(
                {
                    "seg_idx": len(segments),
                    "route_pattern_id": int(pat_id),
                    "route_id": rid,
                    "from_stop_id": a_id,
                    "to_stop_id": b_id,
                    "ride_s": max(ride_s, 1.0),
                    "geometry": seg_geom,
                }
            )

    segments_gdf = (
        gpd.GeoDataFrame(segments, geometry="geometry", crs="OGC:CRS84")
        if segments
        else _empty_gdf(["seg_idx", "route_pattern_id", "route_id", "from_stop_id", "to_stop_id", "ride_s", "geometry"])
    )

    return {
        "valid": len(missing_required) == 0 and len(stops_gdf) > 0,
        "missing_files": missing_required,
        "has_shapes": has_shapes,
        "stops": stops_gdf,
        "patterns": patterns,
        "segments": segments_gdf,
    }


def snap_stops_to_nodes(
    stops_gdf: gpd.GeoDataFrame,
    nodes_xy: np.ndarray,
    nodes_crs: Any,
    max_snap_m: float = 400.0,
) -> pd.DataFrame:
    """Snap GTFS stops to nearest street node in metric CRS via cKDTree."""
    if len(stops_gdf) == 0 or len(nodes_xy) == 0:
        return pd.DataFrame(columns=["stop_id", "nearest_node_id", "snap_dist_m", "within_limit"])

    stops_m = stops_gdf.to_crs(nodes_crs) if stops_gdf.crs is not None else stops_gdf
    pts = np.column_stack([stops_m.geometry.x.to_numpy(), stops_m.geometry.y.to_numpy()])
    dists, idxs = cKDTree(np.asarray(nodes_xy, dtype=np.float64)).query(pts, k=1)
    return pd.DataFrame(
        {
            "stop_id": stops_gdf["stop_id"].to_numpy(),
            "nearest_node_id": idxs.astype(np.int32),
            "snap_dist_m": dists.astype(np.float64),
            "within_limit": dists <= float(max_snap_m),
        }
    )


def map_bus_segments_to_road_edges(
    segments_gdf: gpd.GeoDataFrame,
    roads_gdf: gpd.GeoDataFrame,
    buffer_m: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    """T09B: Map each transit segment to candidate road edge indices (CSR indptr/data).

    Returns ``(seg_indptr, seg_road_edge_ids)`` matching canonical GraphBundle contract.
    """
    n_seg = len(segments_gdf)
    if n_seg == 0 or len(roads_gdf) == 0:
        return np.zeros(n_seg + 1, dtype=np.int32), np.zeros(0, dtype=np.int32)

    metric_crs = roads_gdf.crs if (roads_gdf.crs is not None and roads_gdf.crs.is_projected) else roads_gdf.estimate_utm_crs()
    roads_m = roads_gdf.to_crs(metric_crs) if roads_gdf.crs is not None else roads_gdf
    segs_m = segments_gdf.to_crs(metric_crs) if segments_gdf.crs is not None else segments_gdf

    if "edge_id" in roads_m.columns:
        edge_ids = roads_m["edge_id"].to_numpy(dtype=np.int32)
    else:
        edge_ids = np.arange(len(roads_m), dtype=np.int32)

    sindex = roads_m.sindex
    indptr = [0]
    flat_edges: list[int] = []
    buf_val = float(buffer_m)
    for geom in segs_m.geometry:
        # ponytail: spatial buffer intersection is fast and works without shapes.txt;
        # full shortest-path map-matching is only needed when accurate geometry exists.
        buf = geom.buffer(buf_val)
        cand = list(sindex.intersection(buf.bounds))
        hits = [int(edge_ids[i]) for i in cand if roads_m.geometry.iloc[i].intersects(buf)]
        hits.sort()
        flat_edges.extend(hits)
        indptr.append(len(flat_edges))

    return np.asarray(indptr, dtype=np.int32), np.asarray(flat_edges, dtype=np.int32)
