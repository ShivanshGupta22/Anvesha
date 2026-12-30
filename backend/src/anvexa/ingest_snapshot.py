"""T11: Snapshot ingest CLI (`python -m anvexa.ingest_snapshot`) writing A3 graph.npz, GeoParquet, GeoJSON & DuckDB."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import duckdb
import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, box

from anvexa import MIN_W
from anvexa.config import AssumptionsConfig, load_assumptions, load_city_profile
from anvexa.flood.hand_model import (
    assign_bridge_approach_hand,
    compute_hand_euclidean,
    sample_channel_points_from_waterways,
    sample_dem_points,
)
from anvexa.graph.csr_engine import GraphBundle, compile_csr_bundle
from anvexa.graph.multimodal import EdgeFlag, TransitPattern, build_multimodal_graph
from anvexa.ingest.bridges import classify_bridges_and_underpasses
from anvexa.ingest.demand_h3 import aggregate_worldpop_to_h3
from anvexa.ingest.gtfs_validate import map_bus_segments_to_road_edges, snap_stops_to_nodes, validate_and_extract_gtfs
from anvexa.ingest.osm_extract import HIGHWAY_DRIVABLE, extract_osm_pbf, rss_mb

_UNPAVED_SURFACES = {"unpaved", "gravel", "dirt", "sand", "ground", "grass", "mud", "cobblestone", "earth"}
_LIT_TRUE = {"yes", "24/7", "automatic"}
_ONEWAY_TRUE = {"yes", "1", "true", "-1"}
_RIVER_WATERWAYS = {"river"}


def _resolve_raw_path(raw_val: str | Path | None, raw_root: Path | None) -> Path | None:
    if not raw_val:
        return None
    p = Path(raw_val)
    if p.is_absolute() or p.exists():
        return p
    if raw_root is not None:
        cand = raw_root / p
        if cand.exists():
            return cand
        cand2 = raw_root / p.name
        if cand2.exists():
            return cand2
    return p


def _split_roads_at_shared_vertices(roads_m: gpd.GeoDataFrame) -> tuple[np.ndarray, gpd.GeoDataFrame, list[int]]:
    """Split road LineStrings at shared metric vertices so T-junctions become real graph nodes.

    Returns ``(node_xy, split_roads_gdf, way_row_of_seg)``.
    """
    # Use rounded metric coordinates (0.1 m grid) to detect shared OSM nodes cleanly.
    v_counts: Counter[tuple[int, int]] = Counter()
    coords_per_way: list[list[tuple[float, float]]] = []
    keys_per_way: list[list[tuple[int, int]]] = []
    for geom in roads_m.geometry:
        pts = list(geom.coords) if isinstance(geom, LineString) else []
        keys = [(int(round(x * 10.0)), int(round(y * 10.0))) for x, y in pts]
        coords_per_way.append([(float(x), float(y)) for x, y in pts])
        keys_per_way.append(keys)
        for k in set(keys):
            v_counts[k] += 1

    node_id_of_key: dict[tuple[int, int], int] = {}
    node_xy_list: list[tuple[float, float]] = []

    def get_node(k: tuple[int, int], xy: tuple[float, float]) -> int:
        nid = node_id_of_key.get(k)
        if nid is None:
            nid = len(node_xy_list)
            node_id_of_key[k] = nid
            node_xy_list.append(xy)
        return nid

    seg_records: list[dict[str, Any]] = []
    way_row_of_seg: list[int] = []
    for row_idx, (_, row) in enumerate(roads_m.iterrows()):
        pts = coords_per_way[row_idx]
        keys = keys_per_way[row_idx]
        if len(pts) < 2:
            continue
        start = 0
        for i in range(1, len(pts)):
            is_end = i == len(pts) - 1
            if is_end or v_counts[keys[i]] >= 2:
                sub_pts = pts[start : i + 1]
                sub_keys = keys[start : i + 1]
                start = i
                if len(sub_pts) < 2 or sub_keys[0] == sub_keys[-1]:
                    continue
                u = get_node(sub_keys[0], sub_pts[0])
                v = get_node(sub_keys[-1], sub_pts[-1])
                line = LineString(sub_pts)
                seg_records.append(
                    {
                        "edge_id": len(seg_records),
                        "orig_row": row_idx,
                        "u": u,
                        "v": v,
                        "len_m": float(max(line.length, 0.1)),
                        "osm_way_id": int(row["osm_way_id"]),
                        "highway": str(row.get("highway", "")),
                        "name": str(row.get("name", "")),
                        "oneway": str(row.get("oneway", "")).strip().lower(),
                        "lit": str(row.get("lit", "")).strip().lower(),
                        "surface": str(row.get("surface", "")).strip().lower(),
                        "is_bridge": bool(row.get("is_bridge", False)),
                        "is_river_bridge": bool(row.get("is_river_bridge", False)),
                        "is_dry_flyover": bool(row.get("is_dry_flyover", False)),
                        "is_underpass": bool(row.get("is_underpass", False)),
                        "structure_kind": str(row.get("structure_kind", "road")),
                        "geometry": line,
                    }
                )
                way_row_of_seg.append(row_idx)

    node_xy = np.asarray(node_xy_list, dtype=np.float64) if node_xy_list else np.zeros((0, 2), dtype=np.float64)
    split_gdf = (
        gpd.GeoDataFrame(seg_records, geometry="geometry", crs=roads_m.crs)
        if seg_records
        else gpd.GeoDataFrame(columns=["edge_id", "orig_row", "u", "v", "len_m", "geometry"], crs=roads_m.crs)
    )
    return node_xy, split_gdf, way_row_of_seg


def _largest_component_nodes(n_nodes: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    if n_nodes == 0 or len(u) == 0:
        return np.arange(n_nodes, dtype=np.int32)
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    adj = sp.coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    _n_comp, labels = connected_components(adj, directed=False)
    largest = int(np.argmax(np.bincount(labels)))
    return np.flatnonzero(labels == largest).astype(np.int32)


def _edge_flags(row: pd.Series) -> tuple[int, bool, bool]:
    fl = 0
    if bool(row["is_bridge"]):
        fl |= int(EdgeFlag.BRIDGE)
    if bool(row["is_river_bridge"]):
        fl |= int(EdgeFlag.RIVER_BRIDGE)
    if bool(row["is_dry_flyover"]):
        fl |= int(EdgeFlag.DRY_FLYOVER)
    if bool(row["is_underpass"]):
        fl |= int(EdgeFlag.UNDERPASS)
    if str(row["highway"]) == "steps":
        fl |= int(EdgeFlag.STEPS)
    lit = str(row["lit"])
    if lit in _LIT_TRUE:
        fl |= int(EdgeFlag.LIT)
    elif lit == "no":
        fl |= int(EdgeFlag.UNLIT)
    if str(row["surface"]) in _UNPAVED_SURFACES:
        fl |= int(EdgeFlag.UNPAVED)
    ow = str(row["oneway"])
    is_oneway = ow in _ONEWAY_TRUE
    if is_oneway:
        fl |= int(EdgeFlag.ONEWAY)
    return fl, is_oneway, ow == "-1"


def _fmt_ward_id(val: Any) -> str:
    if pd.isna(val):
        return ""
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return str(int(val)) if float(val).is_integer() else str(val).strip()
    s = str(val).strip()
    return s[:-2] if s.endswith(".0") and s[:-2].lstrip("-").isdigit() else s


def _join_wards(hexes_gdf: gpd.GeoDataFrame, wards_gdf: gpd.GeoDataFrame | None) -> gpd.GeoDataFrame:
    out = hexes_gdf.copy()
    if len(out) == 0 or wards_gdf is None or len(wards_gdf) == 0:
        out["ward_id"] = ""
        out["ward_name"] = ""
        return out
    w = wards_gdf.to_crs("OGC:CRS84") if wards_gdf.crs is not None else wards_gdf
    id_col = next((c for c in ("ward_id", "wardnum", "wardcode", "ward", "id") if c in w.columns), None)
    name_col = next((c for c in ("ward_name", "wardname", "Name2", "Name1", "NAME", "name", "prabhag") if c in w.columns), None)
    keep_cols = ["geometry"] + [c for c in (id_col, name_col) if c is not None]
    keep_cols = list(dict.fromkeys(keep_cols))
    pts = [Point(lon, lat) for lat, lon in (h3.cell_to_latlng(hx) for hx in out["hex_id"])]
    centroids = gpd.GeoDataFrame({"hex_id": out["hex_id"].to_numpy()}, geometry=pts, crs="OGC:CRS84")
    joined = gpd.sjoin(centroids, w[keep_cols], how="left", predicate="within")
    joined = joined.drop_duplicates(subset=["hex_id"]).set_index("hex_id")
    if id_col:
        out["ward_id"] = out["hex_id"].map(joined[id_col]).map(_fmt_ward_id)
    else:
        out["ward_id"] = out["hex_id"].map(joined["index_right"]).fillna(-1).astype(int).astype(str)
    if name_col:
        out["ward_name"] = out["hex_id"].map(joined[name_col]).fillna("").astype(str)
    else:
        out["ward_name"] = out["ward_id"]
    return out


def _save_graph_npz(bundle: GraphBundle, path: Path) -> None:
    np.savez_compressed(
        path,
        indptr=bundle.indptr,
        indices=bundle.indices,
        edge_id_of_csr_pos=bundle.edge_id_of_csr_pos,
        rev_indptr=bundle.rev_indptr,
        rev_indices=bundle.rev_indices,
        rev_pos_to_edge_id=bundle.rev_pos_to_edge_id,
        w_walk=bundle.w_walk,
        w_vehicle=bundle.w_vehicle,
        w_transit=bundle.w_transit,
        layer=bundle.layer,
        flags=bundle.flags,
        len_m=bundle.len_m,
        hand_m=bundle.hand_m,
        slope_pct=bundle.slope_pct,
        osm_way_id=bundle.osm_way_id,
        route_pattern_id=bundle.route_pattern_id,
        seg_indptr=bundle.seg_indptr,
        seg_road_edge_ids=bundle.seg_road_edge_ids,
        node_xy=bundle.node_xy,
        node_kind=bundle.node_kind,
    )


def _extract_corridor_patterns(
    res: dict[str, Any],
    bbox: tuple[float, float, float, float],
    node_xy: np.ndarray,
    metric_crs: Any,
    max_snap_m: float,
    pat_offset: int,
    *,
    is_metro: bool,
    split_roads_m: gpd.GeoDataFrame | None = None,
    seg_to_graph_eids: list[list[int]] | None = None,
) -> tuple[list[TransitPattern], dict[str, Any]]:
    min_lon, min_lat, max_lon, max_lat = bbox
    stops = res["stops"]
    in_stops = stops[
        (stops["lon"] >= min_lon)
        & (stops["lon"] <= max_lon)
        & (stops["lat"] >= min_lat)
        & (stops["lat"] <= max_lat)
    ].reset_index(drop=True)
    snapped = snap_stops_to_nodes(in_stops, node_xy, metric_crs, max_snap_m=max_snap_m)
    ok = snapped[snapped["within_limit"]]
    stop_to_node = dict(zip(ok["stop_id"].tolist(), ok["nearest_node_id"].astype(int).tolist()))
    snap_rate = float(len(ok) / len(in_stops)) if len(in_stops) > 0 else 0.0

    segs_df = res["segments"]
    # Median ride time per directed stop pair for fast lookup on sub-runs.
    pair_ride: dict[tuple[str, str], float] = {}
    pair_geom: dict[tuple[str, str], Any] = {}
    if len(segs_df) > 0:
        in_segs = segs_df[segs_df["from_stop_id"].isin(stop_to_node) & segs_df["to_stop_id"].isin(stop_to_node)]
        for row in in_segs.itertuples(index=False):
            key = (str(row.from_stop_id), str(row.to_stop_id))
            if key not in pair_ride:
                pair_ride[key] = max(float(row.ride_s), MIN_W)
                pair_geom[key] = row.geometry

    # Map unique bus stop-pair segments once onto split road GraphBundle edge_ids.
    pair_graph_eids: dict[tuple[str, str], list[int]] = {}
    total_links = 0
    if not is_metro and split_roads_m is not None and seg_to_graph_eids is not None and pair_geom:
        keys = sorted(pair_geom.keys())
        uniq_segs = gpd.GeoDataFrame(
            [{"pair_idx": i, "geometry": pair_geom[k]} for i, k in enumerate(keys)],
            geometry="geometry",
            crs="OGC:CRS84",
        )
        s_indptr, s_road_idx = map_bus_segments_to_road_edges(uniq_segs, split_roads_m, buffer_m=60.0)
        for i, k in enumerate(keys):
            s0, s1 = int(s_indptr[i]), int(s_indptr[i + 1])
            g_eids: list[int] = []
            for r_idx in s_road_idx[s0:s1]:
                g_eids.extend(seg_to_graph_eids[int(r_idx)])
            if g_eids:
                uniq_g = sorted(set(g_eids))
                pair_graph_eids[k] = uniq_g
                total_links += len(uniq_g)

    patterns: list[TransitPattern] = []
    next_pid = pat_offset
    for pat in res["patterns"]:
        sids = pat["stop_ids"]
        run_stops: list[str] = []
        runs: list[list[str]] = []
        for sid in sids:
            if sid in stop_to_node:
                run_stops.append(sid)
            else:
                if len(run_stops) >= 2:
                    runs.append(run_stops)
                run_stops = []
        if len(run_stops) >= 2:
            runs.append(run_stops)

        for run in runs:
            nodes = [stop_to_node[sid] for sid in run]
            rides = [pair_ride.get((run[i], run[i + 1]), 120.0) for i in range(len(run) - 1)]
            seg_edges = [pair_graph_eids.get((run[i], run[i + 1]), []) for i in range(len(run) - 1)] if not is_metro else []
            patterns.append(
                TransitPattern(
                    route_pattern_id=next_pid,
                    stop_nodes=nodes,
                    ride_times_s=rides,
                    headway_s=float(pat["headway_s"]),
                    is_metro=is_metro,
                    seg_road_edges=seg_edges,
                )
            )
            next_pid += 1

    stats = {
        "valid": bool(res["valid"]),
        "has_shapes": bool(res["has_shapes"]),
        "stops_total": int(len(stops)),
        "stops_corridor": int(len(in_stops)),
        "stops_snapped": int(len(ok)),
        "snap_rate": round(snap_rate, 4),
        "patterns_corridor": int(len(patterns)),
        "unique_pairs_mapped": int(len(pair_graph_eids)),
        "seg_road_links": int(total_links),
    }
    return patterns, stats


def run_snapshot(
    city_yaml: Path,
    out_dir: Path,
    assumptions_path: Path | None = None,
    use_corridor: bool = True,
    *,
    bus_gtfs_override: Path | None = None,
    metro_gtfs_override: Path | None = None,
    raw_root: Path | None = None,
    resolution: int = 8,
) -> dict[str, Any]:
    """Compile a city corridor (or full) snapshot into A3 graph.npz, GeoParquet, GeoJSON & manifest.json."""
    t_start = time.perf_counter()
    profile = load_city_profile(city_yaml)
    bbox = profile.bbox_corridor if use_corridor else profile.bbox_full
    mode = "corridor" if use_corridor else "full"

    if assumptions_path is not None and assumptions_path.exists():
        cfg: AssumptionsConfig = load_assumptions(assumptions_path)
    else:
        raise FileNotFoundError(f"Assumptions file not found: {assumptions_path}")

    min_w = float(cfg.min_w_s.value)
    walk_speed = float(cfg.walk_speed_mps.value)
    v_speeds = cfg.vehicle_speed_mps
    default_v_speed = float(v_speeds.get("default", 5.56))
    bridge_buf_m = float(cfg.bridge_river_buffer_m.value)
    transfer_max_m = float(cfg.transfer_max_m.value)
    assumptions_hash = cfg.config_hash()

    out_dir.mkdir(parents=True, exist_ok=True)
    rss_log: dict[str, float] = {"start_mb": round(rss_mb(), 2)}

    raw = profile.raw_files
    pbf = _resolve_raw_path(raw.get("osm_pbf"), raw_root)
    dem = _resolve_raw_path(raw.get("dem_tif"), raw_root)
    wpop = _resolve_raw_path(raw.get("worldpop_tif"), raw_root)
    wards_path = _resolve_raw_path(raw.get("wards_geojson"), raw_root)
    bus_gtfs = bus_gtfs_override if bus_gtfs_override is not None else _resolve_raw_path(raw.get("bus_gtfs"), raw_root)
    metro_gtfs = (
        metro_gtfs_override if metro_gtfs_override is not None else _resolve_raw_path(raw.get("metro_gtfs"), raw_root)
    )
    if pbf is None or not pbf.exists():
        raise FileNotFoundError(f"OSM PBF not found: {pbf}")

    osm = extract_osm_pbf(pbf, bbox, coverage_out=out_dir / "tag_coverage.json")
    roads_cls = classify_bridges_and_underpasses(
        osm["roads"],
        osm["waterways"],
        named_rivers=profile.named_rivers,
        river_buffer_m=bridge_buf_m,
    )
    waterways = osm["waterways"]
    facilities_raw = osm["facilities"]
    rss_log["after_osm_mb"] = round(rss_mb(), 2)

    metric_crs = roads_cls.estimate_utm_crs()
    crs_epsg = int(metric_crs.to_epsg()) if metric_crs.to_epsg() is not None else 0
    roads_m = roads_cls.to_crs(metric_crs)
    node_xy, split_roads_m, _way_row_of_seg = _split_roads_at_shared_vertices(roads_m)
    n_street_nodes = len(node_xy)
    rss_log["after_split_mb"] = round(rss_mb(), 2)

    # Node elevations & Euclidean-nearest-channel HAND (Trap T-6: edge HAND = min endpoint HAND)
    node_hand_m = np.full(n_street_nodes, np.nan, dtype=np.float32)
    node_elev_m = np.full(n_street_nodes, np.nan, dtype=np.float32)
    if dem is not None and dem.exists() and n_street_nodes > 0 and len(waterways) > 0:
        named_low = {r.strip().lower() for r in profile.named_rivers if r and r.strip()}
        ww_type = waterways["waterway"].fillna("").astype(str).str.lower()
        ww_name = waterways["name"].fillna("").astype(str).str.lower()
        river_mask = ww_type.isin(_RIVER_WATERWAYS) | (
            ~ww_type.isin({"canal", "drain", "ditch", "stream"}) & ww_name.map(lambda s: any(r in s for r in named_low))
        )
        river_ww = waterways.loc[river_mask] if river_mask.any() else waterways.iloc[0:0]
        c_xy, c_lon, c_lat = sample_channel_points_from_waterways(river_ww, spacing_m=50.0)
        c_el = sample_dem_points(dem, c_lon, c_lat)
        nodes_ll = gpd.GeoSeries.from_xy(node_xy[:, 0], node_xy[:, 1], crs=metric_crs).to_crs("OGC:CRS84")
        node_elev_m = sample_dem_points(dem, nodes_ll.x.to_numpy(), nodes_ll.y.to_numpy())
        node_hand_m = compute_hand_euclidean(node_xy, node_elev_m, c_xy, c_el)

    seg_u = split_roads_m["u"].to_numpy(dtype=np.int32) if len(split_roads_m) else np.zeros(0, dtype=np.int32)
    seg_v = split_roads_m["v"].to_numpy(dtype=np.int32) if len(split_roads_m) else np.zeros(0, dtype=np.int32)
    seg_is_bridge = split_roads_m["is_bridge"].to_numpy(dtype=bool) if len(split_roads_m) else np.zeros(0, dtype=bool)
    seg_hand_m = assign_bridge_approach_hand(seg_u, seg_v, node_hand_m, seg_is_bridge) if len(split_roads_m) else np.zeros(0, dtype=np.float32)
    rss_log["after_hand_mb"] = round(rss_mb(), 2)

    # Build street_edges dicts AND record exact GraphBundle edge_ids emitted per split segment.
    street_edges: list[dict[str, Any]] = []
    seg_to_graph_eids: list[list[int]] = []
    seg_rep_eid: list[int] = []
    cur_eid = 0
    for i, row in split_roads_m.iterrows():
        u_i, v_i = int(row["u"]), int(row["v"])
        fl, is_oneway, is_rev = _edge_flags(row)
        if is_rev:
            u_i, v_i = v_i, u_i
        lm = float(row["len_m"])
        hw = str(row["highway"])
        walk_s = max(lm / max(walk_speed, 0.1), min_w)
        veh_s = max(lm / max(float(v_speeds.get(hw, default_v_speed)), 0.1), min_w) if hw in HIGHWAY_DRIVABLE else np.inf
        eu, ev = node_elev_m[u_i], node_elev_m[v_i]
        # ponytail: 30 m DSM pixel baseline avoids extreme spurious grades on short split segments.
        slope_pct = (
            float(np.clip(((ev - eu) / max(lm, 30.0)) * 100.0, -35.0, 35.0))
            if (np.isfinite(eu) and np.isfinite(ev))
            else 0.0
        )
        street_edges.append(
            {
                "u": u_i,
                "v": v_i,
                "len_m": lm,
                "walk_s": walk_s,
                "vehicle_s": veh_s,
                "flags": fl,
                "hand_m": float(seg_hand_m[i]),
                "slope_pct": slope_pct,
                "osm_way_id": int(row["osm_way_id"]),
                "oneway": is_oneway,
            }
        )
        eids: list[int] = []
        # Matches build_multimodal_graph edge emission order: 2 walk edges, then 1 (oneway) or 2 vehicle edges.
        eids.extend((cur_eid, cur_eid + 1))
        cur_eid += 2
        rep_eid = eids[0]
        if np.isfinite(veh_s):
            rep_eid = cur_eid
            eids.append(cur_eid)
            cur_eid += 1
            if not is_oneway:
                eids.append(cur_eid)
                cur_eid += 1
        seg_to_graph_eids.append(eids)
        seg_rep_eid.append(rep_eid)

    # Largest connected street component for clean snapping of demand/facilities
    main_nodes = _largest_component_nodes(n_street_nodes, seg_u, seg_v)
    main_xy = node_xy[main_nodes] if len(main_nodes) else node_xy
    main_tree = cKDTree(main_xy) if len(main_xy) else None
    largest_frac = float(len(main_nodes) / n_street_nodes) if n_street_nodes > 0 else 0.0

    # Transit GTFS extraction & snapping (corridor-filtered)
    transit_patterns: list[TransitPattern] = []
    gtfs_stats: dict[str, Any] = {}
    pat_offset = 0
    for label, gpath, is_metro in (("bus", bus_gtfs, False), ("metro", metro_gtfs, True)):
        if gpath is not None and gpath.exists():
            gres = validate_and_extract_gtfs(gpath)
            pats, gstat = _extract_corridor_patterns(
                gres,
                bbox,
                main_xy,
                metric_crs,
                transfer_max_m,
                pat_offset,
                is_metro=is_metro,
                split_roads_m=None if is_metro else split_roads_m,
                seg_to_graph_eids=None if is_metro else seg_to_graph_eids,
            )
            # Remap nearest_node_id from main_nodes-relative index to global street node_id.
            for p in pats:
                p.stop_nodes = [int(main_nodes[idx]) for idx in p.stop_nodes]
            transit_patterns.extend(pats)
            pat_offset += len(pats)
            gtfs_stats[label] = gstat
        else:
            gtfs_stats[label] = {"valid": False, "missing_zip": True, "snap_rate": 0.0, "patterns_corridor": 0}
    rss_log["after_gtfs_mb"] = round(rss_mb(), 2)

    edge_list = build_multimodal_graph(
        n_street_nodes,
        street_edges,
        transit_patterns=transit_patterns,
        node_xy=node_xy,
        alight_cost_s=min_w,
    )
    bundle = compile_csr_bundle(edge_list)
    _save_graph_npz(bundle, out_dir / "graph.npz")
    rss_log["after_graph_mb"] = round(rss_mb(), 2)

    # Bridges & underpasses summary (one row per original classified OSM way; Trap T-6 min approach HAND)
    if len(split_roads_m) > 0:
        sr_ll = split_roads_m.to_crs("OGC:CRS84")
        split_roads_m = split_roads_m.copy()
        split_roads_m["rep_eid"] = seg_rep_eid
        split_roads_m["hand_m"] = seg_hand_m
        struct = split_roads_m[
            split_roads_m["is_river_bridge"] | split_roads_m["is_dry_flyover"] | split_roads_m["is_underpass"]
        ]
        b_rows: list[dict[str, Any]] = []
        for wid, grp in struct.groupby("osm_way_id", sort=True):
            first = grp.iloc[0]
            geom_m = grp.geometry.union_all()
            mid_m = geom_m.centroid
            mid_ll = gpd.GeoSeries([mid_m], crs=metric_crs).to_crs("OGC:CRS84").iloc[0]
            geom_ll = sr_ll.loc[grp.index].geometry.union_all()
            vals = grp["hand_m"].to_numpy(dtype=np.float32)
            hand_val = float(np.nanmin(vals)) if np.any(np.isfinite(vals)) else float("nan")
            b_rows.append(
                {
                    "edge_id": int(first["rep_eid"]),
                    "osm_way_id": int(wid),
                    "name": str(first["name"]),
                    "cls": str(first["structure_kind"]),
                    "lon": float(mid_ll.x),
                    "lat": float(mid_ll.y),
                    "hand_m": np.float32(hand_val),
                    "geometry": geom_ll,
                }
            )
        bridges_gdf = gpd.GeoDataFrame(b_rows, geometry="geometry", crs="OGC:CRS84")
    else:
        bridges_gdf = gpd.GeoDataFrame(
            columns=["edge_id", "osm_way_id", "name", "cls", "lon", "lat", "hand_m", "geometry"],
            crs="OGC:CRS84",
        )
    bridges_gdf.to_parquet(out_dir / "bridges.parquet", index=False)

    # Facilities (snapped to connected street component)
    if len(facilities_raw) > 0 and main_tree is not None:
        fac_m = facilities_raw.to_crs(metric_crs)
        f_pts = np.column_stack([fac_m.geometry.x.to_numpy(), fac_m.geometry.y.to_numpy()])
        _dists, f_idx = main_tree.query(f_pts, k=1)
        f_nids = main_nodes[f_idx]
        fac_out = gpd.GeoDataFrame(
            {
                "facility_id": facilities_raw["facility_id"].astype(str).to_numpy(),
                "type": facilities_raw["facility_type"].astype(str).to_numpy(),
                "name": facilities_raw["name"].fillna("").astype(str).to_numpy(),
                "lon": facilities_raw.geometry.x.to_numpy(dtype=np.float64),
                "lat": facilities_raw.geometry.y.to_numpy(dtype=np.float64),
                "node_id": f_nids.astype(np.int32),
                "hand_m": node_hand_m[f_nids].astype(np.float32),
                "geometry": facilities_raw.geometry.to_numpy(),
            },
            crs="OGC:CRS84",
        )
    else:
        fac_out = gpd.GeoDataFrame(
            columns=["facility_id", "type", "name", "lon", "lat", "node_id", "hand_m", "geometry"],
            crs="OGC:CRS84",
        )
    fac_out.to_parquet(out_dir / "facilities.parquet", index=False)

    # Clipped wards GeoJSON (OGC:CRS84 / WGS84)
    wards_gdf = gpd.read_file(wards_path) if (wards_path is not None and wards_path.exists()) else None
    if wards_gdf is not None and len(wards_gdf) > 0:
        wards_ll = wards_gdf.to_crs("OGC:CRS84") if wards_gdf.crs is not None else wards_gdf
        wards_clip = gpd.clip(wards_ll, box(*bbox))
        wards_clip.to_file(out_dir / "wards.geojson", driver="GeoJSON")
    else:
        wards_clip = None
        (out_dir / "wards.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")

    # WorldPop H3 hexes enriched with exact required columns
    if wpop is not None and wpop.exists():
        hex_raw = aggregate_worldpop_to_h3(wpop, bbox, resolution=resolution, wards_gdf=None)
    else:
        hex_raw = gpd.GeoDataFrame(columns=["hex_idx", "hex_id", "population", "geometry"], crs="OGC:CRS84")
    hex_joined = _join_wards(hex_raw, wards_gdf)
    if len(hex_joined) > 0 and main_tree is not None:
        lat_lon = [h3.cell_to_latlng(hx) for hx in hex_joined["hex_id"]]
        h_lat = np.asarray([p[0] for p in lat_lon], dtype=np.float64)
        h_lon = np.asarray([p[1] for p in lat_lon], dtype=np.float64)
        h_pts_m = gpd.GeoSeries.from_xy(h_lon, h_lat, crs="OGC:CRS84").to_crs(metric_crs)
        h_xy = np.column_stack([h_pts_m.x.to_numpy(), h_pts_m.y.to_numpy()])
        h_dists, h_idx = main_tree.query(h_xy, k=1)
        h_nids = main_nodes[h_idx]
        hex_out = gpd.GeoDataFrame(
            {
                "hex_idx": hex_joined["hex_idx"].to_numpy(dtype=np.int32),
                "hex_id": hex_joined["hex_id"].astype(str).to_numpy(),
                "lon": h_lon,
                "lat": h_lat,
                "pop": hex_joined["population"].to_numpy(dtype=np.float64),
                "snap_node_id": h_nids.astype(np.int32),
                "ward_id": hex_joined["ward_id"].astype(str).to_numpy(),
                "ward_name": hex_joined["ward_name"].astype(str).to_numpy(),
                "geometry": hex_joined.geometry.to_numpy(),
            },
            crs="OGC:CRS84",
        )
        hex_snap_max_m = round(float(np.max(h_dists)), 2)
    else:
        hex_out = gpd.GeoDataFrame(
            columns=["hex_idx", "hex_id", "lon", "lat", "pop", "snap_node_id", "ward_id", "ward_name", "geometry"],
            crs="OGC:CRS84",
        )
        hex_snap_max_m = 0.0
    hex_out.to_parquet(out_dir / "hexes.parquet", index=False)

    # Register compiled GeoParquet tables in DuckDB store (T11)
    con = duckdb.connect(str(out_dir / "snapshot.duckdb"))
    try:
        for tbl in ("hexes", "facilities", "bridges"):
            p = (out_dir / f"{tbl}.parquet").as_posix().replace("'", "''")
            con.execute(f"CREATE OR REPLACE VIEW {tbl} AS SELECT * FROM read_parquet('{p}')")
    finally:
        con.close()

    rss_log["end_mb"] = round(rss_mb(), 2)
    rss_log["peak_mb"] = round(max(rss_log.values()), 2)
    elapsed_s = round(time.perf_counter() - t_start, 2)

    cls_counts = bridges_gdf["cls"].value_counts().to_dict() if len(bridges_gdf) else {}
    fac_counts = fac_out["type"].value_counts().to_dict() if len(fac_out) else {}
    manifest: dict[str, Any] = {
        "city_id": profile.id,
        "city_name": profile.name,
        "mode": mode,
        "is_synthetic": False,
        "assumptions_hash": assumptions_hash,
        "data_year": int(profile.population_year),
        "bbox": list(bbox),
        "crs_epsg": crs_epsg,
        "ingest_time_s": elapsed_s,
        "rss_mb": rss_log,
        "counts": {
            "nodes": int(bundle.n_nodes),
            "edges": int(bundle.n_edges),
            "street_nodes": int(n_street_nodes),
            "street_edges": int(len(split_roads_m)),
            "largest_component_nodes": int(len(main_nodes)),
            "largest_component_frac": round(largest_frac, 4),
            "river_bridges": int(cls_counts.get("river_bridge", 0)),
            "dry_flyovers": int(cls_counts.get("dry_flyover", 0)),
            "underpasses": int(cls_counts.get("underpass", 0)),
            "facilities": int(len(fac_out)),
            "facilities_by_type": {str(k): int(v) for k, v in sorted(fac_counts.items())},
            "hexes": int(len(hex_out)),
            "hex_snap_dist_max_m": hex_snap_max_m,
            "total_pop": round(float(hex_out["pop"].sum()) if len(hex_out) else 0.0, 2),
            "wards_clipped": int(len(wards_clip)) if wards_clip is not None else 0,
            "bus_snap_rate": float(gtfs_stats.get("bus", {}).get("snap_rate", 0.0)),
            "metro_snap_rate": float(gtfs_stats.get("metro", {}).get("snap_rate", 0.0)),
            "gtfs": gtfs_stats,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Anvexa snapshot (A3 graph.npz, GeoParquet, GeoJSON, DuckDB).")
    parser.add_argument("--city", type=Path, required=True, help="Path to city YAML profile.")
    parser.add_argument("--out", type=Path, required=True, help="Output snapshot directory.")
    parser.add_argument("--assumptions", type=Path, default=Path("backend/config/assumptions.default.json"))
    parser.add_argument("--bus-gtfs", type=Path, default=None, help="Override bus GTFS zip path.")
    parser.add_argument("--metro-gtfs", type=Path, default=None, help="Override metro GTFS zip path.")
    parser.add_argument("--raw-root", type=Path, default=None, help="Base directory for relative raw_files paths.")
    parser.add_argument("--resolution", type=int, default=8, help="H3 resolution.")
    parser.add_argument("--full", action="store_true", help="Use bbox_full instead of bbox_corridor.")
    args = parser.parse_args()
    manifest = run_snapshot(
        args.city,
        args.out,
        args.assumptions,
        use_corridor=not args.full,
        bus_gtfs_override=args.bus_gtfs,
        metro_gtfs_override=args.metro_gtfs,
        raw_root=args.raw_root,
        resolution=args.resolution,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
