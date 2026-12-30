"""Track 0.1 (Bridge Approach HAND) & Track 0.2 (Connected Inundation) audit on real Pune data."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from scipy.ndimage import label as nd_label

from anvexa.config import load_city_profile
from anvexa.flood.hand_model import (
    compute_connected_inundation_mask,
    compute_hand_raster,
    compute_raw_inundation_mask,
    filter_river_waterways,
    raster_pixel_areas_km2,
    resample_single_bridge_approach_hand,
    sample_hand_raster_at_points,
    trace_approach_points_from_graph,
)
from anvexa.flood.scenarios import discharge_to_stage_m
from anvexa.graph.multimodal import EdgeFlag
from anvexa.ingest.bridges import find_asset_threshold_override

REPO_ROOT = Path(__file__).resolve().parents[2]
CITY_YAML = REPO_ROOT / "backend" / "config" / "cities" / "pune.yaml"
SNAP_DIR = REPO_ROOT / "data" / "snapshots" / "pune"
DEM_TIF = REPO_ROOT / "data" / "raw" / "Copernicus_DSM_COG_10_N18_00_E073_00_DEM.tif"


def _find_fabdem_files(data_dir: Path) -> list[str]:
    return [str(p.relative_to(REPO_ROOT)) for p in data_dir.rglob("*") if "fabdem" in p.name.lower()]


def _stage_to_approx_discharge(stage_m: float, cd: np.ndarray, cs: np.ndarray) -> float | None:
    if not np.isfinite(stage_m):
        return None
    if stage_m <= float(cs[0]):
        return float(cd[0])
    if stage_m > float(cs[-1]):
        return None
    return float(np.interp(float(stage_m), cs, cd))


def _build_street_adj(
    indptr: np.ndarray,
    indices: np.ndarray,
    edge_id_of_csr: np.ndarray,
    layer: np.ndarray,
    flags: np.ndarray,
    len_m: np.ndarray,
    n_nodes: int,
) -> list[list[tuple[int, float]]]:
    """Undirected street adjacency excluding river-bridge edges for tracing road approaches."""
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]
    counts = np.diff(indptr)
    rows = np.repeat(np.arange(n_nodes, dtype=np.int32), counts)
    rb_flag = int(EdgeFlag.RIVER_BRIDGE)
    keep = (layer[edge_id_of_csr] == 0) & ((flags[edge_id_of_csr] & rb_flag) == 0)
    us = rows[keep]
    vs = indices[keep]
    lens = len_m[edge_id_of_csr[keep]]
    for u, v, d in zip(us.tolist(), vs.tolist(), lens.tolist()):
        if u != v and d > 0.0:
            adj[u].append((v, float(d)))
            adj[v].append((u, float(d)))
    return adj


def _confusion_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    rec = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4) if prec is not None else None,
        "recall": round(rec, 4) if rec is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }


def _check_locality_radius(
    mask: np.ndarray,
    transform: rasterio.Affine,
    lon: float,
    lat: float,
    radius_m: float = 150.0,
) -> bool:
    h, w = mask.shape
    row_c, col_c = rasterio.transform.rowcol(transform, lon, lat)
    cos_lat = math.cos(math.radians(lat))
    dy_m = abs(float(transform.e)) * 110_574.0
    dx_m = abs(float(transform.a)) * 111_320.0 * cos_lat
    ry = max(1, int(math.ceil(radius_m / dy_m)))
    rx = max(1, int(math.ceil(radius_m / dx_m)))
    r0, r1 = max(0, row_c - ry), min(h, row_c + ry + 1)
    c0, c1 = max(0, col_c - rx), min(w, col_c + rx + 1)
    if r0 >= r1 or c0 >= c1:
        return False
    rr, cc = np.ogrid[r0:r1, c0:c1]
    dist_m = np.hypot((cc - col_c) * dx_m, (rr - row_c) * dy_m)
    return bool(np.any(mask[r0:r1, c0:c1] & (dist_m <= radius_m)))


def main() -> None:
    t0 = time.perf_counter()
    profile = load_city_profile(CITY_YAML)
    manifest = json.loads((SNAP_DIR / "manifest.json").read_text(encoding="utf-8"))
    cd = np.asarray(manifest["discharge_curve"]["discharges"], dtype=np.float64)
    cs = np.asarray(manifest["discharge_curve"]["stages_m"], dtype=np.float64)
    bbox = tuple(float(x) for x in profile.bbox_full)

    fabdem_files = _find_fabdem_files(REPO_ROOT / "data")
    print(f"=== FABDEM CHECK ===")
    if fabdem_files:
        print(f"FOUND: {fabdem_files}")
    else:
        print("FABDEM not obtained locally (CC BY-NC-SA 4.0 check pending); ran GLO-30 connected vs raw comparison")

    rivers_gdf = gpd.read_file(SNAP_DIR / "rivers.geojson")
    river_only_gdf = filter_river_waterways(rivers_gdf, named_rivers=profile.named_rivers, river_only=True)
    print(f"\n=== HAND RASTER (GLO-30, river-only) ===")
    t_hr = time.perf_counter()
    hand_grid, channel_mask, transform, metric_crs = compute_hand_raster(
        DEM_TIF,
        bbox,
        rivers_gdf,
        named_rivers=profile.named_rivers,
        river_only=True,
        channel_spacing_m=30.0,
    )
    hr_s = time.perf_counter() - t_hr
    areas_km2 = raster_pixel_areas_km2(hand_grid.shape, transform, is_geographic=True)
    total_area_km2 = float(areas_km2.sum())
    print(
        f"shape={hand_grid.shape} total_pixels={hand_grid.size} "
        f"finite={int(np.isfinite(hand_grid).sum())} channel_pixels={int(channel_mask.sum())} "
        f"rivers_used={len(river_only_gdf)}/{len(rivers_gdf)} "
        f"bbox_area_km2={total_area_km2:.2f} metric_crs={metric_crs} runtime_s={hr_s:.2f}"
    )

    # Load graph & bridges for Track 0.1
    bridges = gpd.read_parquet(SNAP_DIR / "bridges.parquet")
    rb = bridges[bridges["cls"] == "river_bridge"].sort_values(["osm_way_id", "edge_id"]).reset_index(drop=True)
    with np.load(SNAP_DIR / "graph.npz", allow_pickle=False) as z:
        indptr = np.asarray(z["indptr"], dtype=np.int32)
        indices = np.asarray(z["indices"], dtype=np.int32)
        edge_id_of_csr = np.asarray(z["edge_id_of_csr_pos"], dtype=np.int32)
        layer = np.asarray(z["layer"], dtype=np.uint8)
        flags = np.asarray(z["flags"], dtype=np.uint32)
        len_m = np.asarray(z["len_m"], dtype=np.float32)
        node_xy = np.asarray(z["node_xy"], dtype=np.float64)

    n_nodes = len(node_xy)
    n_edges = len(edge_id_of_csr)
    counts = np.diff(indptr)
    rows_all = np.repeat(np.arange(n_nodes, dtype=np.int32), counts)
    edge_u = np.full(n_edges, -1, dtype=np.int32)
    edge_v = np.full(n_edges, -1, dtype=np.int32)
    edge_u[edge_id_of_csr] = rows_all
    edge_v[edge_id_of_csr] = indices

    adj = _build_street_adj(indptr, indices, edge_id_of_csr, layer, flags, len_m, n_nodes)
    tr_to_ll = Transformer.from_crs(metric_crs, "OGC:CRS84", always_xy=True)

    def sample_hand_metric(xy: np.ndarray) -> np.ndarray:
        lons, lats = tr_to_ll.transform(xy[:, 0], xy[:, 1])
        return sample_hand_raster_at_points(hand_grid, transform, lons, lats)

    print(f"\n=== TRACK 0.1: BRIDGE APPROACH HAND RESAMPLING (ALL {len(rb)} RIVER BRIDGES) ===")
    all_rows: list[dict[str, Any]] = []
    zero_rows: list[dict[str, Any]] = []
    override_rows: list[dict[str, Any]] = []
    n_fixed = 0
    n_unrel = 0
    n_still_pos = 0
    n_early_close_no_reason = 0

    for _, row in rb.iterrows():
        eid = int(row["edge_id"])
        oid = int(row["osm_way_id"])
        name = str(row["name"] or "")
        old_hand = float(row["hand_m"])
        lon, lat = float(row["lon"]), float(row["lat"])
        u, v = int(edge_u[eid]), int(edge_v[eid])

        sample_xy, sample_dists, method = trace_approach_points_from_graph(
            u, v, adj, node_xy, distances_m=(30.0, 60.0, 100.0)
        )
        res = resample_single_bridge_approach_hand(
            sample_xy,
            sample_dists,
            sample_hand_metric,
            zero_tol_m=0.0,
            sample_method=method,
        )

        ovr = find_asset_threshold_override(name, profile.asset_thresholds)
        override_name = None
        override_q = None
        override_stage_m = None
        if ovr is not None:
            override_name, override_q, _ovr_src = ovr
            override_stage_m = discharge_to_stage_m(override_q, cd, cs)

        if ovr is not None:
            final_hand_m = override_stage_m
            final_unreliable = False
            status = "asset_override"
            reason = f"override_from_city_profile: {override_name} ({int(override_q)} cusecs -> {override_stage_m:.3f} m)"
        elif res.hand_unreliable:
            final_hand_m = None
            final_unreliable = True
            status = "hand_unreliable"
            reason = res.reason
        else:
            final_hand_m = round(res.hand_m, 3)
            final_unreliable = False
            status = "fixed" if old_hand == 0.0 else "ok"
            reason = res.reason

        first_stage = override_stage_m if override_stage_m is not None else final_hand_m
        first_q = override_q if override_q is not None else (
            _stage_to_approx_discharge(float(final_hand_m), cd, cs) if final_hand_m is not None else None
        )

        # Gate check: would bridge close below first plausible stage without a reason string?
        closes_early_no_reason = False
        if not final_unreliable and final_hand_m is not None and final_hand_m <= 0.0 and not reason:
            closes_early_no_reason = True
        if override_stage_m is not None and final_hand_m is not None and final_hand_m < override_stage_m - 1e-6:
            closes_early_no_reason = True
        if closes_early_no_reason:
            n_early_close_no_reason += 1

        rec = {
            "edge_id": eid,
            "osm_way_id": oid,
            "name": name,
            "lon": round(lon, 6),
            "lat": round(lat, 6),
            "old_hand_m": round(old_hand, 3),
            "resampled_hand_m": round(res.hand_m, 3) if np.isfinite(res.hand_m) else None,
            "final_hand_m": round(float(final_hand_m), 3) if final_hand_m is not None else None,
            "hand_unreliable": final_unreliable,
            "status": status,
            "first_plausible_stage_m": round(float(first_stage), 3) if first_stage is not None else None,
            "approx_discharge_cusecs": round(float(first_q), 0) if first_q is not None else None,
            "n_pos": res.n_positive,
            "n_zero": res.n_zero,
            "n_nonfinite": res.n_nonfinite,
            "sample_method": method,
            "sampled_values_m": [None if not np.isfinite(x) else round(float(x), 3) for x in res.sampled_values_m],
            "sampled_dists_m": [round(float(x), 1) for x in res.sampled_distances_m],
            "reason": reason,
        }
        all_rows.append(rec)
        if old_hand == 0.0:
            zero_rows.append(rec)
            if status == "fixed":
                n_fixed += 1
            elif status == "hand_unreliable":
                n_unrel += 1
        elif status == "ok":
            n_still_pos += 1
        if ovr is not None:
            override_rows.append(rec)

    print(f"Total river_bridges: {len(all_rows)}")
    print(f"Old HAND == 0.0 count: {len(zero_rows)}")
    print(f"  fixed: {n_fixed}")
    print(f"  hand_unreliable: {n_unrel}")
    print(f"Old HAND > 0.0 ok: {n_still_pos}")
    print(f"Asset threshold overrides applied: {len(override_rows)}")
    for o in override_rows:
        print(f"  OVERRIDE edge={o['edge_id']} osm={o['osm_way_id']} name={o['name']!r} old={o['old_hand_m']} resampled={o['resampled_hand_m']} -> {o['final_hand_m']}m ({o['approx_discharge_cusecs']} cusecs)")
    print(f"GATE early_close_without_reason: {n_early_close_no_reason}")

    print("\n--- ALL 27 PREVIOUSLY HAND == 0.0 RIVER BRIDGES ---")
    for i, r in enumerate(zero_rows, 1):
        print(
            f"{i:2d}. edge={r['edge_id']:6d} osm={r['osm_way_id']:10d} "
            f"status={r['status']:15s} old=0.000 new={str(r['final_hand_m']):>6s}m "
            f"q={str(r['approx_discharge_cusecs']):>8s} "
            f"pos/z/nf={r['n_pos']}/{r['n_zero']}/{r['n_nonfinite']} "
            f"method={r['sample_method']} name={r['name']!r}"
        )
        print(f"      samples_m={r['sampled_values_m']} reason={r['reason']}")

    # Track 0.2: Connected vs raw inundation across all 9 flood_ladder rungs
    print("\n=== TRACK 0.2: RAW VS CONNECTED INUNDATION (GLO-30, 8-CONNECTIVITY) ===")
    rungs = sorted(profile.flood_ladder, key=lambda x: x.discharge_cusecs)
    prev_raw: np.ndarray | None = None
    prev_conn: np.ndarray | None = None
    mono_raw_ok = True
    mono_conn_ok = True

    area_rows: list[dict[str, Any]] = []
    rung_cm_pt_raw: list[dict[str, Any]] = []
    rung_cm_pt_conn: list[dict[str, Any]] = []
    rung_cm_150_raw: list[dict[str, Any]] = []
    rung_cm_150_conn: list[dict[str, Any]] = []

    tot_pt_raw = [0, 0, 0, 0]
    tot_pt_conn = [0, 0, 0, 0]
    tot_150_raw = [0, 0, 0, 0]
    tot_150_conn = [0, 0, 0, 0]

    struct8 = np.ones((3, 3), dtype=np.uint8)
    for rung in rungs:
        q = float(rung.discharge_cusecs)
        stage_m = discharge_to_stage_m(q, cd, cs)
        raw_m = compute_raw_inundation_mask(hand_grid, stage_m)
        conn_m = compute_connected_inundation_mask(hand_grid, stage_m, channel_mask, connectivity=8)

        if prev_raw is not None and not bool(np.all(raw_m[prev_raw])):
            mono_raw_ok = False
        if prev_conn is not None and not bool(np.all(conn_m[prev_conn])):
            mono_conn_ok = False
        prev_raw = raw_m
        prev_conn = conn_m

        _, n_raw_comp = nd_label(raw_m, structure=struct8)
        _, n_conn_comp = nd_label(conn_m, structure=struct8)

        raw_km2 = float(areas_km2[raw_m].sum())
        conn_km2 = float(areas_km2[conn_m].sum())
        removed_km2 = raw_km2 - conn_km2
        removed_pct = (100.0 * removed_km2 / raw_km2) if raw_km2 > 0 else 0.0

        area_rows.append(
            {
                "discharge_cusecs": int(q),
                "locality": rung.locality,
                "stage_m": round(stage_m, 3),
                "raw_km2": round(raw_km2, 3),
                "connected_km2": round(conn_km2, 3),
                "removed_km2": round(removed_km2, 3),
                "removed_pct": round(removed_pct, 2),
                "raw_components": int(n_raw_comp),
                "connected_components": int(n_conn_comp),
                "isolated_components_dropped": int(n_raw_comp - n_conn_comp),
            }
        )
        print(
            f"Q={int(q):6d} stage={stage_m:6.3f}m raw={raw_km2:7.3f} km2 "
            f"conn={conn_km2:7.3f} km2 removed={removed_km2:6.3f} km2 ({removed_pct:5.2f}%) "
            f"comps={n_raw_comp}->{n_conn_comp}"
        )

        # Confusion matrix against all 9 localities at rung Q
        c_pr = [0, 0, 0, 0]
        c_pc = [0, 0, 0, 0]
        c_1r = [0, 0, 0, 0]
        c_1c = [0, 0, 0, 0]
        for loc in rungs:
            expected = float(loc.discharge_cusecs) <= q
            pt_raw = bool(sample_hand_raster_at_points(raw_m.astype(np.float32), transform, np.array([loc.lon]), np.array([loc.lat]))[0] > 0.5)
            pt_conn = bool(sample_hand_raster_at_points(conn_m.astype(np.float32), transform, np.array([loc.lon]), np.array([loc.lat]))[0] > 0.5)
            b_raw = _check_locality_radius(raw_m, transform, float(loc.lon), float(loc.lat), radius_m=150.0)
            b_conn = _check_locality_radius(conn_m, transform, float(loc.lon), float(loc.lat), radius_m=150.0)
            for pred, acc, tot in (
                (pt_raw, c_pr, tot_pt_raw),
                (pt_conn, c_pc, tot_pt_conn),
                (b_raw, c_1r, tot_150_raw),
                (b_conn, c_1c, tot_150_conn),
            ):
                if expected and pred:
                    acc[0] += 1; tot[0] += 1
                elif (not expected) and pred:
                    acc[1] += 1; tot[1] += 1
                elif expected and (not pred):
                    acc[2] += 1; tot[2] += 1
                else:
                    acc[3] += 1; tot[3] += 1

        rung_cm_pt_raw.append({"q": int(q), "stage_m": round(stage_m, 3), **_confusion_metrics(*c_pr)})
        rung_cm_pt_conn.append({"q": int(q), "stage_m": round(stage_m, 3), **_confusion_metrics(*c_pc)})
        rung_cm_150_raw.append({"q": int(q), "stage_m": round(stage_m, 3), **_confusion_metrics(*c_1r)})
        rung_cm_150_conn.append({"q": int(q), "stage_m": round(stage_m, 3), **_confusion_metrics(*c_1c)})

    print(f"\nMonotonicity across all 9 rungs: raw={mono_raw_ok}, connected={mono_conn_ok}")

    # Per-locality HAND diagnostics (exact pixel & 150 m min connected/raw)
    loc_rows: list[dict[str, Any]] = []
    print("\n--- LOCALITY HAND DIAGNOSTICS (GLO-30 RASTER) ---")
    for loc in rungs:
        pt_h = float(sample_hand_raster_at_points(hand_grid, transform, np.array([loc.lon]), np.array([loc.lat]))[0])
        h, w = hand_grid.shape
        rc, cc = rasterio.transform.rowcol(transform, loc.lon, loc.lat)
        cos_lat = math.cos(math.radians(loc.lat))
        dy_m = abs(float(transform.e)) * 110_574.0
        dx_m = abs(float(transform.a)) * 111_320.0 * cos_lat
        ry, rx = max(1, int(math.ceil(150.0 / dy_m))), max(1, int(math.ceil(150.0 / dx_m)))
        r0, r1 = max(0, rc - ry), min(h, rc + ry + 1)
        c0, c1 = max(0, cc - rx), min(w, cc + rx + 1)
        rr, ccc = np.ogrid[r0:r1, c0:c1]
        dist_m = np.hypot((ccc - cc) * dx_m, (rr - rc) * dy_m)
        patch = hand_grid[r0:r1, c0:c1][dist_m <= 150.0]
        min150 = float(np.nanmin(patch)) if np.any(np.isfinite(patch)) else math.nan
        st_req = discharge_to_stage_m(float(loc.discharge_cusecs), cd, cs)
        # First rung where connected mask floods exact pixel vs 150m buffer
        first_q_pt_conn = None
        first_q_150_conn = None
        for r2 in rungs:
            cm2 = compute_connected_inundation_mask(hand_grid, discharge_to_stage_m(float(r2.discharge_cusecs), cd, cs), channel_mask, connectivity=8)
            if first_q_pt_conn is None and bool(sample_hand_raster_at_points(cm2.astype(np.float32), transform, np.array([loc.lon]), np.array([loc.lat]))[0] > 0.5):
                first_q_pt_conn = int(r2.discharge_cusecs)
            if first_q_150_conn is None and _check_locality_radius(cm2, transform, float(loc.lon), float(loc.lat), radius_m=150.0):
                first_q_150_conn = int(r2.discharge_cusecs)
        lr = {
            "discharge_cusecs": int(loc.discharge_cusecs),
            "locality": loc.locality,
            "lon": loc.lon,
            "lat": loc.lat,
            "stage_at_threshold_m": round(st_req, 3),
            "pixel_hand_m": round(pt_h, 3) if np.isfinite(pt_h) else None,
            "min_hand_150m": round(min150, 3) if np.isfinite(min150) else None,
            "first_flood_q_pt_conn": first_q_pt_conn,
            "first_flood_q_150m_conn": first_q_150_conn,
        }
        loc_rows.append(lr)
        print(
            f"Q={int(loc.discharge_cusecs):5d} st={st_req:5.3f}m px_HAND={pt_h:6.3f}m "
            f"min150={min150:6.3f}m first_pt_conn={str(first_q_pt_conn):>5s} "
            f"first_150_conn={str(first_q_150_conn):>5s} | {loc.locality}"
        )

    print("\n--- AGGREGATE CONFUSION MATRIX (9 RUNGS x 9 LOCALITIES = 81 PAIRS) ---")
    print("Point Raw :", _confusion_metrics(*tot_pt_raw))
    print("Point Conn:", _confusion_metrics(*tot_pt_conn))
    print("150m Raw  :", _confusion_metrics(*tot_150_raw))
    print("150m Conn :", _confusion_metrics(*tot_150_conn))

    print("\n--- PER-RUNG CONFUSION (POINT CONNECTED) ---")
    for r in rung_cm_pt_conn:
        print(f"Q={r['q']:5d} stage={r['stage_m']:5.3f}m TP={r['tp']} FP={r['fp']} FN={r['fn']} TN={r['tn']} prec={r['precision']} rec={r['recall']} f1={r['f1']}")

    print("\n--- PER-RUNG CONFUSION (150m CONNECTED) ---")
    for r in rung_cm_150_conn:
        print(f"Q={r['q']:5d} stage={r['stage_m']:5.3f}m TP={r['tp']} FP={r['fp']} FN={r['fn']} TN={r['tn']} prec={r['precision']} rec={r['recall']} f1={r['f1']}")

    print("\n--- PER-RUNG CONFUSION (POINT RAW) ---")
    for r in rung_cm_pt_raw:
        print(f"Q={r['q']:5d} stage={r['stage_m']:5.3f}m TP={r['tp']} FP={r['fp']} FN={r['fn']} TN={r['tn']} prec={r['precision']} rec={r['recall']} f1={r['f1']}")

    print("\n--- PER-RUNG CONFUSION (150m RAW) ---")
    for r in rung_cm_150_raw:
        print(f"Q={r['q']:5d} stage={r['stage_m']:5.3f}m TP={r['tp']} FP={r['fp']} FN={r['fn']} TN={r['tn']} prec={r['precision']} rec={r['recall']} f1={r['f1']}")

    out_summary = {
        "fabdem_files": fabdem_files,
        "hand_raster_shape": list(hand_grid.shape),
        "channel_pixels": int(channel_mask.sum()),
        "rivers_used": len(river_only_gdf),
        "total_bbox_area_km2": round(total_area_km2, 2),
        "track01": {
            "total_river_bridges": len(all_rows),
            "old_zero_hand_count": len(zero_rows),
            "fixed": n_fixed,
            "hand_unreliable": n_unrel,
            "overrides": override_rows,
            "early_close_without_reason": n_early_close_no_reason,
            "zero_hand_bridges": zero_rows,
        },
        "track02": {
            "monotonic_raw": mono_raw_ok,
            "monotonic_connected": mono_conn_ok,
            "area_by_rung": area_rows,
            "localities": loc_rows,
            "agg_point_raw": _confusion_metrics(*tot_pt_raw),
            "agg_point_conn": _confusion_metrics(*tot_pt_conn),
            "agg_150m_raw": _confusion_metrics(*tot_150_raw),
            "agg_150m_conn": _confusion_metrics(*tot_150_conn),
            "per_rung_point_raw": rung_cm_pt_raw,
            "per_rung_point_conn": rung_cm_pt_conn,
            "per_rung_150m_raw": rung_cm_150_raw,
            "per_rung_150m_conn": rung_cm_150_conn,
        },
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }
    print(f"\nTOTAL_RUNTIME_S={out_summary['total_runtime_s']}")


if __name__ == "__main__":
    main()
