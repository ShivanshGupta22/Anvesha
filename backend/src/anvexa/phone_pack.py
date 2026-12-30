"""T38: Export compact offline citizen phone pack (<25 MB chunks) with original edge-ID map."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pyproj import Transformer

from anvexa.graph.multimodal import EdgeFlag, EdgeLayer

MAX_CHUNK_BYTES = 24 * 1024 * 1024  # Strictly under 25 MB safety margin
PACK_SCHEMA_VERSION = "v2"
BRIDGE_OR_UNDERPASS_MASK = int(
    EdgeFlag.BRIDGE | EdgeFlag.RIVER_BRIDGE | EdgeFlag.DRY_FLYOVER | EdgeFlag.UNDERPASS
)
FLAG_BIT_STEPS = 1
FLAG_BIT_LIT = 2
FLAG_BIT_UNLIT = 4
FLAG_BIT_UNDERPASS = 8
FLAG_BIT_RIVER_BRIDGE = 16
FLAG_BIT_DRY_FLYOVER = 32
FLAG_BIT_MAIN_ROAD = 64  # Walk/road edges belonging to a bus-served arterial/corridor way


def _load_preset_flood_summary(presets_dir: Path | None) -> dict[str, Any] | None:
    """Summarize the 40k-cusec preset's closed OSM way IDs from ``presets_dir`` if present."""
    if presets_dir is None or not presets_dir.is_dir():
        return None
    matches = sorted(presets_dir.glob("d40000_*.json"))
    if not matches:
        return None
    preset_path = matches[0]
    data = json.loads(preset_path.read_text(encoding="utf-8"))
    blocked_ids = [str(x) for x in data.get("blocked_bridge_ids", [])]
    way_ids = sorted(
        {
            int(item[4:])
            for item in blocked_ids
            if item.startswith("way:") and item[4:].isdigit()
        }
    )
    non_way_count = sum(1 for item in blocked_ids if not (item.startswith("way:") and item[4:].isdigit()))
    return {
        "source_file": preset_path.name,
        "discharge_cusecs": int(data.get("discharge_cusecs", 40000)),
        "stage_m": float(data.get("stage_m", 0.0)),
        "closed_total_count": len(blocked_ids),
        "way_id_count": len(way_ids),
        "non_way_count": non_way_count,
        "way_ids": way_ids,
    }


def _resolve_gtfs_zip(zip_path: Path, tmp_dir: Path) -> Path | None:
    """Return a flat GTFS zip path, unwrapping a nested compat/gtfs zip when needed."""
    if not zip_path.is_file():
        return None
    required = {"stops.txt", "routes.txt", "trips.txt", "stop_times.txt"}
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            if required.issubset(names):
                return zip_path
            nested = sorted(
                n for n in names if n.lower().endswith(".zip")
            )
            # Prefer explicit *_compat.zip when multiple nested archives exist.
            nested.sort(key=lambda n: (0 if "compat" in n.lower() else 1, n))
            for inner_name in nested:
                data = zf.read(inner_name)
                candidate = tmp_dir / Path(inner_name).name
                candidate.write_bytes(data)
                try:
                    with zipfile.ZipFile(candidate, "r") as izf:
                        if required.issubset(set(izf.namelist())):
                            return candidate
                except zipfile.BadZipFile:
                    continue
    except zipfile.BadZipFile:
        return None
    return None


def _format_gtfs_label(mode: str, short_name: str, long_name: str, route_id: str) -> str:
    """Format a readable route label directly from GTFS route fields without inventing."""
    sn = short_name.strip()
    ln = long_name.strip()
    rid = route_id.strip()
    if mode == "metro":
        if ln:
            if ln.lower().startswith("metro "):
                return ln
            return f"Metro {ln}"
        if sn:
            return f"Metro {sn}"
        return f"Metro {rid}"
    # Bus
    if sn:
        return f"Bus {sn}"
    if ln:
        return f"Bus {ln}"
    return f"Bus {rid}"


def _match_gtfs_labels_for_mode(
    zip_path: Path,
    *,
    mode: str,
    graph_layer: int,
    layer: np.ndarray,
    route_pattern_id: np.ndarray,
    w_transit: np.ndarray,
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    node_xy: np.ndarray,
    crs_epsg: int,
    bbox: list[float] | None,
) -> dict[int, dict[str, Any]]:
    """Geometrically match graph patterns to GTFS routes with strict uniqueness checks.

    Returns a mapping only for patterns that match unambiguously by ordered stop sequence
    (<= 400 m max stop-to-node distance, unique label or <= 2 s exact headway tie-break).
    Unmatched or ambiguous patterns are intentionally omitted so callers fall back honestly
    to ``pattern_id`` labels.
    """
    from anvexa.ingest.gtfs_validate import validate_and_extract_gtfs

    graph_pids = sorted(
        int(x) for x in np.unique(route_pattern_id[(layer == graph_layer) & (route_pattern_id >= 0)])
    )
    if not graph_pids:
        return {}

    with tempfile.TemporaryDirectory() as td:
        resolved = _resolve_gtfs_zip(zip_path, Path(td))
        if resolved is None:
            return {}
        # Read routes.txt long names once for clean metro/bus labels.
        long_names: dict[str, str] = {}
        short_names: dict[str, str] = {}
        with zipfile.ZipFile(resolved, "r") as zf:
            if "routes.txt" in zf.namelist():
                import csv
                import io

                with zf.open("routes.txt") as fh:
                    reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig", newline=""))
                    for row in reader:
                        rid = (row.get("route_id") or "").strip()
                        if not rid:
                            continue
                        long_names[rid] = (row.get("route_long_name") or "").strip()
                        short_names[rid] = (row.get("route_short_name") or "").strip()

        g = validate_and_extract_gtfs(resolved)

    stops_df = g.get("stops")
    patterns = g.get("patterns") or []
    if stops_df is None or len(stops_df) == 0 or not patterns:
        return {}

    lons = stops_df["lon"].to_numpy(dtype=np.float64)
    lats = stops_df["lat"].to_numpy(dtype=np.float64)
    if crs_epsg > 0:
        tr_fwd = Transformer.from_crs("OGC:CRS84", crs_epsg, always_xy=True)
        sx, sy = tr_fwd.transform(lons, lats)
    else:
        sx, sy = lons, lats
    stop_id_to_xy = {
        str(sid): (float(x), float(y))
        for sid, x, y in zip(stops_df["stop_id"].to_numpy(), sx, sy)
    }

    if bbox and len(bbox) == 4:
        minx, miny, maxx, maxy = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        in_box = {
            str(sid)
            for sid, lo, la in zip(stops_df["stop_id"].to_numpy(), lons, lats)
            if minx <= lo <= maxx and miny <= la <= maxy
        }
    else:
        in_box = set(stop_id_to_xy.keys())

    # Index contiguous in-box stop runs of GTFS patterns by segment count.
    by_len: dict[int, list[tuple[dict[str, Any], list[str]]]] = {}
    for p in patterns:
        cur: list[str] = []
        for s in p.get("stop_ids") or []:
            s_str = str(s)
            if s_str in in_box and s_str in stop_id_to_xy:
                cur.append(s_str)
            else:
                if len(cur) >= 2:
                    by_len.setdefault(len(cur) - 1, []).append((p, cur))
                cur = []
        if len(cur) >= 2:
            by_len.setdefault(len(cur) - 1, []).append((p, cur))

    board_layer = int(EdgeLayer.BOARD)
    matched: dict[int, dict[str, Any]] = {}
    for gpid in graph_pids:
        eids = np.flatnonzero((layer == graph_layer) & (route_pattern_id == gpid))
        n_e = int(len(eids))
        cands = by_len.get(n_e)
        if not cands or n_e <= 0:
            continue

        # Reconstruct ordered physical stop node chain from the directed ride edges.
        out_map = {int(u_arr[e]): int(v_arr[e]) for e in eids}
        v_set = {int(v_arr[e]) for e in eids}
        starts = [u for u in out_map if u not in v_set]
        if len(starts) != 1:
            continue
        chain = [starts[0]]
        cur_n = starts[0]
        seen = {cur_n}
        while cur_n in out_map and out_map[cur_n] not in seen:
            cur_n = out_map[cur_n]
            chain.append(cur_n)
            seen.add(cur_n)
        if len(chain) != n_e + 1:
            continue

        b_eids = np.flatnonzero((layer == board_layer) & (route_pattern_id == gpid) & np.isfinite(w_transit))
        g_hw = float(np.median(w_transit[b_eids]) * 2.0) if len(b_eids) > 0 else None

        g_pts = node_xy[chain]
        scored: list[tuple[float, float, dict[str, Any]]] = []
        for p, sids in cands:
            c_pts = np.asarray([stop_id_to_xy[s] for s in sids], dtype=np.float64)
            max_d = float(np.sqrt(((g_pts - c_pts) ** 2).sum(axis=1)).max())
            if max_d <= 400.0:
                hw_diff = abs(float(p.get("headway_s", 0.0)) - g_hw) if g_hw is not None else 0.0
                scored.append((max_d, hw_diff, p))
        if not scored:
            continue

        scored.sort(key=lambda item: (item[0], item[1]))
        best_d = scored[0][0]
        close = [(d, hw, p) for d, hw, p in scored if d <= max(150.0, best_d + 50.0)]

        def _cand_key(pat: dict[str, Any]) -> str:
            rid = str(pat.get("route_id", "")).strip()
            sn = (str(pat.get("route_short_name", "")) or short_names.get(rid, "")).strip()
            return sn or rid

        labels_set = {_cand_key(p) for _, _, p in close}
        chosen: dict[str, Any] | None = None
        if len(labels_set) == 1:
            chosen = close[0][2]
        elif g_hw is not None:
            hw_close = [(d, hw, p) for d, hw, p in close if hw <= 2.0]
            if len({_cand_key(p) for _, _, p in hw_close}) == 1 and hw_close:
                chosen = hw_close[0][2]

        if chosen is not None:
            rid = str(chosen.get("route_id", "")).strip()
            sn = (str(chosen.get("route_short_name", "")) or short_names.get(rid, "")).strip()
            ln = long_names.get(rid, "")
            entry: dict[str, Any] = {
                "label": _format_gtfs_label(mode, sn, ln, rid),
                "mode": mode,
                "label_source": "gtfs",
            }
            if sn:
                entry["short_name"] = sn
            matched[gpid] = entry
    return matched


def _build_route_meta(
    *,
    layer: np.ndarray,
    route_pattern_id: np.ndarray,
    kept_eids: np.ndarray,
    w_transit: np.ndarray,
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    node_xy: np.ndarray,
    crs_epsg: int,
    bbox: list[float] | None,
    bus_gtfs: Path | None = None,
    metro_gtfs: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Build compact ``route_pattern_id -> {label, mode, label_source}`` metadata."""
    bus_layer = int(EdgeLayer.BUS_RIDE)
    metro_layer = int(EdgeLayer.METRO_RIDE)
    kept_layer = layer[kept_eids]
    kept_rpid = route_pattern_id[kept_eids]

    pid_mode: dict[int, str] = {}
    for eid_l, eid_r in zip(kept_layer.tolist(), kept_rpid.tolist()):
        if eid_r < 0:
            continue
        if eid_l == bus_layer:
            pid_mode[eid_r] = "bus"
        elif eid_l == metro_layer:
            pid_mode[eid_r] = "metro"

    if not pid_mode:
        return {}

    gtfs_bus: dict[int, dict[str, Any]] = {}
    if bus_gtfs is not None:
        gtfs_bus = _match_gtfs_labels_for_mode(
            bus_gtfs,
            mode="bus",
            graph_layer=bus_layer,
            layer=layer,
            route_pattern_id=route_pattern_id,
            w_transit=w_transit,
            u_arr=u_arr,
            v_arr=v_arr,
            node_xy=node_xy,
            crs_epsg=crs_epsg,
            bbox=bbox,
        )

    gtfs_metro: dict[int, dict[str, Any]] = {}
    if metro_gtfs is not None:
        gtfs_metro = _match_gtfs_labels_for_mode(
            metro_gtfs,
            mode="metro",
            graph_layer=metro_layer,
            layer=layer,
            route_pattern_id=route_pattern_id,
            w_transit=w_transit,
            u_arr=u_arr,
            v_arr=v_arr,
            node_xy=node_xy,
            crs_epsg=crs_epsg,
            bbox=bbox,
        )

    route_meta: dict[str, dict[str, Any]] = {}
    for pid in sorted(pid_mode.keys()):
        mode = pid_mode[pid]
        if mode == "bus" and pid in gtfs_bus:
            route_meta[str(pid)] = gtfs_bus[pid]
        elif mode == "metro" and pid in gtfs_metro:
            route_meta[str(pid)] = gtfs_metro[pid]
        else:
            prefix = "Metro" if mode == "metro" else "Bus"
            route_meta[str(pid)] = {
                "label": f"{prefix} #{pid}",
                "mode": mode,
                "label_source": "pattern_id",
            }
    return route_meta


def export_phone_pack(
    snapshot_dir: Path,
    out_dir: Path,
    *,
    max_chunk_bytes: int = MAX_CHUNK_BYTES,
    compress: bool = True,
    presets_dir: Path | None = None,
    osm_incline_by_way: dict[int, float] | None = None,
    bus_gtfs: Path | None = None,
    metro_gtfs: Path | None = None,
) -> dict[str, Any]:
    """Export simplified multimodal citizen routing pack split under ``max_chunk_bytes``.

    Includes walk, transit, transfer/board/alight, and vehicle layers while preserving
    exact mapping from compact edge index back to source ``edge_id`` and ``osm_way_id``
    so published closures apply identically on phone Web Workers and the server.
    """
    if max_chunk_bytes <= 0:
        raise ValueError("max_chunk_bytes must be positive")

    manifest_src = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
    crs_epsg = int(manifest_src.get("crs_epsg") or 0)

    with np.load(snapshot_dir / "graph.npz", allow_pickle=False) as z:
        indptr = np.asarray(z["indptr"], dtype=np.int32)
        indices = np.asarray(z["indices"], dtype=np.int32)
        edge_id_of_csr = np.asarray(z["edge_id_of_csr_pos"], dtype=np.int32)
        w_walk = np.asarray(z["w_walk"], dtype=np.float64)
        w_transit = np.asarray(z["w_transit"], dtype=np.float64)
        w_vehicle = (
            np.asarray(z["w_vehicle"], dtype=np.float64)
            if "w_vehicle" in z.files
            else np.full(len(w_walk), np.inf, dtype=np.float64)
        )
        layer = np.asarray(z["layer"], dtype=np.uint8)
        flags = np.asarray(z["flags"], dtype=np.uint32)
        hand_m = np.asarray(z["hand_m"], dtype=np.float32)
        slope_pct = (
            np.asarray(z["slope_pct"], dtype=np.float32)
            if "slope_pct" in z.files
            else np.full(len(w_walk), np.nan, dtype=np.float32)
        )
        if "osm_incline_pct" in z.files:
            osm_incline_pct = np.asarray(z["osm_incline_pct"], dtype=np.float32)
        elif "incline_pct" in z.files:
            osm_incline_pct = np.asarray(z["incline_pct"], dtype=np.float32)
        else:
            osm_incline_pct = None
        seg_indptr = np.asarray(z["seg_indptr"], dtype=np.int32) if "seg_indptr" in z.files else None
        seg_road_eids = np.asarray(z["seg_road_edge_ids"], dtype=np.int32) if "seg_road_edge_ids" in z.files else None
        osm_way_id = np.asarray(z["osm_way_id"], dtype=np.int64)
        route_pattern_id = (
            np.asarray(z["route_pattern_id"], dtype=np.int32)
            if "route_pattern_id" in z.files
            else np.full(len(w_walk), -1, dtype=np.int32)
        )
        node_xy = np.asarray(z["node_xy"], dtype=np.float64)

    n_nodes = int(len(indptr) - 1)
    n_edges = int(len(w_walk))
    counts = np.diff(indptr)
    rows = np.repeat(np.arange(n_nodes, dtype=np.int32), counts)
    u_arr = np.full(n_edges, -1, dtype=np.int32)
    v_arr = np.full(n_edges, -1, dtype=np.int32)
    u_arr[edge_id_of_csr] = rows
    v_arr[edge_id_of_csr] = indices

    # Include walk + transit + transfer/board/alight + vehicle layers with finite cost
    walk_fin = np.isfinite(w_walk)
    tr_fin = np.isfinite(w_transit)
    veh_fin = np.isfinite(w_vehicle)
    keep = (u_arr >= 0) & (v_arr >= 0) & (walk_fin | tr_fin | veh_fin)
    kept_eids = np.flatnonzero(keep)

    # Compact node renumbering (only nodes touched by kept edges or facilities)
    fac_df = pd.read_parquet(snapshot_dir / "facilities.parquet")
    fac_nodes = fac_df["node_id"].dropna().astype(int).to_numpy()
    used_nodes = np.unique(
        np.concatenate([u_arr[kept_eids], v_arr[kept_eids], fac_nodes[(fac_nodes >= 0) & (fac_nodes < n_nodes)]])
    )
    old_to_new = np.full(n_nodes, -1, dtype=np.int32)
    old_to_new[used_nodes] = np.arange(len(used_nodes), dtype=np.int32)

    if crs_epsg > 0:
        tr = Transformer.from_crs(crs_epsg, "OGC:CRS84", always_xy=True)
        lons, lats = tr.transform(node_xy[used_nodes, 0], node_xy[used_nodes, 1])
    else:
        lons, lats = node_xy[used_nodes, 0], node_xy[used_nodes, 1]

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging.", dir=out_dir.parent))
    try:
        ext = ".json.gz" if compress else ".json"

        def _write_json(stem: str, obj: Any) -> dict[str, Any]:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            path = staging_dir / f"{stem}{ext}"
            payload = gzip.compress(raw, compresslevel=6) if compress else raw
            path.write_bytes(payload)
            return {
                "file": path.name,
                "bytes": len(payload),
                "raw_bytes": len(raw),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }

        # Compact coordinates rounded to 5 decimals (~1.1 m precision)
        nodes_meta = _write_json(
            "nodes",
            {
                "n": int(len(used_nodes)),
                "lon": [round(float(x), 5) for x in lons],
                "lat": [round(float(y), 5) for y in lats],
            },
        )

        facilities_payload = []
        for row in fac_df.itertuples(index=False):
            nid = int(row.node_id) if pd.notna(row.node_id) else -1
            if not (0 <= nid < n_nodes) or old_to_new[nid] < 0:
                continue
            facilities_payload.append(
                {
                    "id": str(row.facility_id),
                    "name": str(getattr(row, "name", "") or "").strip() or str(row.facility_id),
                    "type": str(row.type).strip().lower(),
                    "n": int(old_to_new[nid]),
                    "lon": round(float(row.lon), 5),
                    "lat": round(float(row.lat), 5),
                    "hand_m": None if pd.isna(row.hand_m) else round(float(row.hand_m), 2),
                }
            )
        fac_meta = _write_json("facilities", facilities_payload)

        # Compact bus-segment -> road-edge closure map so Web Worker cascades road closures onto BUS_RIDE edges.
        # Also collect bus-corridor road way IDs as an honest, data-derived proxy for MAIN_ROAD (bit 64).
        bus_seg_way_map: dict[str, list[int]] = {}
        bus_corridor_way_ids: set[int] = set()
        if seg_indptr is not None and seg_road_eids is not None and len(seg_indptr) == n_edges + 1:
            for c_idx, eid in enumerate(kept_eids.tolist()):
                if int(layer[eid]) != int(EdgeLayer.BUS_RIDE):
                    continue
                s0, s1 = int(seg_indptr[eid]), int(seg_indptr[eid + 1])
                if s1 <= s0:
                    continue
                wids = sorted(
                    {
                        int(osm_way_id[re])
                        for re in seg_road_eids[s0:s1]
                        if 0 <= int(re) < n_edges and int(osm_way_id[re]) > 0
                    }
                )
                if wids:
                    bus_seg_way_map[str(c_idx)] = wids
                    bus_corridor_way_ids.update(wids)

        # Compact edge tuples (v2):
        # [u, v, walk_s_or_neg1, transit_s_or_neg1, vehicle_s_or_neg1, layer, compact_flags, hand_m, slope_pct, route_pattern_id]
        # flags_mask bitfield: 1=STEPS, 2=LIT, 4=UNLIT, 8=UNDERPASS, 16=RIVER_BRIDGE, 32=DRY_FLYOVER, 64=MAIN_ROAD
        # V12 slope policy:
        #   - If numeric OSM `incline` is present (array in graph.npz or osm_incline_by_way), preserve it.
        #   - Else if edge carries BRIDGE / RIVER_BRIDGE / DRY_FLYOVER / UNDERPASS flag, export null (unknown)
        #     instead of false 30 m DSM deck slope.
        #   - Else export DEM slope_pct rounded to 1 decimal place (or null if non-finite).
        src_to_compact = np.full(n_edges, -1, dtype=np.int32)
        edges_all: list[list[float | int | None]] = []
        edge_id_map: list[list[int]] = []  # [src_edge_id, osm_way_id]
        bridge_underpass_slope_nulled_count = 0
        osm_incline_override_count = 0
        main_road_edges_count = 0
        walk_layer_int = int(EdgeLayer.WALK)
        veh_layer_int = int(EdgeLayer.VEHICLE)
        for c_idx, eid in enumerate(kept_eids.tolist()):
            src_to_compact[eid] = c_idx
            fl = int(flags[eid])
            wid_int = int(osm_way_id[eid])
            lyr_int = int(layer[eid])
            is_main_road = (
                wid_int > 0
                and wid_int in bus_corridor_way_ids
                and lyr_int in (walk_layer_int, veh_layer_int)
            )
            if is_main_road:
                main_road_edges_count += 1
            cf = (
                (FLAG_BIT_STEPS if (fl & int(EdgeFlag.STEPS)) else 0)
                | (FLAG_BIT_LIT if (fl & int(EdgeFlag.LIT)) else 0)
                | (FLAG_BIT_UNLIT if (fl & int(EdgeFlag.UNLIT)) else 0)
                | (FLAG_BIT_UNDERPASS if (fl & int(EdgeFlag.UNDERPASS)) else 0)
                | (FLAG_BIT_RIVER_BRIDGE if (fl & int(EdgeFlag.RIVER_BRIDGE)) else 0)
                | (FLAG_BIT_DRY_FLYOVER if (fl & int(EdgeFlag.DRY_FLYOVER)) else 0)
                | (FLAG_BIT_MAIN_ROAD if is_main_road else 0)
            )
            ws = round(float(w_walk[eid]), 2) if walk_fin[eid] else -1.0
            ts = round(float(w_transit[eid]), 2) if tr_fin[eid] else -1.0
            vs = round(float(w_vehicle[eid]), 2) if veh_fin[eid] else -1.0
            hm = round(float(hand_m[eid]), 2) if math.isfinite(float(hand_m[eid])) else None

            inc_val: float | None = None
            if osm_incline_pct is not None:
                raw_inc = float(osm_incline_pct[eid])
                if math.isfinite(raw_inc):
                    inc_val = raw_inc
            if inc_val is None and osm_incline_by_way and wid_int in osm_incline_by_way:
                raw_inc = float(osm_incline_by_way[wid_int])
                if math.isfinite(raw_inc):
                    inc_val = raw_inc

            if inc_val is not None:
                sp: float | None = round(inc_val, 1)
                osm_incline_override_count += 1
            elif (fl & BRIDGE_OR_UNDERPASS_MASK) != 0:
                sp = None
                bridge_underpass_slope_nulled_count += 1
            else:
                raw_sp = float(slope_pct[eid])
                sp = round(raw_sp, 1) if math.isfinite(raw_sp) else None

            edges_all.append(
                [
                    int(old_to_new[u_arr[eid]]),
                    int(old_to_new[v_arr[eid]]),
                    ws,
                    ts,
                    vs,
                    lyr_int,
                    cf,
                    hm,
                    sp,
                    int(route_pattern_id[eid]),
                ]
            )
            edge_id_map.append([int(eid), wid_int])

        bus_seg_meta = _write_json("bus_seg_map", bus_seg_way_map) if bus_seg_way_map else None

        raw_bbox = manifest_src.get("bbox")
        bbox_list = [float(x) for x in raw_bbox] if isinstance(raw_bbox, list) and len(raw_bbox) == 4 else None
        route_meta_map = _build_route_meta(
            layer=layer,
            route_pattern_id=route_pattern_id,
            kept_eids=kept_eids,
            w_transit=w_transit,
            u_arr=u_arr,
            v_arr=v_arr,
            node_xy=node_xy,
            crs_epsg=crs_epsg,
            bbox=bbox_list,
            bus_gtfs=bus_gtfs,
            metro_gtfs=metro_gtfs,
        )
        route_meta_file = _write_json("route_meta", route_meta_map) if route_meta_map else None
        route_meta_summary: dict[str, int] | None = None
        if route_meta_map:
            route_meta_summary = {
                "count": len(route_meta_map),
                "gtfs_count": sum(1 for v in route_meta_map.values() if v.get("label_source") == "gtfs"),
                "pattern_id_count": sum(1 for v in route_meta_map.values() if v.get("label_source") == "pattern_id"),
                "bus_count": sum(1 for v in route_meta_map.values() if v.get("mode") == "bus"),
                "metro_count": sum(1 for v in route_meta_map.values() if v.get("mode") == "metro"),
            }

        # Dynamic chunking strictly under max_chunk_bytes (shrinks row count if a chunk overflows).
        chunk_meta: list[dict[str, Any]] = []
        map_meta: list[dict[str, Any]] = []
        est_row = 50
        max_rows = max(500, int((max_chunk_bytes * 0.80) // est_row))
        if not compress:
            max_rows = max(250, int((max_chunk_bytes * 0.60) // est_row))

        chunk_idx = 0
        start = 0
        while start < len(edges_all):
            rows_try = min(max_rows, len(edges_all) - start)
            while True:
                end = start + rows_try
                e_chunk = _write_json(f"edges_{chunk_idx:03d}", {"offset": start, "edges": edges_all[start:end]})
                m_chunk = _write_json(f"edge_map_{chunk_idx:03d}", {"offset": start, "ids": edge_id_map[start:end]})
                if e_chunk["bytes"] <= max_chunk_bytes and m_chunk["bytes"] <= max_chunk_bytes:
                    break
                if rows_try <= 100:
                    raise RuntimeError(
                        f"Chunk {chunk_idx} exceeded max_chunk_bytes ({max_chunk_bytes}) even at {rows_try} rows"
                    )
                rows_try = max(100, rows_try // 2)
            chunk_meta.append(e_chunk)
            map_meta.append(m_chunk)
            start = end
            chunk_idx += 1

        preset_summary = _load_preset_flood_summary(presets_dir)

        version_hasher = hashlib.sha256()
        version_seed = {
            "schema_version": PACK_SCHEMA_VERSION,
            "city_id": manifest_src.get("city_id"),
            "scope": manifest_src.get("mode", "corridor"),
            "assumptions_hash": manifest_src.get("assumptions_hash"),
            "nodes_sha256": nodes_meta["sha256"],
            "facilities_sha256": fac_meta["sha256"],
            "edge_chunks_sha256": [c["sha256"] for c in chunk_meta],
            "edge_map_chunks_sha256": [m["sha256"] for m in map_meta],
            "bus_seg_map_sha256": bus_seg_meta["sha256"] if bus_seg_meta else "",
            "route_meta_sha256": route_meta_file["sha256"] if route_meta_file else "",
            "flood_40k_closed_way_ids": preset_summary["way_ids"] if preset_summary else [],
        }
        version_hasher.update(json.dumps(version_seed, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        pack_version = version_hasher.hexdigest()

        total_bytes = (
            nodes_meta["bytes"]
            + fac_meta["bytes"]
            + sum(c["bytes"] for c in chunk_meta)
            + sum(m["bytes"] for m in map_meta)
            + (bus_seg_meta["bytes"] if bus_seg_meta else 0)
            + (route_meta_file["bytes"] if route_meta_file else 0)
        )
        manifest: dict[str, Any] = {
            "schema_version": PACK_SCHEMA_VERSION,
            "version": pack_version,
            "city_id": manifest_src.get("city_id"),
            "scope": manifest_src.get("mode", "corridor"),
            "is_synthetic": bool(manifest_src.get("is_synthetic", False)),
            "assumptions_hash": manifest_src.get("assumptions_hash"),
            "data_year": manifest_src.get("data_year"),
            "compressed": compress,
            "max_chunk_bytes": max_chunk_bytes,
            "nodes_count": int(len(used_nodes)),
            "edges_count": int(len(edges_all)),
            "vehicle_edges_count": int(np.sum(keep & veh_fin)),
            "facilities_count": int(len(facilities_payload)),
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
            "edge_schema": [
                "u",
                "v",
                "walk_s_or_neg1",
                "transit_s_or_neg1",
                "vehicle_s_or_neg1",
                "layer",
                "compact_flags",
                "hand_m",
                "slope_pct",
                "route_pattern_id",
            ],
            "edge_map_schema": ["src_edge_id", "osm_way_id"],
            "compact_flag_bits": {
                "STEPS": FLAG_BIT_STEPS,
                "LIT": FLAG_BIT_LIT,
                "UNLIT": FLAG_BIT_UNLIT,
                "UNDERPASS": FLAG_BIT_UNDERPASS,
                "RIVER_BRIDGE": FLAG_BIT_RIVER_BRIDGE,
                "DRY_FLYOVER": FLAG_BIT_DRY_FLYOVER,
                "MAIN_ROAD": FLAG_BIT_MAIN_ROAD,
            },
            "slope_policy": "osm_incline_if_present;null_on_bridge_or_underpass;dem_on_regular_streets",
            "bridge_underpass_slope_nulled_count": bridge_underpass_slope_nulled_count,
            "osm_incline_override_count": osm_incline_override_count,
            "main_road_proxy": "bus_corridor_way_id" if bus_corridor_way_ids else "none",
            "main_road_edges_count": main_road_edges_count,
            "layers_used": sorted({int(x) for x in layer[kept_eids].tolist()}),
            "files": {
                "nodes": nodes_meta,
                "facilities": fac_meta,
                "edge_chunks": chunk_meta,
                "edge_map_chunks": map_meta,
                **({"bus_seg_map": bus_seg_meta} if bus_seg_meta else {}),
                **({"route_meta": route_meta_file} if route_meta_file else {}),
            },
            "layer_enum": {m.name: int(m.value) for m in EdgeLayer},
        }
        if route_meta_summary is not None:
            manifest["route_meta_summary"] = route_meta_summary
        if preset_summary is not None:
            manifest["flood_40k_closed_way_ids"] = preset_summary

        (staging_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

        backup_dir: Path | None = None
        if out_dir.exists():
            backup_dir = out_dir.parent / f".{out_dir.name}.backup.{staging_dir.name.rsplit('.', 1)[-1]}"
            os.replace(out_dir, backup_dir)
        try:
            os.replace(staging_dir, out_dir)
        except Exception:
            if backup_dir is not None and backup_dir.exists() and not out_dir.exists():
                os.replace(backup_dir, out_dir)
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export <25 MB chunked offline citizen phone pack.")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--presets", type=Path, default=None, help="Optional presets directory for 40k closed way summary.")
    parser.add_argument("--bus-gtfs", type=Path, default=None, help="Optional bus GTFS zip for verified route labels.")
    parser.add_argument("--metro-gtfs", type=Path, default=None, help="Optional metro GTFS zip for verified route labels.")
    parser.add_argument("--max-chunk-bytes", type=int, default=MAX_CHUNK_BYTES)
    parser.add_argument("--uncompressed", action="store_true")
    args = parser.parse_args()
    m = export_phone_pack(
        args.snapshot,
        args.out,
        max_chunk_bytes=args.max_chunk_bytes,
        compress=not args.uncompressed,
        presets_dir=args.presets,
        bus_gtfs=args.bus_gtfs,
        metro_gtfs=args.metro_gtfs,
    )
    print(json.dumps({k: v for k, v in m.items() if k != "flood_40k_closed_way_ids"}, indent=2))
    if "flood_40k_closed_way_ids" in m:
        s = m["flood_40k_closed_way_ids"]
        print(
            json.dumps(
                {
                    "flood_40k_closed_way_ids_summary": {
                        k: v for k, v in s.items() if k != "way_ids"
                    }
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
