"""Live snapshot loader and CSR/metrics/recovery adapter for the Anvexa API."""

from __future__ import annotations

import gzip
import heapq
import json
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h3
import numpy as np
import pandas as pd
from pyproj import Transformer

from anvexa import MIN_W
from anvexa.api.schemas import (
    BridgeItem,
    CalibrationStatus,
    CriticalityItem,
    CrowdingCorridorItem,
    CrowdingLevel,
    FacilityItem,
    FacilityType,
    HexEvalStatus,
    HexZone,
    KPIMetrics,
    PlanComparison,
    SensitivityPoint,
    ShuttlePlacement,
    TransitBusPatternItem,
    TransitStationItem,
    UnreachableFacility,
)
from anvexa.config import AssumptionsConfig, CityProfile
from anvexa.flood.calibrate import _bridge_matches_name
from anvexa.flood.scenarios import build_flood_closure_mask, discharge_to_stage_m, fit_monotone_calibration_curve
from anvexa.graph.csr_engine import GraphBundle, build_view_weights, csr_matrix_view, propagate_bus_closures
from anvexa.graph.multimodal import EdgeFlag, EdgeLayer, ModeView
from anvexa.graph.router import MIN_ROUTE_LIMIT_S, route_reverse_multisource
from anvexa.metrics.accessibility import compute_kpis
from anvexa.metrics.corridor_crowding import compute_network_crowding
from anvexa.metrics.criticality import resolve_bridge_display_name
from anvexa.metrics.crowding import compute_crowding, estimate_corridor_demand
from anvexa.recovery.baselines import (
    evaluate_plan_c_short_turns_and_celf,
    plan_a_do_nothing,
    plan_b_heuristic,
    reconstruct_node_path,
    validate_open_vehicle_path,
)
from anvexa.recovery.celf_optimizer import build_coverage_matrix

_REQUIRED_NPZ_KEYS = (
    "indptr",
    "indices",
    "edge_id_of_csr_pos",
    "rev_indptr",
    "rev_indices",
    "rev_pos_to_edge_id",
    "w_walk",
    "w_vehicle",
    "w_transit",
    "layer",
    "flags",
    "len_m",
    "hand_m",
    "slope_pct",
    "osm_way_id",
    "route_pattern_id",
    "seg_indptr",
    "seg_road_edge_ids",
    "node_xy",
    "node_kind",
)
_VALID_FACILITY_TYPES = {"hospital", "school", "market", "shelter"}
_VALID_BRIDGE_KINDS = {"river_bridge", "dry_flyover", "underpass", "arterial"}
_CROWDING_NAMES: tuple[CrowdingLevel, ...] = ("green", "amber", "red")
CAPACITY_AWARE_NOTE = "Heuristic crowding-relief penalty outside pure (1-1/e) coverage bound."
NON_FINITE_RATIO_SENTINEL = 999.0


def _safe_float(val: float, default: float = 0.0) -> float:
    return float(val) if math.isfinite(val) else default


def _check_weights(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if np.any(np.isnan(out)):
        raise ValueError(f"{name} contains NaN weights; use np.inf for disabled edges")
    finite = np.isfinite(out)
    if np.any(out[finite] < MIN_W):
        raise ValueError(f"{name} contains finite weights < MIN_W ({MIN_W})")
    return out


def _hex_polygon(hex_id: str, lon: float, lat: float) -> list[tuple[float, float]]:
    try:
        ring = [(round(float(lo), 6), round(float(la), 6)) for la, lo in h3.cell_to_boundary(hex_id)]
        if ring:
            ring.append(ring[0])
            return ring
    except Exception:
        pass
    pts: list[tuple[float, float]] = []
    for k in range(6):
        ang = math.radians(60 * k + 30)
        pts.append((round(lon + 0.002 * math.cos(ang), 6), round(lat + 0.002 * math.sin(ang), 6)))
    pts.append(pts[0])
    return pts


def _edge_endpoints(graph: GraphBundle) -> tuple[np.ndarray, np.ndarray]:
    n_edges = graph.n_edges
    edge_u = np.full(n_edges, -1, dtype=np.int32)
    edge_v = np.full(n_edges, -1, dtype=np.int32)
    if n_edges > 0:
        counts = np.diff(graph.indptr)
        rows = np.repeat(np.arange(graph.n_nodes, dtype=np.int32), counts)
        edge_u[graph.edge_id_of_csr_pos] = rows
        edge_v[graph.edge_id_of_csr_pos] = graph.indices
    return edge_u, edge_v


def _transform_nodes_ll(node_xy: np.ndarray, crs_epsg: int | None) -> tuple[np.ndarray, np.ndarray] | None:
    if crs_epsg is None or len(node_xy) == 0:
        return None
    transformer = Transformer.from_crs(int(crs_epsg), "OGC:CRS84", always_xy=True)
    lons, lats = transformer.transform(node_xy[:, 0], node_xy[:, 1])
    return np.asarray(lons, dtype=np.float64), np.asarray(lats, dtype=np.float64)


def _crowding_flag(ratio: float, amber: float, red: float) -> CrowdingLevel:
    if ratio > red:
        return "red"
    if ratio > amber:
        return "amber"
    return "green"


@dataclass
class LiveCityBundle:
    """Typed compiled snapshot bundle bound to CSR routing, metrics, and recovery engines."""

    snapshot_dir: Path
    manifest: dict[str, Any]
    tag_coverage: dict[str, Any]
    wards_geojson: dict[str, Any]
    graph: GraphBundle
    assumptions_hash: str
    data_year: int
    crs_epsg: int | None
    is_synthetic: bool
    node_lon: np.ndarray | None
    node_lat: np.ndarray | None
    hex_ids: list[str]
    hex_wards: list[str]
    hex_pop: np.ndarray
    hex_snap_nodes: np.ndarray
    hex_zones: list[HexZone]
    facilities: list[FacilityItem]
    fac_nodes: np.ndarray
    fac_types: list[str]
    fac_hand_m: np.ndarray
    bridges: list[BridgeItem]
    bridge_edge_ids: dict[str, list[int]]
    way_to_edges: dict[int, list[int]]
    is_underpass_edge: np.ndarray
    is_dry_flyover_edge: np.ndarray
    flood_hand_m: np.ndarray
    curve_discharges: np.ndarray
    curve_stages_m: np.ndarray
    baseline_cache: dict[tuple[str, str, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )
    transit_baseline_cache: dict[tuple[str, str, float], np.ndarray] = field(default_factory=dict)
    wt_baseline_pred_cache: dict[tuple[str, str, float], np.ndarray] = field(default_factory=dict)
    criticality_cache: dict[str, list[CriticalityItem]] = field(default_factory=dict)
    rivers_geojson: dict[str, Any] | None = None
    metro_stations: list[dict[str, Any]] = field(default_factory=list)
    transit_bus_patterns_cache: dict[int, list[TransitBusPatternItem]] = field(default_factory=dict)
    snapshot_manifest_hash: str = ""
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @property
    def snapshot_mode(self) -> str:
        return str(self.manifest.get("mode") or "live")

    def clear_caches(self) -> None:
        with self.lock:
            self.baseline_cache.clear()
            self.transit_baseline_cache.clear()
            self.wt_baseline_pred_cache.clear()
            self.criticality_cache.clear()
            self.transit_bus_patterns_cache.clear()


def _load_calibration_curve(manifest: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    curve = manifest.get("discharge_curve")
    if isinstance(curve, dict) and curve.get("discharges") and curve.get("stages_m"):
        return fit_monotone_calibration_curve(curve["discharges"], curve["stages_m"])
    # ponytail: linear baseline curve matching api/main.py fallback until T14B calibration is stored.
    return fit_monotone_calibration_curve([0.0, 200000.0], [0.0, 23.0])


def load_live_snapshot(
    snapshot_dir: Path,
    assumptions: AssumptionsConfig,
    profile: CityProfile | None = None,
) -> LiveCityBundle:
    """Load compiled snapshot artifacts into a LiveCityBundle backed by GraphBundle CSR."""
    manifest_path = snapshot_dir / "manifest.json"
    npz_path = snapshot_dir / "graph.npz"
    hex_path = snapshot_dir / "hexes.parquet"
    fac_path = snapshot_dir / "facilities.parquet"
    br_path = snapshot_dir / "bridges.parquet"
    for p in (manifest_path, npz_path, hex_path, fac_path, br_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing snapshot artifact: {p}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json must contain a JSON object")

    cov_path = snapshot_dir / "tag_coverage.json"
    tag_coverage = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.is_file() else {}
    wards_path = snapshot_dir / "wards.geojson"
    wards_geojson = json.loads(wards_path.read_text(encoding="utf-8")) if wards_path.is_file() else {}
    rivers_path = snapshot_dir / "rivers.geojson"
    rivers_geojson: dict[str, Any] | None = (
        json.loads(rivers_path.read_text(encoding="utf-8")) if rivers_path.is_file() else None
    )
    metro_path = snapshot_dir / "metro_stations.parquet"
    metro_stations: list[dict[str, Any]] = []
    if metro_path.is_file():
        metro_df = pd.read_parquet(metro_path)
        for row in metro_df.itertuples(index=False):
            sname = str(getattr(row, "station_name", "") or "").strip()
            raw_stop_id = str(getattr(row, "stop_id", "") or "").strip()
            raw_matched_ug = str(getattr(row, "matched_underground_name", "") or "").strip()
            raw_lon = getattr(row, "lon", None)
            raw_lat = getattr(row, "lat", None)
            raw_hand = getattr(row, "hand_m", None)
            raw_ug = getattr(row, "is_underground", False)
            raw_nid = getattr(row, "node_id", None)
            metro_stations.append(
                {
                    "station_name": sname,
                    "stop_id": raw_stop_id,
                    "matched_underground_name": raw_matched_ug,
                    "lon": float(raw_lon) if pd.notna(raw_lon) else float("nan"),
                    "lat": float(raw_lat) if pd.notna(raw_lat) else float("nan"),
                    "hand_m": float(raw_hand) if pd.notna(raw_hand) else float("nan"),
                    "is_underground": bool(raw_ug) if pd.notna(raw_ug) else False,
                    "node_id": int(raw_nid) if pd.notna(raw_nid) else -1,
                }
            )

    with np.load(npz_path, allow_pickle=False) as data:
        missing = [k for k in _REQUIRED_NPZ_KEYS if k not in data.files]
        if missing:
            raise ValueError(f"graph.npz missing required A3 arrays: {missing}")
        indptr = np.asarray(data["indptr"], dtype=np.int32)
        graph = GraphBundle(
            n_nodes=int(len(indptr) - 1),
            indptr=indptr,
            indices=np.asarray(data["indices"], dtype=np.int32),
            edge_id_of_csr_pos=np.asarray(data["edge_id_of_csr_pos"], dtype=np.int32),
            rev_indptr=np.asarray(data["rev_indptr"], dtype=np.int32),
            rev_indices=np.asarray(data["rev_indices"], dtype=np.int32),
            rev_pos_to_edge_id=np.asarray(data["rev_pos_to_edge_id"], dtype=np.int32),
            w_walk=_check_weights(data["w_walk"], "w_walk"),
            w_vehicle=_check_weights(data["w_vehicle"], "w_vehicle"),
            w_transit=_check_weights(data["w_transit"], "w_transit"),
            layer=np.asarray(data["layer"], dtype=np.uint8),
            flags=np.asarray(data["flags"], dtype=np.uint32),
            len_m=np.asarray(data["len_m"], dtype=np.float32),
            hand_m=np.asarray(data["hand_m"], dtype=np.float32),
            slope_pct=np.asarray(data["slope_pct"], dtype=np.float32),
            osm_way_id=np.asarray(data["osm_way_id"], dtype=np.int64),
            route_pattern_id=np.asarray(data["route_pattern_id"], dtype=np.int32),
            seg_indptr=np.asarray(data["seg_indptr"], dtype=np.int32),
            seg_road_edge_ids=np.asarray(data["seg_road_edge_ids"], dtype=np.int32),
            node_xy=np.asarray(data["node_xy"], dtype=np.float64),
            node_kind=np.asarray(data["node_kind"], dtype=np.uint8),
        )

    raw_epsg = manifest.get("crs_epsg")
    crs_epsg = int(raw_epsg) if raw_epsg not in (None, "") else None
    node_ll = _transform_nodes_ll(graph.node_xy, crs_epsg)
    node_lon = node_ll[0] if node_ll is not None else None
    node_lat = node_ll[1] if node_ll is not None else None

    way_to_edges: dict[int, list[int]] = {}
    for eid, wid in enumerate(graph.osm_way_id):
        w = int(wid)
        if w > 0:
            way_to_edges.setdefault(w, []).append(eid)

    curve_d, curve_s = _load_calibration_curve(manifest)

    # Hexes table
    hex_df = pd.read_parquet(hex_path)
    if "hex_idx" in hex_df.columns and len(hex_df) > 0:
        hex_df = hex_df.sort_values("hex_idx").reset_index(drop=True)
    hex_ids: list[str] = []
    hex_wards: list[str] = []
    hex_pop_list: list[float] = []
    hex_snap_list: list[int] = []
    hex_zones: list[HexZone] = []
    mid_lat = float(hex_df["lat"].median()) if (len(hex_df) > 0 and "lat" in hex_df.columns) else 0.0
    cos_mid = max(0.1, math.cos(math.radians(mid_lat)))

    # Collect named ward centroids/points for nearest-ward fallback (eliminates "Unassigned").
    named_ward_pts: list[tuple[float, float, str]] = []
    for row in hex_df.itertuples(index=False):
        wname = str(getattr(row, "ward_name", "") or "").strip()
        wid_str = str(getattr(row, "ward_id", "") or "").strip()
        if wname and wname.lower() != "unassigned":
            named_ward_pts.append((float(row.lon), float(row.lat), wname))
        elif wid_str and wid_str.lower() != "unassigned":
            named_ward_pts.append((float(row.lon), float(row.lat), wid_str))

    def _nearest_ward_label(lon: float, lat: float) -> str:
        if named_ward_pts:
            best_name = min(
                named_ward_pts,
                key=lambda pt: ((pt[0] - lon) * cos_mid) ** 2 + (pt[1] - lat) ** 2,
            )[2]
            return f"Near {best_name}"
        return f"Corridor near {lon:.4f},{lat:.4f}"

    def _nearest_ward_area(lon: float, lat: float) -> str:
        if named_ward_pts:
            return min(
                named_ward_pts,
                key=lambda pt: ((pt[0] - lon) * cos_mid) ** 2 + (pt[1] - lat) ** 2,
            )[2]
        return f"{lon:.4f},{lat:.4f}"

    for row in hex_df.itertuples(index=False):
        hid = str(row.hex_id)
        lon = float(row.lon)
        lat = float(row.lat)
        pop = max(0.0, float(row.pop))
        snap = int(row.snap_node_id) if pd.notna(row.snap_node_id) else -1
        if not (0 <= snap < graph.n_nodes):
            snap = -1
        wname = str(getattr(row, "ward_name", "") or "").strip()
        wid_str = str(getattr(row, "ward_id", "") or "").strip()
        raw_ward = wname or wid_str
        ward = (
            raw_ward
            if (raw_ward and raw_ward.lower() != "unassigned")
            else _nearest_ward_label(lon, lat)
        )
        elev_rank = 1
        if snap >= 0:
            s_pos, e_pos = int(graph.indptr[snap]), int(graph.indptr[snap + 1])
            if s_pos < e_pos:
                eids = graph.edge_id_of_csr_pos[s_pos:e_pos]
                hs = graph.hand_m[eids]
                fin = hs[np.isfinite(hs)]
                if fin.size > 0 and float(np.min(fin)) <= 3.0:
                    elev_rank = 0
        hex_ids.append(hid)
        hex_wards.append(ward)
        hex_pop_list.append(pop)
        hex_snap_list.append(snap)
        hex_zones.append(
            HexZone(
                hex_id=hid,
                ward=ward,
                population=round(pop, 2),
                center=(round(lon, 6), round(lat, 6)),
                polygon=_hex_polygon(hid, lon, lat),
                side="north" if lat >= mid_lat else "south",
                elevation_rank=elev_rank,
            )
        )

    # Facilities table
    fac_df = pd.read_parquet(fac_path)
    facilities: list[FacilityItem] = []
    fac_nodes_list: list[int] = []
    fac_types: list[str] = []
    fac_hand_list: list[float] = []
    for row in fac_df.itertuples(index=False):
        ftype_raw = str(row.type).strip().lower()
        ftype = "hospital" if ftype_raw == "clinic" else ftype_raw
        if ftype not in _VALID_FACILITY_TYPES:
            continue
        nid = int(row.node_id) if pd.notna(row.node_id) else -1
        if not (0 <= nid < graph.n_nodes):
            continue
        fid = str(row.facility_id)
        fname = str(getattr(row, "name", "") or "").strip() or fid
        hand = float(row.hand_m) if pd.notna(row.hand_m) else float("nan")
        facilities.append(
            FacilityItem(
                id=fid,
                name=fname,
                type=ftype,  # type: ignore[arg-type]
                lon=round(float(row.lon), 6),
                lat=round(float(row.lat), 6),
                open=True,
                crowding_ratio=0.0,
                crowding_level="green",
                well_lit_access=True,
                step_free_access=True,
            )
        )
        fac_nodes_list.append(nid)
        fac_types.append(ftype)
        fac_hand_list.append(hand)

    # Bridges table grouped by osm_way_id (when > 0) so bidirectional/walk edges close together
    br_df = pd.read_parquet(br_path)
    threshold_items = (
        [(t.name.strip().lower(), int(t.discharge_cusecs)) for t in profile.asset_thresholds if t.name.strip()]
        if profile is not None
        else []
    )
    threshold_by_name = dict(threshold_items)

    def _match_threshold(name: str, kind: str) -> int | None:
        low = name.strip().lower()
        if low in threshold_by_name:
            return threshold_by_name[low]
        if kind != "dry_flyover" and low and not low.startswith(("way:", "edge:")):
            for tname, tval in threshold_items:
                if _bridge_matches_name(tname, low):
                    return tval
        return None
    edge_u, edge_v = _edge_endpoints(graph)
    grouped: dict[str, dict[str, Any]] = {}
    for row in br_df.itertuples(index=False):
        eid = int(row.edge_id)
        if not (0 <= eid < graph.n_edges):
            continue
        wid = int(row.osm_way_id) if pd.notna(row.osm_way_id) else -1
        bid = f"way:{wid}" if wid > 0 else f"edge:{eid}"
        cls_raw = str(getattr(row, "cls", "arterial") or "arterial").strip().lower()
        bkind = cls_raw if cls_raw in _VALID_BRIDGE_KINDS else "arterial"
        bname = str(getattr(row, "name", "") or "").strip() or bid
        hand = float(row.hand_m) if pd.notna(row.hand_m) else float("nan")
        entry = grouped.get(bid)
        if entry is None:
            eids = list(way_to_edges.get(wid, [eid])) if wid > 0 else [eid]
            if eid not in eids:
                eids.append(eid)
            grouped[bid] = {
                "id": bid,
                "name": bname,
                "kind": bkind,
                "lons": [float(row.lon)],
                "lats": [float(row.lat)],
                "hands": [hand] if math.isfinite(hand) else [],
                "edge_ids": sorted(set(eids)),
                "sample_eid": eid,
            }
        else:
            entry["lons"].append(float(row.lon))
            entry["lats"].append(float(row.lat))
            if math.isfinite(hand):
                entry["hands"].append(hand)

    bridges: list[BridgeItem] = []
    bridge_edge_ids: dict[str, list[int]] = {}
    for bid in sorted(grouped.keys()):
        g = grouped[bid]
        lon = round(sum(g["lons"]) / len(g["lons"]), 6)
        lat = round(sum(g["lats"]) / len(g["lats"]), 6)
        thr = _match_threshold(g["name"], g["kind"])
        if thr is None:
            if g["kind"] != "dry_flyover" and g["hands"]:
                min_h = max(0.0, min(g["hands"]))
                thr = int(round(float(np.interp(min_h, curve_s, curve_d))))
            else:
                thr = 99999
        seid = g["sample_eid"]
        coords = [(lon, lat), (lon, lat)]
        if node_lon is not None and node_lat is not None and edge_u[seid] >= 0 and edge_v[seid] >= 0:
            u, v = int(edge_u[seid]), int(edge_v[seid])
            coords = [
                (round(float(node_lon[u]), 6), round(float(node_lat[u]), 6)),
                (round(float(node_lon[v]), 6), round(float(node_lat[v]), 6)),
            ]
        raw_bname = str(g["name"] or "").strip()
        display_name = resolve_bridge_display_name(
            raw_bname,
            nearby_road_name=None,
            ward_or_area=_nearest_ward_area(lon, lat),
        )
        bridges.append(
            BridgeItem(
                id=bid,
                name=display_name,
                kind=g["kind"],
                lon=lon,
                lat=lat,
                discharge_threshold=thr,
                baseline_cut_off_pct=0.0,
                coordinates=coords,
            )
        )
        bridge_edge_ids[bid] = g["edge_ids"]

    snapshot_manifest_hash = str(manifest.get("assumptions_hash") or "")
    assumptions_hash = assumptions.config_hash()
    default_year = profile.population_year if profile is not None else 2020
    data_year = int(manifest.get("data_year", default_year))
    is_synthetic = bool(manifest.get("is_synthetic", False))

    is_underpass_edge = (graph.flags & np.uint32(EdgeFlag.UNDERPASS)) != 0
    is_dry_flyover_edge = (graph.flags & np.uint32(EdgeFlag.DRY_FLYOVER)) != 0
    # Elevated dry flyovers do not flood on river stage alone; manual closures still block them.
    flood_hand_m = np.where(is_dry_flyover_edge, np.nan, graph.hand_m).astype(np.float32, copy=False)

    return LiveCityBundle(
        snapshot_dir=snapshot_dir,
        manifest=manifest,
        tag_coverage=tag_coverage,
        wards_geojson=wards_geojson,
        graph=graph,
        assumptions_hash=assumptions_hash,
        data_year=data_year,
        crs_epsg=crs_epsg,
        is_synthetic=is_synthetic,
        node_lon=node_lon,
        node_lat=node_lat,
        hex_ids=hex_ids,
        hex_wards=hex_wards,
        hex_pop=np.asarray(hex_pop_list, dtype=np.float64),
        hex_snap_nodes=np.asarray(hex_snap_list, dtype=np.int32),
        hex_zones=hex_zones,
        facilities=facilities,
        fac_nodes=np.asarray(fac_nodes_list, dtype=np.int32),
        fac_types=fac_types,
        fac_hand_m=np.asarray(fac_hand_list, dtype=np.float32),
        bridges=bridges,
        bridge_edge_ids=bridge_edge_ids,
        way_to_edges=way_to_edges,
        is_underpass_edge=is_underpass_edge,
        is_dry_flyover_edge=is_dry_flyover_edge,
        flood_hand_m=flood_hand_m,
        curve_discharges=curve_d,
        curve_stages_m=curve_s,
        rivers_geojson=rivers_geojson,
        metro_stations=metro_stations,
        snapshot_manifest_hash=snapshot_manifest_hash,
    )


def resolve_live_discharge_stage(
    live: LiveCityBundle,
    discharge: int | None,
    stage: float | None,
) -> tuple[int, float]:
    if discharge is not None:
        d = int(discharge)
        s = float(stage) if stage is not None else round(
            discharge_to_stage_m(float(d), live.curve_discharges, live.curve_stages_m), 3
        )
        return d, s
    if stage is not None:
        s = float(stage)
        d = int(round(float(np.interp(max(0.0, s), live.curve_stages_m, live.curve_discharges))))
        return d, s
    return 0, 0.0


def _resolve_manual_edges(
    live: LiveCityBundle,
    blocked_bridge_ids: list[str],
    blocked_edge_ids: list[str],
    *,
    blocked_route_pattern_ids: list[str] | None = None,
) -> list[int]:
    out: set[int] = set()
    pids: set[int] = set()
    n_edges = live.graph.n_edges
    for bid in blocked_bridge_ids:
        if bid in live.bridge_edge_ids:
            out.update(live.bridge_edge_ids[bid])
        elif bid.startswith("way:") and bid[4:].isdigit():
            out.update(live.way_to_edges.get(int(bid[4:]), ()))
        elif bid.startswith("pattern:") and bid[8:].isdigit():
            pids.add(int(bid[8:]))
        elif bid.startswith("edge:") and bid[5:].isdigit():
            eid = int(bid[5:])
            if 0 <= eid < n_edges:
                out.add(eid)
    for raw in blocked_edge_ids:
        raw_s = str(raw)
        if raw_s in live.bridge_edge_ids:
            out.update(live.bridge_edge_ids[raw_s])
            continue
        norm = raw_s.removeprefix("edge:")
        if norm.isdigit():
            eid = int(norm)
            if 0 <= eid < n_edges:
                out.add(eid)
    for raw_pat in blocked_route_pattern_ids or ():
        norm_p = str(raw_pat).strip().removeprefix("pattern:")
        if norm_p.isdigit():
            pids.add(int(norm_p))
    if pids:
        out.update(int(x) for x in np.flatnonzero(np.isin(live.graph.route_pattern_id, sorted(pids))).tolist())
    return sorted(out)


def _route_live_views(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    fac_nodes: np.ndarray,
    disabled_edges: np.ndarray | None,
    *,
    limit_s: float,
    step_free: bool,
    safety_mode: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (best_dist, nearest_fac_source_node, vehicle_dist) over all 3 views."""
    best_dist, best_src, veh_dist, _wt_dist, _wt_pred = _route_live_views_with_wt(
        live,
        assumptions,
        fac_nodes,
        disabled_edges,
        limit_s=limit_s,
        step_free=step_free,
        safety_mode=safety_mode,
    )
    return best_dist, best_src, veh_dist


def _route_live_views_with_wt(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    fac_nodes: np.ndarray,
    disabled_edges: np.ndarray | None,
    *,
    limit_s: float,
    step_free: bool,
    safety_mode: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (best_dist, nearest_fac_source_node, vehicle_dist, wt_dist, wt_pred) over all 3 views."""
    eff_limit = float(max(limit_s, MIN_ROUTE_LIMIT_S))
    best_dist = np.full(live.graph.n_nodes, np.inf, dtype=np.float64)
    best_src = np.full(live.graph.n_nodes, -1, dtype=np.int32)
    veh_dist = np.full(live.graph.n_nodes, np.inf, dtype=np.float64)
    wt_dist = np.full(live.graph.n_nodes, np.inf, dtype=np.float64)
    wt_pred = np.full(live.graph.n_nodes, -9999, dtype=np.int32)
    if fac_nodes.size == 0:
        return best_dist, best_src, veh_dist, wt_dist, wt_pred

    for view in (ModeView.VEHICLE, ModeView.WALK_TRANSIT, ModeView.WALK):
        rw = build_view_weights(
            live.graph,
            view,
            disabled_edges=disabled_edges,
            reverse=True,
            step_free=step_free,
            slope_cap_pct=float(assumptions.slope_cap_pct.value),
            safety_mode=safety_mode,
            safety_lit_factor=float(assumptions.safety_lit_factor.value),
            safety_unknown_factor=float(assumptions.safety_unknown_factor.value),
            safety_unlit_factor=float(assumptions.safety_unlit_factor.value),
            steps_multiplier=float(assumptions.steps_multiplier.value),
        )
        res = route_reverse_multisource(
            live.graph,
            fac_nodes,
            rw,
            limit_s=eff_limit,
            return_predecessors=True,
        )
        if view is ModeView.VEHICLE:
            veh_dist = res.dist
        elif view is ModeView.WALK_TRANSIT:
            wt_dist = res.dist
            if res.predecessors is not None:
                wt_pred = res.predecessors
        better = res.dist < best_dist
        best_dist[better] = res.dist[better]
        if res.sources is not None:
            best_src[better] = res.sources[better]
    return best_dist, best_src, veh_dist, wt_dist, wt_pred


def _facility_pool(live: LiveCityBundle, facility_type: str) -> tuple[list[int], np.ndarray, dict[int, FacilityItem]]:
    indices = [
        i for i, ft in enumerate(live.fac_types)
        if facility_type == "all" or ft == facility_type
    ]
    nodes = live.fac_nodes[indices] if indices else np.empty(0, dtype=np.int32)
    node_to_fac: dict[int, FacilityItem] = {}
    for i in indices:
        node_to_fac.setdefault(int(live.fac_nodes[i]), live.facilities[i])
    return indices, nodes, node_to_fac


def _facility_closure_reason(
    live: LiveCityBundle,
    fi: int,
    stage_m: float,
    disabled: np.ndarray,
) -> str | None:
    fhand = float(live.fac_hand_m[fi])
    nid = int(live.fac_nodes[fi])
    if stage_m > 0.0 and math.isfinite(fhand) and fhand <= stage_m:
        return f"Facility elevation (HAND {fhand:.2f} m) <= stage {stage_m:.2f} m"
    s_pos, e_pos = int(live.graph.rev_indptr[nid]), int(live.graph.rev_indptr[nid + 1])
    if s_pos < e_pos and bool(np.all(disabled[live.graph.rev_pos_to_edge_id[s_pos:e_pos]])):
        return "All incoming graph edges disabled under scenario"
    return None


def compute_open_facilities(
    live: LiveCityBundle,
    stage_m: float,
    blocked_bridge_ids: list[str],
    blocked_edge_ids: list[str],
    *,
    blocked_route_pattern_ids: list[str] | None = None,
    blocked_station_ids: list[str] | None = None,
    override_open_bridge_ids: list[str] | None = None,
) -> list[FacilityItem]:
    """Return facilities not flooded or graph-isolated under a published closure set."""
    manual_edges = _resolve_manual_edges(
        live,
        blocked_bridge_ids,
        blocked_edge_ids,
        blocked_route_pattern_ids=blocked_route_pattern_ids,
    )
    disabled = build_flood_closure_mask(
        n_edges=live.graph.n_edges,
        edge_hand_m=live.flood_hand_m,
        stage_m=stage_m,
        manual_closed_edges=manual_edges,
        is_underpass=live.is_underpass_edge,
    )
    if override_open_bridge_ids:
        open_edges = _resolve_manual_edges(live, override_open_bridge_ids, [])
        if open_edges:
            disabled[open_edges] = False
    # T14: Disable Metro boarding/alighting/ride edges at flooded underground Metro portals (keep surface buses).
    _disable_closed_underground_metro_edges(live, disabled, stage_m)
    _disable_blocked_metro_station_edges(live, disabled, blocked_station_ids)
    return [
        fac
        for fi, fac in enumerate(live.facilities)
        if _facility_closure_reason(live, fi, stage_m, disabled) is None
    ]


def _sample_hex_array(node_arr: np.ndarray, snap_nodes: np.ndarray, fill: float | int = np.inf) -> np.ndarray:
    out = np.full(len(snap_nodes), fill, dtype=node_arr.dtype)
    valid = snap_nodes >= 0
    out[valid] = node_arr[snap_nodes[valid]]
    return out


def _effective_type_limit_s(
    assumptions: AssumptionsConfig,
    facility_type: str,
    limit_s: int,
    connect_limit_override: int | None = None,
) -> float:
    if connect_limit_override is not None:
        return float(connect_limit_override)
    conn_cfg = getattr(assumptions, "connect_limit_s", None)
    if conn_cfg is not None and hasattr(conn_cfg, facility_type):
        base_lim = int(getattr(conn_cfg, facility_type))
    else:
        limit_cfg = getattr(assumptions, f"{facility_type}_limit_s", assumptions.hospital_limit_s)
        base_lim = int(limit_cfg.value)
    return float(min(int(limit_s), base_lim))


def _effective_search_limit_s(
    assumptions: AssumptionsConfig,
    *,
    connect_limit_s: float,
    limit_s: int,
    search_limit_override: int | None = None,
) -> float:
    if search_limit_override is not None:
        raw = float(search_limit_override)
    else:
        raw = float(assumptions.search_limit_s.value)
    return float(max(raw, connect_limit_s, float(limit_s), MIN_ROUTE_LIMIT_S))


def _count_isolated_neighbourhoods(cut_off_hex_ids: list[str]) -> int:
    """Count connected components of cut-off hexes using H3 k-ring(1) adjacency."""
    if not cut_off_hex_ids:
        return 0
    remaining = set(cut_off_hex_ids)
    components = 0
    while remaining:
        start = remaining.pop()
        components += 1
        stack = [start]
        while stack:
            cur = stack.pop()
            try:
                neighbors = h3.grid_disk(cur, 1)
            except Exception:
                continue
            for nb in neighbors:
                if nb in remaining:
                    remaining.remove(nb)
                    stack.append(nb)
    return components


def closed_underground_metro_stations(live: LiveCityBundle, stage_m: float) -> list[str]:
    """Return sorted names of underground metro stations with HAND <= stage_m."""
    if stage_m <= 0.0 or not live.metro_stations:
        return []
    closed: set[str] = set()
    for st in live.metro_stations:
        if not bool(st.get("is_underground", False)):
            continue
        hand = float(st.get("hand_m", float("nan")))
        if math.isfinite(hand) and hand <= stage_m:
            name = str(st.get("station_name", "")).strip()
            if name:
                closed.add(name)
    return sorted(closed)


def _node_has_metro_ride(g: GraphBundle, node_id: int) -> bool:
    s0, s1 = int(g.indptr[node_id]), int(g.indptr[node_id + 1])
    if s1 > s0 and np.any(g.layer[g.edge_id_of_csr_pos[s0:s1]] == EdgeLayer.METRO_RIDE):
        return True
    r0, r1 = int(g.rev_indptr[node_id]), int(g.rev_indptr[node_id + 1])
    if r1 > r0 and np.any(g.layer[g.rev_pos_to_edge_id[r0:r1]] == EdgeLayer.METRO_RIDE):
        return True
    return False


def _disable_metro_edges_for_nodes(g: GraphBundle, disabled: np.ndarray, node_ids: set[int]) -> None:
    """Disable METRO_RIDE and Metro-only BOARD/ALIGHT edges touching ``node_ids``.

    Never disables surface BUS_RIDE or road edges sharing the same street node.
    """
    for nid in node_ids:
        if not (0 <= nid < g.n_nodes):
            continue
        for pos in range(int(g.indptr[nid]), int(g.indptr[nid + 1])):
            eid = int(g.edge_id_of_csr_pos[pos])
            lyr = int(g.layer[eid])
            if lyr == EdgeLayer.METRO_RIDE:
                disabled[eid] = True
            elif lyr == EdgeLayer.BOARD and _node_has_metro_ride(g, int(g.indices[pos])):
                disabled[eid] = True
        for pos in range(int(g.rev_indptr[nid]), int(g.rev_indptr[nid + 1])):
            eid = int(g.rev_pos_to_edge_id[pos])
            lyr = int(g.layer[eid])
            if lyr == EdgeLayer.METRO_RIDE:
                disabled[eid] = True
            elif lyr == EdgeLayer.ALIGHT and _node_has_metro_ride(g, int(g.rev_indices[pos])):
                disabled[eid] = True


def _disable_closed_underground_metro_edges(
    live: LiveCityBundle,
    disabled: np.ndarray,
    stage_m: float,
) -> list[str]:
    """Disable METRO_RIDE and Metro-only BOARD/ALIGHT edges at flooded underground portals.

    Does NOT disable surface BUS_RIDE boarding/alighting sharing the same street node.
    """
    closed_ug_metro = closed_underground_metro_stations(live, stage_m)
    if not closed_ug_metro or not live.metro_stations:
        return closed_ug_metro
    closed_set = set(closed_ug_metro)
    seen_nodes: set[int] = set()
    for st in live.metro_stations:
        if not bool(st.get("is_underground", False)):
            continue
        if str(st.get("station_name", "")).strip() not in closed_set:
            continue
        nid = int(st.get("node_id", -1))
        if 0 <= nid < live.graph.n_nodes:
            seen_nodes.add(nid)
    _disable_metro_edges_for_nodes(live.graph, disabled, seen_nodes)
    return closed_ug_metro


def _disable_blocked_metro_station_edges(
    live: LiveCityBundle,
    disabled: np.ndarray,
    blocked_station_ids: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Disable Metro-only edges for explicitly requested station IDs/names.

    Returns ``(matched_station_names, matched_underground_station_names)``.
    Surface bus and road edges sharing the station street node stay open.
    """
    if not blocked_station_ids or not live.metro_stations:
        return [], []
    wanted = {str(s).strip().lower() for s in blocked_station_ids if str(s).strip()}
    if not wanted:
        return [], []
    matched_names: set[str] = set()
    matched_ug: set[str] = set()
    node_ids: set[int] = set()
    for st in live.metro_stations:
        sname = str(st.get("station_name", "")).strip()
        stop_id = str(st.get("stop_id", "")).strip()
        matched_ug_name = str(st.get("matched_underground_name", "")).strip()
        nid = int(st.get("node_id", -1))
        keys = {sname.lower(), stop_id.lower(), matched_ug_name.lower(), str(nid)}
        keys.discard("")
        if wanted & keys:
            if 0 <= nid < live.graph.n_nodes:
                node_ids.add(nid)
            label = sname or matched_ug_name or stop_id or str(nid)
            matched_names.add(label)
            if bool(st.get("is_underground", False)):
                matched_ug.add(label)
    if node_ids:
        _disable_metro_edges_for_nodes(live.graph, disabled, node_ids)
    return sorted(matched_names), sorted(matched_ug)


def compute_all_three_metrics(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    stage_m: float,
    blocked_bridge_ids: list[str],
    blocked_edge_ids: list[str],
    limit_s: int,
    *,
    assumptions_hash: str | None = None,
    disabled_override: np.ndarray | None = None,
    blocked_route_pattern_ids: list[str] | None = None,
    blocked_station_ids: list[str] | None = None,
    well_lit_safe: bool = False,
    step_free: bool = False,
    search_limit_override: int | None = None,
    connect_limit_override: int | None = None,
    precomputed_by_type: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute (base_pct, scen_pct, loss_pp, share_of_base_connected) for hospital ∩ school ∩ market.

    Returns ``(None, None, None, None)`` if any of the 3 essential facility types is absent.
    """
    total_pop = float(np.sum(live.hex_pop))
    if total_pop <= 0.0 or not live.hex_ids:
        return None, None, None, None

    pools: dict[str, np.ndarray] = {}
    for ft in ("hospital", "school", "market"):
        _fi, fn, _n2f = _facility_pool(live, ft)
        if fn.size == 0:
            return None, None, None, None
        pools[ft] = fn

    if disabled_override is not None:
        disabled = disabled_override
    else:
        manual_edges = _resolve_manual_edges(
            live,
            blocked_bridge_ids,
            blocked_edge_ids,
            blocked_route_pattern_ids=blocked_route_pattern_ids,
        )
        disabled = build_flood_closure_mask(
            n_edges=live.graph.n_edges,
            edge_hand_m=live.flood_hand_m,
            stage_m=stage_m,
            manual_closed_edges=manual_edges,
            is_underpass=live.is_underpass_edge,
        )
        _disable_closed_underground_metro_edges(live, disabled, stage_m)
        _disable_blocked_metro_station_edges(live, disabled, blocked_station_ids)

    has_closure = bool(np.any(disabled))
    eff_hash = assumptions_hash or assumptions.config_hash()

    base_all_three = np.ones(len(live.hex_ids), dtype=bool)
    scen_all_three = np.ones(len(live.hex_ids), dtype=bool)
    for ft in ("hospital", "school", "market"):
        pre_pair = precomputed_by_type.get(ft) if precomputed_by_type else None
        type_limit_s = _effective_type_limit_s(
            assumptions, ft, limit_s, connect_limit_override=connect_limit_override
        )
        if pre_pair is not None:
            base_node_dist, scen_node_dist = pre_pair
            base_hex = _sample_hex_array(base_node_dist, live.hex_snap_nodes, fill=np.inf)
            base_all_three &= np.isfinite(base_hex) & (base_hex <= type_limit_s)
            scen_hex = _sample_hex_array(scen_node_dist, live.hex_snap_nodes, fill=np.inf)
            scen_all_three &= np.isfinite(scen_hex) & (scen_hex <= type_limit_s)
            continue

        fac_nodes = pools[ft]
        route_limit_s = _effective_search_limit_s(
            assumptions,
            connect_limit_s=type_limit_s,
            limit_s=limit_s,
            search_limit_override=search_limit_override,
        )
        cache_key = (ft, eff_hash, route_limit_s)
        with live.lock:
            cached_base = live.baseline_cache.get(cache_key)
        if cached_base is None:
            b_dist, b_src, b_veh, b_wt, b_wt_pred = _route_live_views_with_wt(
                live,
                assumptions,
                fac_nodes,
                disabled_edges=None,
                limit_s=route_limit_s,
                step_free=False,
                safety_mode=False,
            )
            cached_base = (b_dist, b_src, b_veh)
            with live.lock:
                live.baseline_cache[cache_key] = cached_base
                live.transit_baseline_cache[cache_key] = b_wt
                live.wt_baseline_pred_cache[cache_key] = b_wt_pred
        base_node_dist = cached_base[0]
        base_hex = _sample_hex_array(base_node_dist, live.hex_snap_nodes, fill=np.inf)
        base_all_three &= np.isfinite(base_hex) & (base_hex <= type_limit_s)

        if has_closure or well_lit_safe or step_free:
            scen_node_dist, _src, _veh = _route_live_views(
                live,
                assumptions,
                fac_nodes,
                disabled_edges=disabled if has_closure else None,
                limit_s=route_limit_s,
                step_free=step_free,
                safety_mode=well_lit_safe,
            )
            scen_hex = _sample_hex_array(scen_node_dist, live.hex_snap_nodes, fill=np.inf)
        else:
            scen_hex = base_hex
        scen_all_three &= np.isfinite(scen_hex) & (scen_hex <= type_limit_s)

    base_pop = float(np.sum(live.hex_pop[base_all_three]))
    scen_pop = float(np.sum(live.hex_pop[scen_all_three]))
    base_pct = round(base_pop / total_pop * 100.0, 2)
    scen_pct = round(scen_pop / total_pop * 100.0, 2)
    loss_pp = round(max(0.0, base_pct - scen_pct) if scen_pop <= base_pop else (base_pct - scen_pct), 2)
    share_of_base = round(((base_pop - scen_pop) / base_pop * 100.0) if base_pop > 0.0 else 0.0, 2)
    return base_pct, scen_pct, loss_pp, share_of_base


def compute_all_three_pct(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    stage_m: float,
    blocked_bridge_ids: list[str],
    blocked_edge_ids: list[str],
    limit_s: int,
    *,
    assumptions_hash: str | None = None,
    disabled_override: np.ndarray | None = None,
    well_lit_safe: bool = False,
    step_free: bool = False,
) -> float:
    """Compute % of hex population connected to hospital AND school AND market simultaneously."""
    _base_pct, scen_pct, _loss_pp, _share = compute_all_three_metrics(
        live,
        assumptions,
        stage_m,
        blocked_bridge_ids,
        blocked_edge_ids,
        limit_s,
        assumptions_hash=assumptions_hash,
        disabled_override=disabled_override,
        well_lit_safe=well_lit_safe,
        step_free=step_free,
    )
    return float(scen_pct) if scen_pct is not None else 0.0


def _route_walk_transit_only(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    fac_nodes: np.ndarray,
    disabled_edges: np.ndarray | None,
    *,
    limit_s: float,
    step_free: bool,
    safety_mode: bool,
) -> np.ndarray:
    eff_limit = float(max(limit_s, MIN_ROUTE_LIMIT_S))
    if fac_nodes.size == 0:
        return np.full(live.graph.n_nodes, np.inf, dtype=np.float64)
    rw = build_view_weights(
        live.graph,
        ModeView.WALK_TRANSIT,
        disabled_edges=disabled_edges,
        reverse=True,
        step_free=step_free,
        slope_cap_pct=float(assumptions.slope_cap_pct.value),
        safety_mode=safety_mode,
        safety_lit_factor=float(assumptions.safety_lit_factor.value),
        safety_unknown_factor=float(assumptions.safety_unknown_factor.value),
        safety_unlit_factor=float(assumptions.safety_unlit_factor.value),
        steps_multiplier=float(assumptions.steps_multiplier.value),
    )
    res = route_reverse_multisource(
        live.graph,
        fac_nodes,
        rw,
        limit_s=eff_limit,
        return_predecessors=False,
    )
    return res.dist


def _compute_crowding_summary_full(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    base_wt_pred: np.ndarray,
    scen_wt_pred: np.ndarray,
    disabled_edges: np.ndarray | None,
    *,
    background_occupancy_override: float | None = None,
    step_free: bool = False,
    safety_mode: bool = False,
    top_n: int = 20,
    already_propagated: bool = False,
) -> tuple[
    list[CrowdingCorridorItem],
    int,
    int,
    float,
    CalibrationStatus,
    dict[int, float],
    dict[str, CrowdingLevel],
]:
    """Compute Track 3 link-load crowding summary plus full pattern ratio and status maps."""
    if live.graph.n_edges == 0 or live.graph.n_nodes == 0:
        return [], 0, 0, 0.0, "uncalibrated", {}, {}
    has_ride = bool(
        np.any((live.graph.layer == int(EdgeLayer.BUS_RIDE)) | (live.graph.layer == int(EdgeLayer.METRO_RIDE)))
    )
    if not has_ride:
        return [], 0, 0, 0.0, "uncalibrated", {}, {}

    if disabled_edges is not None and bool(np.any(disabled_edges)):
        eff_disabled = disabled_edges if already_propagated else propagate_bus_closures(live.graph, disabled_edges)
    else:
        eff_disabled = None
    base_w_fwd = build_view_weights(
        live.graph,
        ModeView.WALK_TRANSIT,
        disabled_edges=None,
        reverse=False,
        step_free=False,
        slope_cap_pct=float(assumptions.slope_cap_pct.value),
        safety_mode=False,
        safety_lit_factor=float(assumptions.safety_lit_factor.value),
        safety_unknown_factor=float(assumptions.safety_unknown_factor.value),
        safety_unlit_factor=float(assumptions.safety_unlit_factor.value),
        steps_multiplier=float(assumptions.steps_multiplier.value),
    )
    if eff_disabled is not None or step_free or safety_mode:
        scen_w_fwd = build_view_weights(
            live.graph,
            ModeView.WALK_TRANSIT,
            disabled_edges=eff_disabled,
            reverse=False,
            step_free=step_free,
            slope_cap_pct=float(assumptions.slope_cap_pct.value),
            safety_mode=safety_mode,
            safety_lit_factor=float(assumptions.safety_lit_factor.value),
            safety_unknown_factor=float(assumptions.safety_unknown_factor.value),
            safety_unlit_factor=float(assumptions.safety_unlit_factor.value),
            steps_multiplier=float(assumptions.steps_multiplier.value),
        )
    else:
        scen_w_fwd = base_w_fwd

    bg_occ = (
        float(background_occupancy_override)
        if background_occupancy_override is not None
        else float(assumptions.background_occupancy.value)
    )
    trip_rate = float(assumptions.essential_trip_rate.value)
    transit_share = float(assumptions.share_using_transit.value)
    origin_demand = live.hex_pop * trip_rate * transit_share

    cr = compute_network_crowding(
        live.graph,
        base_wt_pred,
        scen_wt_pred,
        live.hex_snap_nodes,
        origin_demand,
        base_weights_fwd=base_w_fwd,
        scen_weights_fwd=scen_w_fwd,
        background_occupancy=bg_occ,
        crowding_pctile=float(assumptions.crowding_pctile.value),
        amber_threshold=float(assumptions.crowding_amber.value),
        red_threshold=float(assumptions.crowding_red.value),
        bus_vehicle_capacity=float(assumptions.bus_vehicle_capacity.value),
        metro_vehicle_capacity=float(assumptions.metro_vehicle_capacity.value),
        sourced_peak_hr_ridership=None,
    )

    pattern_ratios: dict[int, float] = {}
    crowding_by_pattern: dict[str, CrowdingLevel] = {}
    for row in cr.patterns:
        pid = int(row.route_pattern_id)
        if math.isfinite(float(row.scen_ratio)):
            pattern_ratios[pid] = float(row.scen_ratio)
        else:
            pattern_ratios[pid] = NON_FINITE_RATIO_SENTINEL
        if (
            row.base_max_segment_load > 0.0
            or row.scen_max_segment_load > 0.0
            or row.scen_status in ("amber", "red")
        ):
            crowding_by_pattern[str(pid)] = row.scen_status

    edge_u, edge_v = _edge_endpoints(live.graph)
    ordered = sorted(
        cr.patterns,
        key=lambda r: (
            0 if (r.base_max_segment_load > 0.0 or r.scen_max_segment_load > 0.0) else 1,
            0 if r.scen_status == "red" else (1 if r.scen_status == "amber" else 2),
            -abs(r.delta_segment_load),
            -r.scen_ratio,
            r.route_pattern_id,
        ),
    )
    bus_cap = float(assumptions.bus_vehicle_capacity.value)
    metro_cap = float(assumptions.metro_vehicle_capacity.value)
    corridors: list[CrowdingCorridorItem] = []
    for row in ordered[:top_n]:
        coords: list[tuple[float, float]] = []
        beid = int(row.busiest_scen_edge_id)
        if (
            0 <= beid < live.graph.n_edges
            and live.node_lon is not None
            and live.node_lat is not None
            and edge_u[beid] >= 0
            and edge_v[beid] >= 0
        ):
            u, v = int(edge_u[beid]), int(edge_v[beid])
            coords = [
                (round(float(live.node_lon[u]), 6), round(float(live.node_lat[u]), 6)),
                (round(float(live.node_lon[v]), 6), round(float(live.node_lat[v]), 6)),
            ]
        corridors.append(
            CrowdingCorridorItem(
                pattern_id=f"pattern:{row.route_pattern_id}",
                route_name=f"{row.mode.title()} Pattern {row.route_pattern_id}",
                mode=row.mode,
                headway_min=round(float(row.headway_s) / 60.0, 2) if math.isfinite(row.headway_s) else None,
                headway_source=row.headway_source,
                vehicle_capacity=metro_cap if row.mode == "metro" else bus_cap,
                background_occupancy=bg_occ,
                base_ratio=round(_safe_float(row.base_ratio, default=NON_FINITE_RATIO_SENTINEL), 3),
                scen_ratio=round(_safe_float(row.scen_ratio, default=NON_FINITE_RATIO_SENTINEL), 3),
                max_segment_ratio=round(_safe_float(row.scen_ratio, default=NON_FINITE_RATIO_SENTINEL), 3),
                p95_segment_ratio=round(_safe_float(row.scen_p95_ratio, default=NON_FINITE_RATIO_SENTINEL), 3),
                delta_segment_load=round(_safe_float(row.delta_segment_load), 2),
                crowding_flag=row.scen_status,
                base_crowding_flag=row.base_status,
                calibration_status=cr.calibration_status,
                displaced_riders=round(_safe_float(max(0.0, row.delta_segment_load)), 2),
                busiest_edge_id=beid if beid >= 0 else None,
                coords=coords,
            )
        )
    return (
        corridors,
        int(cr.scenario_amber_count),
        int(cr.scenario_red_count),
        round(float(cr.baseline_red_share), 4),
        cr.calibration_status,
        pattern_ratios,
        crowding_by_pattern,
    )


def _compute_crowding_summary(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    base_wt_pred: np.ndarray,
    scen_wt_pred: np.ndarray,
    disabled_edges: np.ndarray | None,
    *,
    background_occupancy_override: float | None = None,
    step_free: bool = False,
    safety_mode: bool = False,
    top_n: int = 20,
    already_propagated: bool = False,
) -> tuple[list[CrowdingCorridorItem], int, int, float, CalibrationStatus]:
    """Compute Track 3 link-load crowding summary and return top-N crowded/changed corridors."""
    corridors, n_amber, n_red, base_red_share, cal_status, _ratios, _flags = _compute_crowding_summary_full(
        live,
        assumptions,
        base_wt_pred,
        scen_wt_pred,
        disabled_edges,
        background_occupancy_override=background_occupancy_override,
        step_free=step_free,
        safety_mode=safety_mode,
        top_n=top_n,
        already_propagated=already_propagated,
    )
    return corridors, n_amber, n_red, base_red_share, cal_status


def _evaluate_arrays(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    assumptions_hash: str,
    stage_m: float,
    blocked_bridge_ids: list[str],
    blocked_edge_ids: list[str],
    well_lit_safe: bool,
    step_free: bool,
    facility_type: str,
    limit_s: int,
    *,
    blocked_route_pattern_ids: list[str] | None = None,
    blocked_station_ids: list[str] | None = None,
    override_open_bridge_ids: list[str] | None = None,
    search_limit_override: int | None = None,
    connect_limit_override: int | None = None,
    compute_extras: bool = True,
) -> dict[str, Any]:
    fac_indices, fac_nodes, node_to_fac = _facility_pool(live, facility_type)
    type_limit_s = _effective_type_limit_s(
        assumptions, facility_type, limit_s, connect_limit_override=connect_limit_override
    )
    route_limit_s = _effective_search_limit_s(
        assumptions,
        connect_limit_s=type_limit_s,
        limit_s=limit_s,
        search_limit_override=search_limit_override,
    )

    manual_edges = _resolve_manual_edges(
        live,
        blocked_bridge_ids,
        blocked_edge_ids,
        blocked_route_pattern_ids=blocked_route_pattern_ids,
    )
    disabled = build_flood_closure_mask(
        n_edges=live.graph.n_edges,
        edge_hand_m=live.flood_hand_m,
        stage_m=stage_m,
        manual_closed_edges=manual_edges,
        is_underpass=live.is_underpass_edge,
    )
    if override_open_bridge_ids:
        open_edges = _resolve_manual_edges(live, override_open_bridge_ids, [])
        if open_edges:
            disabled[open_edges] = False
    # T14: Disable Metro boarding/alighting/ride edges at flooded underground Metro portals (keep surface buses).
    closed_ug_metro = _disable_closed_underground_metro_edges(live, disabled, stage_m)
    matched_st, matched_ug_st = _disable_blocked_metro_station_edges(live, disabled, blocked_station_ids)
    closed_ug_metro = sorted(set(closed_ug_metro) | set(matched_ug_st))

    # Always compare against the UNPENALIZED, unblocked baseline (no survivorship bias).
    # Singleflight per cache_key prevents concurrent cold evaluate+recover from running duplicate Dijkstras.
    cache_key = (facility_type, assumptions_hash, route_limit_s)
    with live.lock:
        cached_base = live.baseline_cache.get(cache_key)
        base_wt_pred = live.wt_baseline_pred_cache.get(cache_key)
        base_wt = live.transit_baseline_cache.get(cache_key)
        if cached_base is None or base_wt_pred is None:
            key_locks = getattr(live, "_baseline_key_locks", None)
            if key_locks is None:
                key_locks = {}
                setattr(live, "_baseline_key_locks", key_locks)
            key_lock = key_locks.setdefault(cache_key, threading.Lock())
        else:
            key_lock = None
    if key_lock is not None:
        with key_lock:
            with live.lock:
                cached_base = live.baseline_cache.get(cache_key)
                base_wt_pred = live.wt_baseline_pred_cache.get(cache_key)
                base_wt = live.transit_baseline_cache.get(cache_key)
            if cached_base is None or base_wt_pred is None:
                b_dist, b_src, b_veh, b_wt, b_wt_pred = _route_live_views_with_wt(
                    live,
                    assumptions,
                    fac_nodes,
                    disabled_edges=None,
                    limit_s=route_limit_s,
                    step_free=False,
                    safety_mode=False,
                )
                cached_base = (b_dist, b_src, b_veh)
                base_wt_pred = b_wt_pred
                base_wt = b_wt
                with live.lock:
                    live.baseline_cache[cache_key] = cached_base
                    live.wt_baseline_pred_cache[cache_key] = base_wt_pred
                    live.transit_baseline_cache[cache_key] = base_wt
    base_node_dist, _base_src, base_veh_dist = cached_base

    has_closure = bool(np.any(disabled))
    if has_closure or well_lit_safe or step_free:
        scen_node_dist, scen_src, scen_veh_dist, scen_wt, scen_wt_pred = _route_live_views_with_wt(
            live,
            assumptions,
            fac_nodes,
            disabled_edges=disabled if has_closure else None,
            limit_s=route_limit_s,
            step_free=step_free,
            safety_mode=well_lit_safe,
        )
    else:
        scen_node_dist, scen_src, scen_veh_dist, scen_wt, scen_wt_pred = (
            base_node_dist,
            _base_src,
            base_veh_dist,
            base_wt,
            base_wt_pred,
        )

    base_hex = _sample_hex_array(base_node_dist, live.hex_snap_nodes, fill=np.inf)
    scen_hex = _sample_hex_array(scen_node_dist, live.hex_snap_nodes, fill=np.inf)
    src_hex = _sample_hex_array(scen_src, live.hex_snap_nodes, fill=-1)

    kpi_report = compute_kpis(
        base_hex,
        scen_hex,
        live.hex_pop,
        limit_s=type_limit_s,
        connect_limit_s=type_limit_s,
        search_limit_s=route_limit_s,
        ward_ids=live.hex_wards if live.hex_wards else None,
        sensitivities_s=(900.0, 1800.0, 2700.0, 3600.0),
    )

    all_hexes: list[HexEvalStatus] = []
    cut_off_hexes: list[HexEvalStatus] = []
    base_reach = np.isfinite(base_hex) & (base_hex <= type_limit_s)
    scen_reach = np.isfinite(scen_hex) & (scen_hex <= type_limit_s)
    is_cut = base_reach & ~scen_reach
    for i, hid in enumerate(live.hex_ids):
        cut = bool(is_cut[i])
        t_val = float(scen_hex[i])
        b_val = float(base_hex[i])
        t_out = None if (cut or not math.isfinite(t_val)) else round(t_val, 1)
        d_out = (
            None
            if (cut or not math.isfinite(t_val) or not math.isfinite(b_val))
            else round(t_val - b_val, 1)
        )
        fac = node_to_fac.get(int(src_hex[i])) if not cut else None
        st = HexEvalStatus(
            hex_id=hid,
            ward=live.hex_wards[i],
            population=round(float(live.hex_pop[i]), 2),
            cut_off=cut,
            time_s=t_out,
            delta_s=d_out,
            nearest_facility_id=fac.id if fac is not None else None,
            nearest_facility_name=fac.name if fac is not None else None,
        )
        if cut:
            cut_off_hexes.append(st)
        all_hexes.append(st)

    unreachable: list[UnreachableFacility] = []
    for fi in fac_indices:
        reason = _facility_closure_reason(live, fi, stage_m, disabled)
        if reason is not None:
            fac = live.facilities[fi]
            unreachable.append(
                UnreachableFacility(
                    facility_id=fac.id,
                    name=fac.name,
                    type=fac.type,
                    reason=reason,
                )
            )

    worst_ward = ""
    worst_pct = 0.0
    for w in sorted(kpi_report.by_ward.keys()):
        pct = kpi_report.by_ward[w]["pct_cut_off"] * 100.0
        if pct > worst_pct:
            worst_pct = pct
            worst_ward = w

    isolated_count = _count_isolated_neighbourhoods([h.hex_id for h in cut_off_hexes])
    transit_only_pct: float | None = None
    base_pct_all_three: float | None = None
    pct_all_three: float | None = None
    all_three_loss_pp: float | None = None
    all_three_share_of_base: float | None = None
    crowded_corridors: list[CrowdingCorridorItem] = []
    n_amber_routes = 0
    n_red_routes = 0
    baseline_red_share = 0.0
    calibration_status: CalibrationStatus = "uncalibrated"

    if compute_extras:
        if facility_type == "hospital":
            if base_wt is None:
                base_wt = _route_walk_transit_only(
                    live,
                    assumptions,
                    fac_nodes,
                    disabled_edges=None,
                    limit_s=route_limit_s,
                    step_free=False,
                    safety_mode=False,
                )
                with live.lock:
                    live.transit_baseline_cache[cache_key] = base_wt
            if scen_wt is None:
                scen_wt = (
                    _route_walk_transit_only(
                        live,
                        assumptions,
                        fac_nodes,
                        disabled_edges=disabled if has_closure else None,
                        limit_s=route_limit_s,
                        step_free=step_free,
                        safety_mode=well_lit_safe,
                    )
                    if (has_closure or well_lit_safe or step_free)
                    else base_wt
                )
            wt_kpi = compute_kpis(
                _sample_hex_array(base_wt, live.hex_snap_nodes, fill=np.inf),
                _sample_hex_array(scen_wt, live.hex_snap_nodes, fill=np.inf),
                live.hex_pop,
                limit_s=type_limit_s,
                connect_limit_s=type_limit_s,
                search_limit_s=route_limit_s,
                sensitivities_s=(),
            )
            transit_only_pct = round(_safe_float(wt_kpi.pct_cut_off * 100.0), 2)

        if facility_type in ("all", "hospital"):
            pre_map = (
                {"hospital": (base_node_dist, scen_node_dist)}
                if facility_type == "hospital"
                else None
            )
            (
                base_pct_all_three,
                pct_all_three,
                all_three_loss_pp,
                all_three_share_of_base,
            ) = compute_all_three_metrics(
                live,
                assumptions,
                stage_m,
                blocked_bridge_ids,
                blocked_edge_ids,
                limit_s,
                assumptions_hash=assumptions_hash,
                disabled_override=disabled,
                blocked_route_pattern_ids=blocked_route_pattern_ids,
                blocked_station_ids=blocked_station_ids,
                well_lit_safe=well_lit_safe,
                step_free=step_free,
                search_limit_override=search_limit_override,
                connect_limit_override=connect_limit_override,
                precomputed_by_type=pre_map,
            )

        (
            crowded_corridors,
            n_amber_routes,
            n_red_routes,
            baseline_red_share,
            calibration_status,
        ) = _compute_crowding_summary(
            live,
            assumptions,
            base_wt_pred,
            scen_wt_pred,
            disabled if has_closure else None,
            step_free=step_free,
            safety_mode=well_lit_safe,
        )

    tot_pop_val = kpi_report.total_pop
    baseline_conn_pct = (
        round((kpi_report.reachable_pop_base / tot_pop_val) * 100.0, 2) if tot_pop_val > 0.0 else 0.0
    )
    kpis = KPIMetrics(
        pct_cut_off=round(_safe_float(kpi_report.pct_cut_off * 100.0), 2),
        cut_off_people=round(_safe_float(kpi_report.people_cut_off), 1),
        total_people=round(_safe_float(kpi_report.total_pop), 1),
        baseline_mean_s=round(_safe_float(kpi_report.baseline_mean_s), 1),
        reachable_only_mean_s=round(_safe_float(kpi_report.reachable_only_mean_s), 1),
        fixed_cohort_delta_s=round(_safe_float(kpi_report.fixed_cohort_delta_s), 1),
        median_time_s=round(_safe_float(kpi_report.p50_scenario_fixed_s), 1),
        worst_ward_name=worst_ward,
        worst_ward_cut_off_pct=round(_safe_float(worst_pct), 2),
        unreachable_facilities_count=len(unreachable),
        p90_base_s=round(_safe_float(kpi_report.p90_base_s), 1),
        p90_scenario_fixed_s=round(_safe_float(kpi_report.p90_scenario_fixed_s), 1),
        pct_all_three=pct_all_three,
        isolated_neighbourhoods_count=isolated_count,
        transit_only_cut_off_pct=transit_only_pct,
        excess_time_p90_s=(
            round(_safe_float(kpi_report.excess_time_p90_s), 1)
            if math.isfinite(kpi_report.excess_time_p90_s)
            else None
        ),
        person_minutes_lost=round(_safe_float(kpi_report.person_minutes_lost), 1),
        share_delayed_gt_600s=round(_safe_float(kpi_report.share_delayed_gt_600s * 100.0), 2),
        baseline_connected_pct=baseline_conn_pct,
        base_pct_all_three=base_pct_all_three,
        all_three_loss_pp=all_three_loss_pp,
        all_three_share_of_base_connected=all_three_share_of_base,
    )

    total_pop = kpi_report.total_pop
    sweep: list[SensitivityPoint] = []
    for entry in kpi_report.sensitivity:
        unreach_pop = max(0.0, total_pop - entry["reachable_pop_scenario"])
        sweep.append(
            SensitivityPoint(
                threshold_min=int(round(entry["limit_s"] / 60.0)),
                pct_cut_off=round((unreach_pop / total_pop * 100.0) if total_pop > 0 else 0.0, 2),
                cut_off_people=round(unreach_pop, 1),
            )
        )

    closed_set = {
        bid
        for bid, eids in live.bridge_edge_ids.items()
        if eids and bool(np.any(disabled[eids]))
    }
    for bid in blocked_bridge_ids:
        if (bid.startswith("way:") and bid[4:].isdigit()) or (bid.startswith("pattern:") and bid[8:].isdigit()):
            closed_set.add(bid)
    if override_open_bridge_ids:
        closed_set.difference_update(override_open_bridge_ids)
    closed_bridge_ids = sorted(closed_set)
    return {
        "kpis": kpis,
        "cut_off_hexes": cut_off_hexes,
        "all_hexes": all_hexes,
        "unreachable": unreachable,
        "sweep": sweep,
        "closed_bridge_ids": closed_bridge_ids,
        "blocked_route_pattern_ids": [str(p) for p in (blocked_route_pattern_ids or ())],
        "blocked_station_ids": matched_st if matched_st else [str(s) for s in (blocked_station_ids or ())],
        "underground_metro_closed": closed_ug_metro,
        "search_limit_s": int(round(route_limit_s)),
        "connect_limit_s": int(round(type_limit_s)),
        "crowded_corridors": crowded_corridors,
        "n_amber_routes": n_amber_routes,
        "n_red_routes": n_red_routes,
        "baseline_red_share": baseline_red_share,
        "calibration_status": calibration_status,
        "disabled": disabled,
        "is_cut": is_cut,
        "base_node_dist": base_node_dist,
        "scen_node_dist": scen_node_dist,
        "base_wt_pred": base_wt_pred,
        "scen_wt_pred": scen_wt_pred,
        "base_veh_dist": base_veh_dist,
        "scen_veh_dist": scen_veh_dist,
        "type_limit_s": type_limit_s,
        "route_limit_s": route_limit_s,
    }


def evaluate_live_v2(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    assumptions_hash: str,
    stage_m: float,
    blocked_bridge_ids: list[str],
    blocked_edge_ids: list[str],
    well_lit_safe: bool,
    step_free: bool,
    facility_type: str,
    limit_s: int,
    *,
    blocked_route_pattern_ids: list[str] | None = None,
    blocked_station_ids: list[str] | None = None,
    override_open_bridge_ids: list[str] | None = None,
    search_limit_override: int | None = None,
    connect_limit_override: int | None = None,
) -> dict[str, Any]:
    return _evaluate_arrays(
        live,
        assumptions,
        assumptions_hash,
        stage_m,
        blocked_bridge_ids,
        blocked_edge_ids,
        well_lit_safe,
        step_free,
        facility_type,
        limit_s,
        blocked_route_pattern_ids=blocked_route_pattern_ids,
        blocked_station_ids=blocked_station_ids,
        override_open_bridge_ids=override_open_bridge_ids,
        search_limit_override=search_limit_override,
        connect_limit_override=connect_limit_override,
    )


def evaluate_live(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    assumptions_hash: str,
    stage_m: float,
    blocked_bridge_ids: list[str],
    blocked_edge_ids: list[str],
    well_lit_safe: bool,
    step_free: bool,
    facility_type: str,
    limit_s: int,
) -> tuple[KPIMetrics, list[HexEvalStatus], list[HexEvalStatus], list[UnreachableFacility], list[SensitivityPoint], list[str]]:
    res = _evaluate_arrays(
        live,
        assumptions,
        assumptions_hash,
        stage_m,
        blocked_bridge_ids,
        blocked_edge_ids,
        well_lit_safe,
        step_free,
        facility_type,
        limit_s,
    )
    return (
        res["kpis"],
        res["cut_off_hexes"],
        res["all_hexes"],
        res["unreachable"],
        res["sweep"],
        res["closed_bridge_ids"],
    )


def _shuttles_from_plan(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    cand_nodes: list[int],
    coverage: np.ndarray,
    selected_indices: list[int],
    marginal_gains: list[float],
    prefix: str,
    *,
    open_ride: np.ndarray | None = None,
    scen_veh_src: np.ndarray | None = None,
    scen_veh_pred: np.ndarray | None = None,
    disabled_edges: np.ndarray | None = None,
    scen_veh_fwd: np.ndarray | None = None,
    node_to_fac: dict[int, FacilityItem] | None = None,
    fac_indices: list[int] | None = None,
    redundant_hub_flags: list[bool] | None = None,
) -> tuple[list[ShuttlePlacement], float, float]:
    amber = float(assumptions.crowding_amber.value)
    red = float(assumptions.crowding_red.value)
    bus_cap = max(1.0, float(assumptions.bus_vehicle_capacity.value))
    trip_rate = float(assumptions.essential_trip_rate.value)
    transit_share = float(assumptions.share_using_transit.value)
    cap_per_hour = bus_cap * 4.0
    seat_cap_people = cap_per_hour / max(1e-6, trip_rate * transit_share)

    gains = np.asarray(marginal_gains, dtype=np.float64)
    demands = estimate_corridor_demand(gains, essential_trip_rate=trip_rate, share_using_transit=transit_share)
    caps = np.full_like(demands, cap_per_hour, dtype=np.float64)
    crowd = compute_crowding(demands, caps, amber_threshold=amber, red_threshold=red)

    shuttles: list[ShuttlePlacement] = []
    total_capped = 0.0
    for pos, (c_idx, gain) in enumerate(zip(selected_indices, marginal_gains)):
        nid = cand_nodes[c_idx]
        covered_rows = np.flatnonzero(coverage[:, c_idx])
        covered_ids = [live.hex_ids[h] for h in covered_rows]
        if live.node_lon is not None and live.node_lat is not None and 0 <= nid < len(live.node_lon):
            lon = round(float(live.node_lon[nid]), 6)
            lat = round(float(live.node_lat[nid]), 6)
        elif covered_rows.size > 0:
            lon = round(float(np.mean([live.hex_zones[h].center[0] for h in covered_rows])), 6)
            lat = round(float(np.mean([live.hex_zones[h].center[1] for h in covered_rows])), 6)
        else:
            lon, lat = 0.0, 0.0

        needs_rescue = bool(
            (open_ride is not None and not math.isfinite(float(open_ride[c_idx])))
            or covered_rows.size == 0
        )
        target_fac: FacilityItem | None = None
        if not needs_rescue and scen_veh_src is not None and node_to_fac is not None and 0 <= nid < len(scen_veh_src):
            target_fac = node_to_fac.get(int(scen_veh_src[nid]))

        # Reconstruct real open-road node path (strictly validated on VEHICLE layer; never fake 2-point line).
        route_coords: list[tuple[float, float]] = []
        if (
            not needs_rescue
            and scen_veh_pred is not None
            and disabled_edges is not None
            and live.node_lon is not None
            and live.node_lat is not None
            and 0 <= nid < live.graph.n_nodes
        ):
            rev_path = reconstruct_node_path(scen_veh_pred, nid, max_hops=400)
            if rev_path:
                fwd_path = list(reversed(rev_path))
                if validate_open_vehicle_path(
                    live.graph,
                    disabled_edges,
                    fwd_path,
                    scen_veh_weights=scen_veh_fwd,
                ):
                    route_coords = [
                        (round(float(live.node_lon[n]), 6), round(float(live.node_lat[n]), 6))
                        for n in fwd_path
                        if 0 <= n < len(live.node_lon)
                    ]

        ward = live.hex_wards[int(covered_rows[0])] if covered_rows.size > 0 else "Corridor"
        if needs_rescue:
            corridor = f"{ward} (rescue access required)"
        elif target_fac is not None:
            corridor = f"{ward} <-> {target_fac.name}"
        else:
            corridor = f"{ward} <-> Open Facility"
        gain_capped = min(float(gain), seat_cap_people)
        total_capped += gain_capped
        lr = _safe_float(float(crowd.load_ratio[pos]), default=NON_FINITE_RATIO_SENTINEL)
        is_redundant = (
            bool(redundant_hub_flags[pos])
            if (redundant_hub_flags is not None and pos < len(redundant_hub_flags))
            else bool(float(gain) == 0.0)
        )
        shuttles.append(
            ShuttlePlacement(
                shuttle_id=f"{prefix}-shuttle-{pos + 1}",
                name=f"Emergency Shuttle {pos + 1}",
                corridor=corridor,
                lon=lon,
                lat=lat,
                people_restored=round(float(gain), 1),
                people_restored_capped=round(gain_capped, 1),
                marginal_gain=round(float(gain), 1),
                load_ratio=round(lr, 2),
                crowding_flag=_CROWDING_NAMES[int(crowd.status[pos])],
                covered_hex_ids=covered_ids,
                needs_rescue_access=needs_rescue,
                route_coords=route_coords,
                redundant_hub=is_redundant,
            )
        )
    max_load = _safe_float(crowd.max_ratio, default=NON_FINITE_RATIO_SENTINEL) if shuttles else 0.0
    return shuttles, max_load, total_capped


def _incident_surviving_pattern_ids(
    g: GraphBundle,
    node_id: int,
    disabled_edges: np.ndarray | None,
) -> set[int]:
    """Collect surviving BUS_RIDE / METRO_RIDE route_pattern_ids incident at ``node_id`` (incl. BOARD/ALIGHT)."""
    pids: set[int] = set()
    if not (0 <= node_id < g.n_nodes):
        return pids
    bus_l = int(EdgeLayer.BUS_RIDE)
    metro_l = int(EdgeLayer.METRO_RIDE)
    board_l = int(EdgeLayer.BOARD)
    alight_l = int(EdgeLayer.ALIGHT)

    for pos in range(int(g.indptr[node_id]), int(g.indptr[node_id + 1])):
        eid = int(g.edge_id_of_csr_pos[pos])
        if disabled_edges is not None and bool(disabled_edges[eid]):
            continue
        lyr = int(g.layer[eid])
        if lyr in (bus_l, metro_l):
            pid = int(g.route_pattern_id[eid])
            if pid >= 0:
                pids.add(pid)
        elif lyr == board_l:
            stop_n = int(g.indices[pos])
            if 0 <= stop_n < g.n_nodes:
                for p2 in range(int(g.indptr[stop_n]), int(g.indptr[stop_n + 1])):
                    e2 = int(g.edge_id_of_csr_pos[p2])
                    if disabled_edges is not None and bool(disabled_edges[e2]):
                        continue
                    if int(g.layer[e2]) in (bus_l, metro_l):
                        pid = int(g.route_pattern_id[e2])
                        if pid >= 0:
                            pids.add(pid)

    for pos in range(int(g.rev_indptr[node_id]), int(g.rev_indptr[node_id + 1])):
        eid = int(g.rev_pos_to_edge_id[pos])
        if disabled_edges is not None and bool(disabled_edges[eid]):
            continue
        lyr = int(g.layer[eid])
        if lyr in (bus_l, metro_l):
            pid = int(g.route_pattern_id[eid])
            if pid >= 0:
                pids.add(pid)
        elif lyr == alight_l:
            stop_n = int(g.rev_indices[pos])
            if 0 <= stop_n < g.n_nodes:
                for p2 in range(int(g.rev_indptr[stop_n]), int(g.rev_indptr[stop_n + 1])):
                    e2 = int(g.rev_pos_to_edge_id[p2])
                    if disabled_edges is not None and bool(disabled_edges[e2]):
                        continue
                    if int(g.layer[e2]) in (bus_l, metro_l):
                        pid = int(g.route_pattern_id[e2])
                        if pid >= 0:
                            pids.add(pid)
    return pids


def _celf_select_weighted(
    coverage: np.ndarray,
    weights: np.ndarray,
    weight_mult: np.ndarray,
    k: int,
) -> tuple[list[int], list[float], list[bool], float]:
    """CELF lazy greedy selecting by ``weight_mult[c] * marginal_pop``; reports unweighted gains.

    Because ``weight_mult[c] > 0`` is constant per candidate, the penalized objective remains
    monotone submodular, while returned resident counts stay strictly unweighted and ``<= sum(weights)``.
    """
    cov = np.asarray(coverage, dtype=bool)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    mult = np.asarray(weight_mult, dtype=np.float64)
    n_h, n_c = cov.shape
    k_eff = max(0, min(int(k), n_c))
    if k_eff == 0:
        return [], [], [], 0.0

    heap: list[tuple[float, int, int, float]] = []
    for c in range(n_c):
        raw_g = float(np.sum(w[cov[:, c]]))
        score = float(mult[c]) * raw_g
        heapq.heappush(heap, (-score, c, 0, raw_g))

    covered = np.zeros(n_h, dtype=bool)
    selected: list[int] = []
    gains: list[float] = []
    redundant: list[bool] = []
    for step in range(k_eff):
        while heap:
            _neg_s, c, updated, raw_g = heapq.heappop(heap)
            if updated == step:
                selected.append(c)
                gains.append(raw_g)
                redundant.append(bool(raw_g == 0.0))
                covered |= cov[:, c]
                break
            new_raw = float(np.sum(w[cov[:, c] & ~covered]))
            new_score = float(mult[c]) * new_raw
            heapq.heappush(heap, (-new_score, c, step, new_raw))

    return selected, gains, redundant, float(sum(gains))


def recover_live_v2(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    assumptions_hash: str,
    stage_m: float,
    blocked_bridge_ids: list[str],
    blocked_edge_ids: list[str],
    facility_type: str,
    shuttle_k: int,
    *,
    blocked_route_pattern_ids: list[str] | None = None,
    blocked_station_ids: list[str] | None = None,
    override_open_bridge_ids: list[str] | None = None,
    search_limit_override: int | None = None,
    connect_limit_override: int | None = None,
    background_occupancy_override: float | None = None,
    limit_s: int = 3600,
    capacity_aware: bool = False,
) -> dict[str, Any]:
    ev = _evaluate_arrays(
        live,
        assumptions,
        assumptions_hash,
        stage_m,
        blocked_bridge_ids,
        blocked_edge_ids,
        well_lit_safe=False,
        step_free=False,
        facility_type=facility_type,
        limit_s=int(limit_s),
        blocked_route_pattern_ids=blocked_route_pattern_ids,
        blocked_station_ids=blocked_station_ids,
        override_open_bridge_ids=override_open_bridge_ids,
        search_limit_override=search_limit_override,
        connect_limit_override=connect_limit_override,
        compute_extras=False,
    )
    kpis: KPIMetrics = ev["kpis"]
    is_cut: np.ndarray = ev["is_cut"]
    disabled: np.ndarray = ev["disabled"]
    base_node_dist: np.ndarray = ev["base_node_dist"]
    scen_node_dist: np.ndarray = ev["scen_node_dist"]
    base_wt_pred: np.ndarray = ev["base_wt_pred"]
    scen_wt_pred: np.ndarray = ev["scen_wt_pred"]
    type_limit_s: float = ev["type_limit_s"]
    route_limit_s: float = ev["route_limit_s"]
    fac_indices, fac_nodes, node_to_fac = _facility_pool(live, facility_type)

    has_closure = bool(np.any(disabled))
    eff_disabled = propagate_bus_closures(live.graph, disabled) if has_closure else disabled

    # T22B [v3]: compute open-road vehicle travel time under scenario closures (never base_veh_dist).
    veh_rw = build_view_weights(
        live.graph,
        ModeView.VEHICLE,
        disabled_edges=eff_disabled,
        reverse=True,
        slope_cap_pct=float(assumptions.slope_cap_pct.value),
        safety_lit_factor=float(assumptions.safety_lit_factor.value),
        safety_unknown_factor=float(assumptions.safety_unknown_factor.value),
        safety_unlit_factor=float(assumptions.safety_unlit_factor.value),
        steps_multiplier=float(assumptions.steps_multiplier.value),
    )
    veh_res = route_reverse_multisource(
        live.graph,
        fac_nodes,
        veh_rw,
        limit_s=max(type_limit_s, route_limit_s, MIN_ROUTE_LIMIT_S),
        return_predecessors=True,
    )
    scen_veh_dist = veh_res.dist
    scen_veh_src = veh_res.sources
    scen_veh_pred = veh_res.predecessors

    scen_veh_fwd = build_view_weights(
        live.graph,
        ModeView.VEHICLE,
        disabled_edges=eff_disabled,
        reverse=False,
        slope_cap_pct=float(assumptions.slope_cap_pct.value),
        safety_lit_factor=float(assumptions.safety_lit_factor.value),
        safety_unknown_factor=float(assumptions.safety_unknown_factor.value),
        safety_unlit_factor=float(assumptions.safety_unlit_factor.value),
        steps_multiplier=float(assumptions.steps_multiplier.value),
    )

    amber = float(assumptions.crowding_amber.value)
    red = float(assumptions.crowding_red.value)
    cut_weights = np.where(is_cut, live.hex_pop, 0.0)
    res_a = plan_a_do_nothing(cut_weights)

    max_cands = max(1, int(assumptions.max_celf_candidates.value))
    cut_idx = np.flatnonzero(is_cut)
    wait_s = float(assumptions.shuttle_wait_s.value)
    cand_nodes: list[int] = []
    if cut_idx.size > 0 and live.graph.n_nodes > 0:
        snap_pop: dict[int, float] = {}
        for h in cut_idx:
            sn = int(live.hex_snap_nodes[h])
            if sn >= 0:
                snap_pop[sn] = snap_pop.get(sn, 0.0) + float(live.hex_pop[h])
        unique_cut_snaps = np.asarray(sorted(snap_pop.keys()), dtype=np.int32)
        open_veh_mask = np.isfinite(scen_veh_dist) & (scen_veh_dist > 0.0) & (scen_veh_dist <= type_limit_s)
        max_walk_s = max(0.0, type_limit_s - wait_s)
        if unique_cut_snaps.size > 0 and bool(np.any(open_veh_mask)) and max_walk_s >= 0.0:
            from scipy.sparse.csgraph import dijkstra

            walk_fwd_w = build_view_weights(
                live.graph,
                ModeView.WALK,
                disabled_edges=eff_disabled,
                reverse=False,
                slope_cap_pct=float(assumptions.slope_cap_pct.value),
                safety_lit_factor=float(assumptions.safety_lit_factor.value),
                safety_unknown_factor=float(assumptions.safety_unknown_factor.value),
                safety_unlit_factor=float(assumptions.safety_unlit_factor.value),
                steps_multiplier=float(assumptions.steps_multiplier.value),
            )
            w_dist, _w_pred, w_src = dijkstra(
                csr_matrix_view(live.graph, walk_fwd_w, reverse=False),
                directed=True,
                indices=unique_cut_snaps,
                limit=max_walk_s,
                min_only=True,
                return_predecessors=True,
            )
            total_s = w_dist + wait_s + scen_veh_dist
            feasible = np.flatnonzero(open_veh_mask & np.isfinite(total_s) & (total_s <= type_limit_s))
            if feasible.size > 0:
                best_per_src: dict[int, int] = {}
                for nid in feasible:
                    s_nid = int(w_src[nid])
                    prev = best_per_src.get(s_nid)
                    if prev is None or (float(total_s[nid]), int(nid)) < (float(total_s[prev]), prev):
                        best_per_src[s_nid] = int(nid)
                ordered_srcs = sorted(
                    best_per_src.keys(),
                    key=lambda s: (-snap_pop.get(s, 0.0), float(total_s[best_per_src[s]]), s),
                )
                seen_cands: set[int] = set()
                for s in ordered_srcs:
                    nid = best_per_src[s]
                    if nid not in seen_cands:
                        cand_nodes.append(nid)
                        seen_cands.add(nid)
                        if len(cand_nodes) >= max_cands:
                            break
                if len(cand_nodes) < max_cands:
                    rem = sorted(
                        (int(nid) for nid in feasible if int(nid) not in seen_cands),
                        key=lambda n: (float(total_s[n]), n),
                    )
                    cand_nodes.extend(rem[: max_cands - len(cand_nodes)])
        if not cand_nodes:
            cand_nodes = [n for n, _p in sorted(snap_pop.items(), key=lambda kv: (-kv[1], kv[0]))[:max_cands]]

    coverage: np.ndarray | None = None
    open_ride: np.ndarray | None = None
    if shuttle_k <= 0 or not cand_nodes or cut_idx.size == 0:
        if cut_idx.size > 0:
            scen_veh_hex = _sample_hex_array(scen_veh_dist, live.hex_snap_nodes, fill=np.inf)
            needs_rescue_hex_count = int(np.sum(is_cut & ~np.isfinite(scen_veh_hex)))
        else:
            needs_rescue_hex_count = 0
    else:
        walk_rw = build_view_weights(
            live.graph,
            ModeView.WALK,
            disabled_edges=eff_disabled,
            reverse=True,
            slope_cap_pct=float(assumptions.slope_cap_pct.value),
            safety_lit_factor=float(assumptions.safety_lit_factor.value),
            safety_unknown_factor=float(assumptions.safety_unknown_factor.value),
            safety_unlit_factor=float(assumptions.safety_unlit_factor.value),
            steps_multiplier=float(assumptions.steps_multiplier.value),
        )
        walk_mat = np.full((len(live.hex_ids), len(cand_nodes)), np.inf, dtype=np.float64)
        open_ride = np.full(len(cand_nodes), np.inf, dtype=np.float64)
        valid_hex = live.hex_snap_nodes >= 0
        for ci, cn in enumerate(cand_nodes):
            w_res = route_reverse_multisource(
                live.graph,
                [cn],
                walk_rw,
                limit_s=route_limit_s,
                return_predecessors=False,
            )
            walk_mat[valid_hex, ci] = w_res.dist[live.hex_snap_nodes[valid_hex]]
            open_ride[ci] = float(scen_veh_dist[cn])

        walkable_to_cand = np.isfinite(walk_mat) & (walk_mat <= type_limit_s)
        has_open_road_cand = np.any(walkable_to_cand & np.isfinite(open_ride)[None, :], axis=1)
        needs_rescue_hex_count = int(np.sum(is_cut & ~has_open_road_cand))

        coverage = build_coverage_matrix(
            hex_cut_off=is_cut,
            walk_to_cand_s=walk_mat,
            open_road_cand_to_fac_s=open_ride,
            shuttle_wait_s=wait_s,
            limit_s=type_limit_s,
        )

    base_hex_dist = _sample_hex_array(base_node_dist, live.hex_snap_nodes, fill=np.inf)
    scen_hex_dist = _sample_hex_array(scen_node_dist, live.hex_snap_nodes, fill=np.inf)

    # Track 3: When capacity_aware=True, compute scenario crowding ratio map BEFORE Plan C selection
    # so candidate hubs incident to crowded surviving corridors receive the crowding-relief penalty.
    bg_occ = (
        float(background_occupancy_override)
        if background_occupancy_override is not None
        else float(assumptions.background_occupancy.value)
    )
    precomputed_crowding: tuple[
        list[CrowdingCorridorItem],
        int,
        int,
        float,
        CalibrationStatus,
        dict[int, float],
        dict[str, CrowdingLevel],
    ] | None = None
    if capacity_aware:
        precomputed_crowding = _compute_crowding_summary_full(
            live,
            assumptions,
            base_wt_pred,
            scen_wt_pred,
            eff_disabled if has_closure else None,
            background_occupancy_override=bg_occ,
            already_propagated=True,
        )

    # Track 2: Real Plan C recovery (uncapped short-turn patching + residual CELF shuttles, zero double-count).
    st_apply_cap = assumptions.short_turn_apply_cap.value
    st_max_detour_m = float(assumptions.short_turn_max_detour_m.value)
    plan_c_res = evaluate_plan_c_short_turns_and_celf(
        live.graph,
        eff_disabled,
        scen_veh_fwd,
        fac_nodes,
        live.hex_snap_nodes,
        live.hex_pop,
        base_hex_dist,
        scen_hex_dist,
        connect_limit_s=type_limit_s,
        search_limit_s=route_limit_s,
        max_detour_m=st_max_detour_m,
        apply_cap=st_apply_cap,
        coverage=coverage,
        shuttle_k=0 if capacity_aware else (shuttle_k if coverage is not None else 0),
        slope_cap_pct=float(assumptions.slope_cap_pct.value),
        safety_mode=False,
        safety_lit_factor=float(assumptions.safety_lit_factor.value),
        safety_unknown_factor=float(assumptions.safety_unknown_factor.value),
        safety_unlit_factor=float(assumptions.safety_unlit_factor.value),
        steps_multiplier=float(assumptions.steps_multiplier.value),
    )

    c_selected_indices = plan_c_res.selected_indices
    c_marginal_gains = plan_c_res.marginal_gains
    c_redundant_flags = plan_c_res.redundant_hub_flags
    c_people_by_shuttles = plan_c_res.people_restored_by_shuttles
    c_total_restored = plan_c_res.total_people_restored
    cap_note: str | None = None

    if capacity_aware:
        cap_note = CAPACITY_AWARE_NOTE
        if coverage is not None and shuttle_k > 0 and precomputed_crowding is not None:
            pattern_ratios = precomputed_crowding[5]
            rem_mask = plan_c_res.remaining_cut_off_mask
            rem_cov = np.asarray(coverage, dtype=bool) & rem_mask[:, None]
            rem_weights = np.where(rem_mask, live.hex_pop, 0.0)
            disabled_for_inc = eff_disabled if has_closure else None
            n_cands = len(cand_nodes)
            weight_mult = np.ones(n_cands, dtype=np.float64)
            for ci, cn in enumerate(cand_nodes):
                inc_pids = _incident_surviving_pattern_ids(live.graph, cn, disabled_for_inc)
                if not inc_pids:
                    cov_rows = np.flatnonzero(rem_cov[:, ci])
                    for hr in cov_rows:
                        h_sn = int(live.hex_snap_nodes[hr])
                        if h_sn >= 0:
                            inc_pids.update(_incident_surviving_pattern_ids(live.graph, h_sn, disabled_for_inc))
                r_scen = max((pattern_ratios.get(pid, 0.0) for pid in inc_pids), default=0.0)
                if math.isfinite(r_scen):
                    weight_mult[ci] = 1.0 / (1.0 + max(0.0, r_scen - amber))
                else:
                    weight_mult[ci] = 1.0 / (1.0 + max(0.0, NON_FINITE_RATIO_SENTINEL - amber))
            c_selected_indices, c_marginal_gains, c_redundant_flags, c_people_by_shuttles = (
                _celf_select_weighted(rem_cov, rem_weights, weight_mult, int(shuttle_k))
            )
            c_total_restored = plan_c_res.people_restored_by_short_turns + c_people_by_shuttles

    if coverage is not None and shuttle_k > 0:
        res_b = plan_b_heuristic(coverage, cut_weights, shuttle_k)
        b_shuttles, b_max, b_capped = _shuttles_from_plan(
            live,
            assumptions,
            cand_nodes,
            coverage,
            res_b.selected_indices,
            res_b.marginal_gains,
            "b",
            open_ride=open_ride,
            scen_veh_src=scen_veh_src,
            scen_veh_pred=scen_veh_pred,
            disabled_edges=eff_disabled,
            scen_veh_fwd=scen_veh_fwd,
            node_to_fac=node_to_fac,
            fac_indices=fac_indices,
        )
        c_shuttles, c_max, c_capped = _shuttles_from_plan(
            live,
            assumptions,
            cand_nodes,
            coverage,
            c_selected_indices,
            c_marginal_gains,
            "c",
            open_ride=open_ride,
            scen_veh_src=scen_veh_src,
            scen_veh_pred=scen_veh_pred,
            disabled_edges=eff_disabled,
            scen_veh_fwd=scen_veh_fwd,
            node_to_fac=node_to_fac,
            fac_indices=fac_indices,
            redundant_hub_flags=c_redundant_flags,
        )
        b_rec = res_b.people_recovered
    else:
        b_shuttles, b_max, b_capped, b_rec = [], 0.0, 0.0, 0.0
        c_shuttles, c_max, c_capped = [], 0.0, 0.0

    # Convert top validated open-road short-turn detours to CRS84 polylines.
    short_turn_detour_coords: list[list[tuple[float, float]]] = []
    if live.node_lon is not None and live.node_lat is not None:
        for ext in plan_c_res.applied_extensions:
            if not ext.node_path:
                continue
            if not validate_open_vehicle_path(
                live.graph, eff_disabled, ext.node_path, scen_veh_weights=scen_veh_fwd
            ):
                continue
            coords = [
                (round(float(live.node_lon[n]), 6), round(float(live.node_lat[n]), 6))
                for n in ext.node_path
                if 0 <= n < len(live.node_lon)
            ]
            if len(coords) >= 2:
                short_turn_detour_coords.append(coords)
                if len(short_turn_detour_coords) >= 50:
                    break

    # Track 3: Link-load crowding summary (reuse if precomputed for capacity_aware=True).
    if precomputed_crowding is not None:
        (
            crowded_corridors,
            n_amber_routes,
            n_red_routes,
            baseline_red_share,
            calibration_status,
            _pat_ratios,
            _pat_flags,
        ) = precomputed_crowding
    else:
        (
            crowded_corridors,
            n_amber_routes,
            n_red_routes,
            baseline_red_share,
            calibration_status,
        ) = _compute_crowding_summary(
            live,
            assumptions,
            base_wt_pred,
            scen_wt_pred,
            eff_disabled if has_closure else None,
            background_occupancy_override=bg_occ,
            already_propagated=True,
        )
    top_max_ratio = max((c.max_segment_ratio for c in crowded_corridors), default=0.0)
    top_p95_ratio = max((c.p95_segment_ratio for c in crowded_corridors), default=0.0)

    c_rec = c_total_restored
    tot_base = max(1.0, float(np.sum(live.hex_pop[np.isfinite(base_hex_dist) & (base_hex_dist <= type_limit_s)])))
    plan_a_cut = round((res_a.remaining_cut_off / tot_base) * 100.0, 2) if res_a.remaining_cut_off > 0 else 0.0
    plan_b_cut = round(max(0.0, (res_a.remaining_cut_off - b_rec) / tot_base * 100.0), 2)
    plan_c_cut = round(max(0.0, (res_a.remaining_cut_off - c_rec) / tot_base * 100.0), 2)
    b_rec_r = round(b_rec, 1)
    c_rec_r = round(c_rec, 1)
    b_capped_r = min(round(b_capped, 1), b_rec_r)
    c_capped_r = min(round(c_capped + plan_c_res.people_restored_by_short_turns, 1), c_rec_r)

    plans = [
        PlanComparison(
            plan_id="A",
            name="Plan A — Re-route only",
            description="No extra vehicles; residents use remaining open corridors.",
            pct_cut_off=plan_a_cut,
            people_restored=0.0,
            people_restored_capped=0.0,
            mean_time_s=kpis.reachable_only_mean_s,
            crowding_max_ratio=0.0,
            crowding_flag="green",
            shuttle_count=0,
            shuttles=[],
            needs_rescue_hex_count=needs_rescue_hex_count,
            short_turn_extensions_count=0,
            background_occupancy=bg_occ,
        ),
        PlanComparison(
            plan_id="B",
            name="Plan B — Top standalone shuttles",
            description="Non-adaptive heuristic picking highest standalone covered cut-off population.",
            pct_cut_off=plan_b_cut,
            people_restored=b_rec_r,
            people_restored_capped=b_capped_r,
            mean_time_s=kpis.reachable_only_mean_s,
            crowding_max_ratio=round(b_max, 2),
            crowding_flag=_crowding_flag(b_max, amber, red),
            shuttle_count=len(b_shuttles),
            shuttles=b_shuttles,
            needs_rescue_hex_count=needs_rescue_hex_count,
            short_turn_extensions_count=0,
            background_occupancy=bg_occ,
        ),
        PlanComparison(
            plan_id="C",
            name="Plan C — Short-turns + CELF shuttles",
            description="Open-road bus short-turn extensions patched onto transit followed by residual CELF shuttles (zero double-counting).",
            pct_cut_off=plan_c_cut,
            people_restored=c_rec_r,
            people_restored_capped=c_capped_r,
            mean_time_s=kpis.reachable_only_mean_s,
            crowding_max_ratio=round(c_max, 2),
            crowding_flag=_crowding_flag(c_max, amber, red),
            shuttle_count=len(c_shuttles),
            shuttles=c_shuttles,
            needs_rescue_hex_count=needs_rescue_hex_count,
            short_turn_extensions_count=plan_c_res.short_turns_applied_count,
            short_turns_feasible_total=plan_c_res.short_turns_feasible_total,
            short_turns_applied_count=plan_c_res.short_turns_applied_count,
            fleet_needed_patterns=plan_c_res.fleet_needed_patterns,
            fleet_needed_buses=plan_c_res.fleet_needed_buses,
            fleet_needed_formula=plan_c_res.fleet_needed_formula,
            people_restored_by_short_turns=round(plan_c_res.people_restored_by_short_turns, 1),
            people_restored_by_shuttles=round(c_people_by_shuttles, 1),
            background_occupancy=bg_occ,
            max_segment_ratio=round(top_max_ratio, 3),
            p95_segment_ratio=round(top_p95_ratio, 3),
            crowding_corridors=crowded_corridors,
        ),
    ]
    flags = {s.shuttle_id: s.crowding_flag for s in c_shuttles}
    return {
        "plans": plans,
        "selected_shuttles": c_shuttles,
        "crowding_flags": flags,
        "blocked_route_pattern_ids": ev["blocked_route_pattern_ids"],
        "blocked_station_ids": ev["blocked_station_ids"],
        "short_turns_feasible_total": plan_c_res.short_turns_feasible_total,
        "short_turns_applied_count": plan_c_res.short_turns_applied_count,
        "fleet_needed_patterns": plan_c_res.fleet_needed_patterns,
        "fleet_needed_buses": plan_c_res.fleet_needed_buses,
        "people_restored_by_short_turns": round(plan_c_res.people_restored_by_short_turns, 1),
        "people_restored_by_shuttles": round(c_people_by_shuttles, 1),
        "background_occupancy": bg_occ,
        "calibration_status": calibration_status,
        "crowded_corridors": crowded_corridors,
        "n_amber_routes": n_amber_routes,
        "n_red_routes": n_red_routes,
        "baseline_red_share": baseline_red_share,
        "short_turn_detour_coords": short_turn_detour_coords,
        "capacity_aware": bool(capacity_aware),
        "capacity_aware_note": cap_note,
    }


def recover_live(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    assumptions_hash: str,
    stage_m: float,
    blocked_bridge_ids: list[str],
    blocked_edge_ids: list[str],
    facility_type: str,
    shuttle_k: int,
    *,
    limit_s: int = 3600,
    capacity_aware: bool = False,
) -> tuple[list[PlanComparison], list[ShuttlePlacement], dict[str, CrowdingLevel]]:
    res = recover_live_v2(
        live,
        assumptions,
        assumptions_hash,
        stage_m,
        blocked_bridge_ids,
        blocked_edge_ids,
        facility_type,
        shuttle_k,
        limit_s=limit_s,
        capacity_aware=capacity_aware,
    )
    return res["plans"], res["selected_shuttles"], res["crowding_flags"]


def compute_crowding_by_pattern(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    assumptions_hash: str,
    stage_m: float,
    blocked_bridge_ids: list[str],
    blocked_edge_ids: list[str],
    *,
    blocked_route_pattern_ids: list[str] | None = None,
    blocked_station_ids: list[str] | None = None,
    override_open_bridge_ids: list[str] | None = None,
    facility_type: str = "hospital",
    limit_s: int = 3600,
) -> dict[str, CrowdingLevel]:
    """Compute ``{route_pattern_id: crowding_flag}`` for a published live scenario."""
    ev = _evaluate_arrays(
        live,
        assumptions,
        assumptions_hash,
        stage_m,
        blocked_bridge_ids,
        blocked_edge_ids,
        well_lit_safe=False,
        step_free=False,
        facility_type=facility_type,
        limit_s=limit_s,
        blocked_route_pattern_ids=blocked_route_pattern_ids,
        blocked_station_ids=blocked_station_ids,
        override_open_bridge_ids=override_open_bridge_ids,
        compute_extras=False,
    )
    disabled: np.ndarray = ev["disabled"]
    has_closure = bool(np.any(disabled))
    eff_disabled = propagate_bus_closures(live.graph, disabled) if has_closure else None
    _c, _na, _nr, _brs, _cal, _ratios, crowding_by_pattern = _compute_crowding_summary_full(
        live,
        assumptions,
        ev["base_wt_pred"],
        ev["scen_wt_pred"],
        eff_disabled,
        top_n=0,
        already_propagated=True,
    )
    return crowding_by_pattern


def _trace_pattern_coords(
    eids: list[int],
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    node_lon: np.ndarray,
    node_lat: np.ndarray,
) -> list[tuple[float, float]]:
    """Build an ordered CRS84 polyline by walking directed edges of a transit pattern."""
    out_adj: dict[int, list[tuple[int, int]]] = {}
    in_deg: dict[int, int] = {}
    nodes_present: set[int] = set()
    for eid in eids:
        u = int(edge_u[eid])
        v = int(edge_v[eid])
        if u < 0 or v < 0 or u >= len(node_lon) or v >= len(node_lon):
            continue
        if not (math.isfinite(float(node_lon[u])) and math.isfinite(float(node_lat[u]))):
            continue
        if not (math.isfinite(float(node_lon[v])) and math.isfinite(float(node_lat[v]))):
            continue
        out_adj.setdefault(u, []).append((v, eid))
        in_deg[v] = in_deg.get(v, 0) + 1
        nodes_present.add(u)
        nodes_present.add(v)
    if not nodes_present:
        return []
    for u in out_adj:
        out_adj[u].sort(key=lambda t: (t[1], t[0]))

    starts = sorted(n for n in out_adj if in_deg.get(n, 0) == 0)
    cur = starts[0] if starts else min(out_adj.keys())
    used_edges: set[int] = set()
    path_nodes: list[int] = [cur]
    best_path: list[int] = []

    while True:
        nxt_list = [t for t in out_adj.get(cur, ()) if t[1] not in used_edges]
        if not nxt_list:
            if len(path_nodes) > len(best_path):
                best_path = path_nodes
            # Jump to any remaining unvisited chain start to guarantee longest connected segment wins
            rem_starts = [n for n in out_adj if any(t[1] not in used_edges for t in out_adj[n])]
            if not rem_starts:
                break
            rem_starts.sort(key=lambda n: (in_deg.get(n, 0), n))
            cur = rem_starts[0]
            path_nodes = [cur]
            continue
        v, eid = nxt_list[0]
        used_edges.add(eid)
        path_nodes.append(v)
        cur = v

    return [
        (round(float(node_lon[n]), 6), round(float(node_lat[n]), 6))
        for n in best_path
    ]


def _load_route_meta_labels(live: LiveCityBundle) -> dict[str, str]:
    """Load optional GTFS route labels from sibling ``phone_packs/<city>[_full]/route_meta.json[.gz]``."""
    city_id = str(live.manifest.get("city_id") or live.snapshot_dir.name).strip()
    if not city_id:
        return {}
    data_root = live.snapshot_dir.parents[1] if len(live.snapshot_dir.parents) >= 2 else live.snapshot_dir.parent
    phone_packs_root = data_root / "phone_packs"
    for folder in (f"{city_id}_full", city_id):
        for fname, is_gz in (("route_meta.json.gz", True), ("route_meta.json", False)):
            meta_path = phone_packs_root / folder / fname
            if not meta_path.is_file():
                continue
            try:
                if is_gz:
                    with gzip.open(meta_path, "rt", encoding="utf-8") as fh:
                        raw = json.load(fh)
                else:
                    raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return {
                        str(k): str(v["label"]).strip()
                        for k, v in raw.items()
                        if isinstance(v, dict) and str(v.get("label") or "").strip()
                    }
            except (OSError, ValueError):
                continue
    return {}


def get_transit_picker_data(
    live: LiveCityBundle,
    *,
    max_bus_patterns: int = 80,
) -> tuple[list[TransitStationItem], list[TransitBusPatternItem]]:
    """Return deduplicated CRS84 metro stations and top bus route patterns from live snapshot."""
    # Deduplicate metro stations by lowercase station_name (preferring bare stop_id without ':').
    by_name: dict[str, TransitStationItem] = {}
    for st in live.metro_stations:
        raw_nid = st.get("node_id", -1)
        try:
            nid = int(raw_nid)
        except (TypeError, ValueError):
            continue
        if not (0 <= nid < live.graph.n_nodes):
            continue
        raw_lon = float(st.get("lon", float("nan")))
        raw_lat = float(st.get("lat", float("nan")))
        if not (math.isfinite(raw_lon) and math.isfinite(raw_lat)):
            continue
        sname = str(st.get("station_name", "") or "").strip()
        stop_id = str(st.get("stop_id", "") or "").strip()
        if not sname and not stop_id:
            continue
        label = sname or stop_id
        sid = stop_id or label
        is_ug = bool(st.get("is_underground", False))
        key = label.lower()
        existing = by_name.get(key)
        if existing is None:
            by_name[key] = TransitStationItem(
                id=sid,
                name=label,
                lon=round(raw_lon, 6),
                lat=round(raw_lat, 6),
                underground=is_ug,
            )
        else:
            prefer_new = (":" in existing.id and ":" not in sid) or (
                (":" in existing.id) == (":" in sid) and sid < existing.id
            )
            by_name[key] = TransitStationItem(
                id=sid if prefer_new else existing.id,
                name=existing.name,
                lon=round(raw_lon, 6) if prefer_new else existing.lon,
                lat=round(raw_lat, 6) if prefer_new else existing.lat,
                underground=bool(existing.underground or is_ug),
            )
    metro_items = sorted(by_name.values(), key=lambda x: (x.name.lower(), x.id))

    lim = max(1, int(max_bus_patterns))
    with live.lock:
        cached_bus = live.transit_bus_patterns_cache.get(lim)
    if cached_bus is not None:
        return metro_items, cached_bus

    route_labels = _load_route_meta_labels(live)
    bus_items: list[TransitBusPatternItem] = []
    if (
        live.graph.n_edges > 0
        and live.node_lon is not None
        and live.node_lat is not None
    ):
        bus_eids = np.flatnonzero(live.graph.layer == int(EdgeLayer.BUS_RIDE))
        if bus_eids.size > 0:
            pat_ids = live.graph.route_pattern_id[bus_eids]
            valid_mask = pat_ids >= 0
            bus_eids = bus_eids[valid_mask]
            pat_ids = pat_ids[valid_mask]
            if bus_eids.size > 0:
                uniq_pids, counts = np.unique(pat_ids, return_counts=True)
                order = sorted(
                    range(len(uniq_pids)),
                    key=lambda idx: (-int(counts[idx]), int(uniq_pids[idx])),
                )[:lim]
                wanted = {int(uniq_pids[idx]): int(counts[idx]) for idx in order}
                grouped_eids: dict[int, list[int]] = {pid: [] for pid in wanted}
                for eid, pid in zip(bus_eids.tolist(), pat_ids.tolist()):
                    if pid in grouped_eids:
                        grouped_eids[pid].append(int(eid))
                edge_u, edge_v = _edge_endpoints(live.graph)
                for idx in order:
                    pid = int(uniq_pids[idx])
                    ecount = int(counts[idx])
                    coords = _trace_pattern_coords(
                        grouped_eids[pid], edge_u, edge_v, live.node_lon, live.node_lat
                    )
                    bus_items.append(
                        TransitBusPatternItem(
                            route_pattern_id=str(pid),
                            label=route_labels.get(str(pid), f"Bus #{pid}"),
                            edge_count=ecount,
                            coords=coords,
                        )
                    )
    with live.lock:
        live.transit_bus_patterns_cache[lim] = bus_items
    return metro_items, bus_items


def edge_group_lonlat(
    live: LiveCityBundle,
    edge_ids: list[int],
    *,
    edge_u: np.ndarray | None = None,
    edge_v: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return CRS84 (lon, lat) centroid of unique endpoint nodes for an edge group."""
    if not edge_ids or live.node_lon is None or live.node_lat is None:
        return (0.0, 0.0)
    if edge_u is None or edge_v is None:
        edge_u, edge_v = _edge_endpoints(live.graph)
    eids = np.asarray(edge_ids, dtype=np.int32)
    valid_e = (eids >= 0) & (eids < live.graph.n_edges)
    if not np.any(valid_e):
        return (0.0, 0.0)
    eids = eids[valid_e]
    nodes = np.concatenate([edge_u[eids], edge_v[eids]])
    nodes = nodes[(nodes >= 0) & (nodes < len(live.node_lon))]
    if nodes.size == 0:
        return (0.0, 0.0)
    uniq = np.unique(nodes)
    lons = live.node_lon[uniq]
    lats = live.node_lat[uniq]
    fin = np.isfinite(lons) & np.isfinite(lats)
    if not np.any(fin):
        return (0.0, 0.0)
    return (round(float(np.mean(lons[fin])), 6), round(float(np.mean(lats[fin])), 6))


def criticality_live(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    assumptions_hash: str,
) -> list[CriticalityItem]:
    with live.lock:
        cached = live.criticality_cache.get(assumptions_hash)
    if cached is not None:
        return cached

    _fi, fac_nodes, _n2f = _facility_pool(live, "hospital")
    if fac_nodes.size == 0:
        return []
    valid_hex = live.hex_snap_nodes >= 0
    hex_nodes = live.hex_snap_nodes[valid_hex]
    hex_pop = live.hex_pop[valid_hex]
    limit_s = float(assumptions.hospital_limit_s.value)

    # Precompute separate A3 reverse-CSR mode views once (zero .T/.tocsr() per bridge).
    base_views = tuple(
        build_view_weights(
            live.graph,
            view,
            disabled_edges=None,
            reverse=True,
            slope_cap_pct=float(assumptions.slope_cap_pct.value),
            safety_lit_factor=float(assumptions.safety_lit_factor.value),
            safety_unknown_factor=float(assumptions.safety_unknown_factor.value),
            safety_unlit_factor=float(assumptions.safety_unlit_factor.value),
            steps_multiplier=float(assumptions.steps_multiplier.value),
        )
        for view in (ModeView.VEHICLE, ModeView.WALK_TRANSIT, ModeView.WALK)
    )
    base_best = np.full(live.graph.n_nodes, np.inf, dtype=np.float64)
    for rw in base_views:
        r = route_reverse_multisource(
            live.graph, fac_nodes, rw, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=False
        )
        np.minimum(base_best, r.dist, out=base_best)
    base_hex = base_best[hex_nodes]

    # Rank ALL river_bridge crossings (named first, never truncated at 40).
    br_by_id = {b.id: b for b in live.bridges}
    river_ids = [bid for bid in live.bridge_edge_ids if br_by_id[bid].kind == "river_bridge"]
    eval_ids = river_ids if river_ids else list(live.bridge_edge_ids.keys())
    eval_ids.sort(
        key=lambda bid: (
            1 if br_by_id[bid].name.startswith(("way:", "edge:")) else 0,
            br_by_id[bid].discharge_threshold,
            bid,
        )
    )

    disabled = np.zeros(live.graph.n_edges, dtype=bool)
    rows: list[tuple[float, float, str, float, float]] = []
    scen_best = np.empty(live.graph.n_nodes, dtype=np.float64)
    for bid in eval_ids:
        eids = live.bridge_edge_ids[bid]
        disabled[:] = False
        if eids:
            disabled[np.asarray(eids, dtype=np.int32)] = True
        eff_disabled = propagate_bus_closures(live.graph, disabled)
        mask_csr = eff_disabled[live.graph.rev_pos_to_edge_id]
        scen_best[:] = np.inf
        for bw in base_views:
            masked = bw.copy()
            masked[mask_csr] = np.inf
            r = route_reverse_multisource(
                live.graph, fac_nodes, masked, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=False
            )
            np.minimum(scen_best, r.dist, out=scen_best)
        kpi = compute_kpis(base_hex, scen_best[hex_nodes], hex_pop, limit_s=limit_s, sensitivities_s=())
        delta = 0.0 if math.isnan(kpi.fixed_cohort_delta_s) else kpi.fixed_cohort_delta_s
        rows.append((kpi.people_cut_off, delta, bid, kpi.pct_cut_off, delta))

    rows.sort(key=lambda t: (-t[0], -t[1], t[2]))
    items: list[CriticalityItem] = []
    for rank, (people_cut, _d_sort, bid, pct_cut, delta) in enumerate(rows[:15], start=1):
        b = br_by_id[bid]
        items.append(
            CriticalityItem(
                rank=rank,
                bridge_id=b.id,
                name=resolve_bridge_display_name(b.name, ward_or_area=f"{b.lat:.4f},{b.lon:.4f}"),
                kind=b.kind,
                discharge_threshold=b.discharge_threshold,
                cut_off_pct_if_closed=round(_safe_float(pct_cut * 100.0), 2),
                people_affected=round(_safe_float(people_cut), 1),
                mean_delta_s=round(_safe_float(delta), 1),
                lon=b.lon,
                lat=b.lat,
            )
        )
    with live.lock:
        live.criticality_cache[assumptions_hash] = items
    return items
