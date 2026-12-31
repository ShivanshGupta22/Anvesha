"""Flood-aware point-to-point citizen router backed by the live CSR graph."""

from __future__ import annotations

import math
import threading
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import h3
import numpy as np
from pyproj import Transformer
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from anvexa import MIN_W
from anvexa.api.loader import (
    _disable_blocked_metro_station_edges,
    _disable_closed_underground_metro_edges,
    _load_route_meta_labels,
    _resolve_manual_edges,
    closed_underground_metro_stations,
)
from anvexa.api.place_search import _haversine_m, _point_in_polygon
from anvexa.api.schemas import (
    CitizenPointRouteRequest,
    CitizenPointRouteResponse,
    CrowdingLevel,
    FacilityItem,
    RedZoneContext,
    RedZoneTrigger,
    RouteLeg,
)
from anvexa.config import AssumptionsConfig
from anvexa.flood.scenarios import build_flood_closure_mask
from anvexa.graph.csr_engine import GraphBundle, build_view_weights, csr_matrix_view, propagate_bus_closures
from anvexa.graph.multimodal import EdgeFlag, EdgeLayer, ModeView, NodeKind

if TYPE_CHECKING:
    from anvexa.api.loader import LiveCityBundle

PRIVACY_NOTE = "Coordinates are not stored or logged."
_CLOSED_ASSET_RADIUS_M = 120.0
_SNAP_K = 16
_DARK_MULT_WELL_LIT = 3.5
_DARK_MULT_DEFAULT = 1.4
_CROWDED_BASE_MULT = 1.6
_VALID_CROWDING: frozenset[str] = frozenset({"green", "amber", "red"})
_ROUTE_NODE_KINDS: frozenset[int] = frozenset({int(NodeKind.ROUTE_STOP), int(NodeKind.ROUTE_STATION)})

# Parity table matching frontend/public/worker_router.js RIDER_PROFILES.
# nonMainMult is intentionally omitted in v1 (EdgeFlag has no MAIN_ROAD bit).
RIDER_PROFILE_PARAMS: dict[str, dict[str, Any]] = {
    "fastest": {
        "step_free": False,
        "max_slope_pct": 8.0,
        "well_lit_safe": False,
        "unlit_mult": 1.0,
        "unknown_lit_mult": 1.0,
        "walk_mult": 1.0,
        "transfer_mult": 1.0,
        "board_penalty_s": 0.0,
        "amber_mult": 1.0,
        "red_mult": 1.0,
    },
    "step_free": {
        "step_free": True,
        "max_slope_pct": 8.0,
        "well_lit_safe": False,
        "unlit_mult": 1.0,
        "unknown_lit_mult": 1.0,
        "walk_mult": 1.0,
        "transfer_mult": 1.0,
        "board_penalty_s": 0.0,
        "amber_mult": 1.0,
        "red_mult": 1.0,
    },
    "safety_proxy": {
        "step_free": False,
        "max_slope_pct": 8.0,
        "well_lit_safe": True,
        "unlit_mult": 3.5,
        "unknown_lit_mult": 1.6,
        "walk_mult": 1.0,
        "transfer_mult": 1.0,
        "board_penalty_s": 0.0,
        "amber_mult": 1.0,
        "red_mult": 1.0,
    },
    "woman": {
        "step_free": False,
        "max_slope_pct": 8.0,
        "well_lit_safe": True,
        "unlit_mult": 4.0,
        "unknown_lit_mult": 1.25,
        "walk_mult": 1.0,
        "transfer_mult": 1.3,
        "board_penalty_s": 0.0,
        "amber_mult": 1.15,
        "red_mult": 1.5,
    },
    "senior": {
        "step_free": True,
        "max_slope_pct": 5.0,
        "well_lit_safe": False,
        "unlit_mult": 1.0,
        "unknown_lit_mult": 1.0,
        "walk_mult": 1.35,
        "transfer_mult": 1.35,
        "board_penalty_s": 120.0,
        "amber_mult": 1.3,
        "red_mult": 2.0,
    },
    "pregnant": {
        "step_free": True,
        "max_slope_pct": 4.0,
        "well_lit_safe": False,
        "unlit_mult": 1.0,
        "unknown_lit_mult": 1.0,
        "walk_mult": 1.4,
        "transfer_mult": 1.4,
        "board_penalty_s": 150.0,
        "amber_mult": 1.6,
        "red_mult": 3.5,
    },
    "child": {
        "step_free": True,
        "max_slope_pct": 6.0,
        "well_lit_safe": True,
        "unlit_mult": 2.2,
        "unknown_lit_mult": 1.0,
        "walk_mult": 1.2,
        "transfer_mult": 1.25,
        "board_penalty_s": 60.0,
        "amber_mult": 1.25,
        "red_mult": 2.2,
    },
    "wheelchair": {
        "step_free": True,
        "max_slope_pct": 5.0,
        "well_lit_safe": False,
        "unlit_mult": 1.0,
        "unknown_lit_mult": 1.0,
        "walk_mult": 1.15,
        "transfer_mult": 1.2,
        "board_penalty_s": 60.0,
        "amber_mult": 1.2,
        "red_mult": 1.8,
    },
}

_KDTREE_CACHE: weakref.WeakKeyDictionary[Any, tuple[int, cKDTree]] = weakref.WeakKeyDictionary()
_ROUTE_LABELS_CACHE: weakref.WeakKeyDictionary[Any, dict[str, str]] = weakref.WeakKeyDictionary()
_TRANSFORMER_LOCAL = threading.local()
_STEPS_AVOIDED_SEM = threading.Semaphore(1)


def _get_kdtree(live: LiveCityBundle) -> cKDTree:
    with live.lock:
        try:
            cached = _KDTREE_CACHE.get(live)
        except TypeError:
            cached = None
        if cached is not None and cached[0] == live.graph.n_nodes:
            return cached[1]
        tree = cKDTree(live.graph.node_xy)
        try:
            _KDTREE_CACHE[live] = (live.graph.n_nodes, tree)
        except TypeError:
            pass
        return tree


def _get_route_labels(live: LiveCityBundle) -> dict[str, str]:
    with live.lock:
        try:
            cached = _ROUTE_LABELS_CACHE.get(live)
        except TypeError:
            cached = None
        if cached is not None:
            return cached
        labels = _load_route_meta_labels(live)
        try:
            _ROUTE_LABELS_CACHE[live] = labels
        except TypeError:
            pass
        return labels


def _to_graph_xy(live: LiveCityBundle, lon: float, lat: float) -> tuple[float, float]:
    crs_epsg = getattr(live, "crs_epsg", None)
    if crs_epsg is None:
        return float(lon), float(lat)
    code = int(crs_epsg)
    fwd_map: dict[int, Transformer] | None = getattr(_TRANSFORMER_LOCAL, "fwd", None)
    if fwd_map is None:
        fwd_map = {}
        _TRANSFORMER_LOCAL.fwd = fwd_map
    tr = fwd_map.get(code)
    if tr is None:
        tr = Transformer.from_crs("OGC:CRS84", code, always_xy=True)
        fwd_map[code] = tr
    x, y = tr.transform(float(lon), float(lat))
    return float(x), float(y)


def _node_lonlat(live: LiveCityBundle, node_id: int) -> tuple[float, float]:
    node_lon = getattr(live, "node_lon", None)
    node_lat = getattr(live, "node_lat", None)
    if (
        node_lon is not None
        and node_lat is not None
        and 0 <= node_id < len(node_lon)
        and 0 <= node_id < len(node_lat)
    ):
        return round(float(node_lon[node_id]), 6), round(float(node_lat[node_id]), 6)
    x = float(live.graph.node_xy[node_id, 0])
    y = float(live.graph.node_xy[node_id, 1])
    crs_epsg = getattr(live, "crs_epsg", None)
    if crs_epsg is None:
        return round(x, 6), round(y, 6)
    code = int(crs_epsg)
    inv_map: dict[int, Transformer] | None = getattr(_TRANSFORMER_LOCAL, "inv", None)
    if inv_map is None:
        inv_map = {}
        _TRANSFORMER_LOCAL.inv = inv_map
    tr = inv_map.get(code)
    if tr is None:
        tr = Transformer.from_crs(code, "OGC:CRS84", always_xy=True)
        inv_map[code] = tr
    lon, lat = tr.transform(x, y)
    return round(float(lon), 6), round(float(lat), 6)


def _normalize_crowding(raw: Any) -> CrowdingLevel | None:
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if val in _VALID_CROWDING:
        return val  # type: ignore[return-value]
    return None


def _build_crowding_pid_map(crowding_by_pattern: dict[str, str]) -> dict[int, CrowdingLevel]:
    out: dict[int, CrowdingLevel] = {}
    for raw_pid, raw_lvl in crowding_by_pattern.items():
        norm_pid = str(raw_pid).strip().removeprefix("pattern:")
        if not norm_pid.isdigit():
            continue
        lvl = _normalize_crowding(raw_lvl)
        if lvl is not None:
            out[int(norm_pid)] = lvl
    return out


def build_citizen_point_weights(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    *,
    disabled_edges: np.ndarray,
    profile: str,
    travel_mode: str,
    crowding_by_pattern: dict[str, str],
    local_dark_way_ids: list[int],
    local_crowded_way_ids: list[int],
) -> np.ndarray:
    """Return float64 forward-CSR weights aligned to ``live.graph.edge_id_of_csr_pos``."""
    del assumptions  # Profile multipliers intentionally match worker_router.js RIDER_PROFILES.
    cfg = RIDER_PROFILE_PARAMS.get(profile, RIDER_PROFILE_PARAMS["fastest"])
    view = ModeView.VEHICLE if travel_mode == "vehicle" else ModeView.WALK_TRANSIT
    g: GraphBundle = live.graph

    weights = build_view_weights(
        g,
        view,
        disabled_edges=disabled_edges,
        reverse=False,
        step_free=bool(cfg["step_free"]),
        slope_cap_pct=float(cfg["max_slope_pct"]),
        safety_mode=bool(cfg["well_lit_safe"]),
        safety_lit_factor=1.0,
        safety_unknown_factor=float(cfg["unknown_lit_mult"]),
        safety_unlit_factor=float(cfg["unlit_mult"]),
        steps_multiplier=1.0,
    )

    if view is not ModeView.WALK_TRANSIT or weights.size == 0:
        return weights

    # build_view_weights(..., reverse=False) returns weights indexed by forward CSR position.
    eids = g.edge_id_of_csr_pos
    layers = g.layer[eids]
    finite = np.isfinite(weights)

    walk_mult = float(cfg["walk_mult"])
    if walk_mult != 1.0:
        walk_mask = (layers == int(EdgeLayer.WALK)) & finite
        if np.any(walk_mask):
            weights[walk_mask] = np.maximum(MIN_W, weights[walk_mask] * walk_mult)

    transfer_mult = float(cfg["transfer_mult"])
    if transfer_mult != 1.0:
        transfer_mask = (layers == int(EdgeLayer.TRANSFER)) & finite
        if np.any(transfer_mask):
            weights[transfer_mask] = np.maximum(MIN_W, weights[transfer_mask] * transfer_mult)

    board_penalty_s = float(cfg["board_penalty_s"])
    if board_penalty_s > 0.0:
        board_mask = (layers == int(EdgeLayer.BOARD)) & finite
        if np.any(board_mask):
            weights[board_mask] = np.maximum(MIN_W, weights[board_mask] + board_penalty_s)

    is_walk_like = ((layers == int(EdgeLayer.WALK)) | (layers == int(EdgeLayer.TRANSFER))) & finite
    if local_dark_way_ids and np.any(is_walk_like):
        dark_ids = np.array(sorted({int(w) for w in local_dark_way_ids if int(w) > 0}), dtype=np.int64)
        if dark_ids.size > 0:
            dark_mult = _DARK_MULT_WELL_LIT if bool(cfg["well_lit_safe"]) else _DARK_MULT_DEFAULT
            dark_mask = is_walk_like & np.isin(g.osm_way_id[eids], dark_ids)
            if np.any(dark_mask):
                weights[dark_mask] = np.maximum(MIN_W, weights[dark_mask] * dark_mult)

    if local_crowded_way_ids and np.any(is_walk_like):
        crowd_ids = np.array(sorted({int(w) for w in local_crowded_way_ids if int(w) > 0}), dtype=np.int64)
        if crowd_ids.size > 0:
            crowd_mult = _CROWDED_BASE_MULT * float(cfg["amber_mult"])
            crowd_mask = is_walk_like & np.isin(g.osm_way_id[eids], crowd_ids)
            if np.any(crowd_mask):
                weights[crowd_mask] = np.maximum(MIN_W, weights[crowd_mask] * crowd_mult)

    amber_mult = float(cfg["amber_mult"])
    red_mult = float(cfg["red_mult"])
    if crowding_by_pattern and (amber_mult > 1.0 or red_mult > 1.0):
        pid_crowding = _build_crowding_pid_map(crowding_by_pattern)
        amber_pids = [pid for pid, lvl in pid_crowding.items() if lvl == "amber" and amber_mult > 1.0]
        red_pids = [pid for pid, lvl in pid_crowding.items() if lvl == "red" and red_mult > 1.0]
        is_ride = ((layers == int(EdgeLayer.BUS_RIDE)) | (layers == int(EdgeLayer.METRO_RIDE))) & finite
        if np.any(is_ride):
            rpids = g.route_pattern_id[eids]
            if amber_pids:
                sel = is_ride & np.isin(rpids, np.array(amber_pids, dtype=np.int32))
                if np.any(sel):
                    weights[sel] = np.maximum(MIN_W, weights[sel] * amber_mult)
            if red_pids:
                sel = is_ride & np.isin(rpids, np.array(red_pids, dtype=np.int32))
                if np.any(sel):
                    weights[sel] = np.maximum(MIN_W, weights[sel] * red_mult)

    return weights


def _build_disabled_mask(
    live: LiveCityBundle,
    req: CitizenPointRouteRequest,
    *,
    stage_m: float,
    blocked_bridge_ids: list[str],
    blocked_edge_ids: list[int],
    override_open_bridge_ids: list[str],
    blocked_route_pattern_ids: list[str],
    blocked_station_ids: list[str],
) -> tuple[np.ndarray, list[str]]:
    manual_edges = _resolve_manual_edges(
        live,
        blocked_bridge_ids,
        [str(x) for x in blocked_edge_ids],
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
    closed_ug_metro = _disable_closed_underground_metro_edges(live, disabled, stage_m)
    matched_st, matched_ug_st = _disable_blocked_metro_station_edges(live, disabled, blocked_station_ids)
    all_closed_metro = sorted(set(closed_ug_metro) | set(matched_ug_st) | set(matched_st))
    if req.local_closed_way_ids:
        n_edges = live.graph.n_edges
        local_eids: list[int] = []
        for raw_wid in req.local_closed_way_ids:
            for eid in live.way_to_edges.get(int(raw_wid), ()):
                if 0 <= eid < n_edges:
                    local_eids.append(eid)
        if local_eids:
            disabled[local_eids] = True
    return disabled, all_closed_metro


def _build_edge_in_has_finite(g: GraphBundle, weights: np.ndarray) -> np.ndarray:
    has_in = np.zeros(g.n_nodes, dtype=bool)
    finite_pos = np.flatnonzero(np.isfinite(weights))
    if finite_pos.size > 0:
        has_in[g.indices[finite_pos]] = True
    return has_in


def _snap_node(
    live: LiveCityBundle,
    tree: cKDTree,
    weights: np.ndarray,
    disabled: np.ndarray,
    has_in_finite: np.ndarray,
    lon: float,
    lat: float,
    *,
    prefer_outgoing: bool,
    freeze_if_flooded: bool = False,
) -> int:
    g = live.graph
    if g.n_nodes == 0:
        return -1
    qx, qy = _to_graph_xy(live, lon, lat)
    k = min(_SNAP_K, g.n_nodes)
    _dists, raw_idx = tree.query([qx, qy], k=k)
    candidates = [int(i) for i in np.atleast_1d(raw_idx).tolist() if 0 <= int(i) < g.n_nodes]
    if not candidates:
        return -1

    def _has_out(nid: int) -> bool:
        s0, s1 = int(g.indptr[nid]), int(g.indptr[nid + 1])
        return s1 > s0 and bool(np.any(np.isfinite(weights[s0:s1])))

    def _has_in(nid: int) -> bool:
        return bool(has_in_finite[nid])

    def _has_any(nid: int) -> bool:
        return _has_out(nid) or _has_in(nid)

    def _is_physical(nid: int) -> bool:
        return int(g.node_kind[nid]) not in _ROUTE_NODE_KINDS

    if freeze_if_flooded:
        nearest_phys = next((nid for nid in candidates if _is_physical(nid)), candidates[0])
        if _all_incident_edges_disabled(g, disabled, nearest_phys):
            return nearest_phys

    primary = _has_out if prefer_outgoing else _has_in
    for nid in candidates:
        if _is_physical(nid) and primary(nid):
            return nid
    for nid in candidates:
        if _is_physical(nid) and _has_any(nid):
            return nid
    for nid in candidates:
        if primary(nid):
            return nid
    for nid in candidates:
        if _has_any(nid):
            return nid
    for nid in candidates:
        if _is_physical(nid):
            return nid
    return candidates[0]


def _reconstruct_node_and_edge_path(
    g: GraphBundle,
    weights: np.ndarray,
    disabled: np.ndarray,
    pred: np.ndarray,
    start_node: int,
    target_node: int,
) -> tuple[list[int], list[int], list[float]] | None:
    if start_node == target_node:
        return [start_node], [], []
    if not (0 <= target_node < g.n_nodes):
        return None
    rev_nodes: list[int] = []
    cur = target_node
    for _ in range(g.n_nodes + 1):
        rev_nodes.append(cur)
        if cur == start_node:
            break
        nxt = int(pred[cur])
        if nxt < 0:
            return None
        cur = nxt
    else:
        return None
    rev_nodes.reverse()
    if rev_nodes[0] != start_node:
        return None

    edge_path: list[int] = []
    edge_weights: list[float] = []
    for i in range(len(rev_nodes) - 1):
        u = rev_nodes[i]
        v = rev_nodes[i + 1]
        best_eid = -1
        best_w = math.inf
        s0, s1 = int(g.indptr[u]), int(g.indptr[u + 1])
        for pos in range(s0, s1):
            if int(g.indices[pos]) != v:
                continue
            eid = int(g.edge_id_of_csr_pos[pos])
            if disabled[eid]:
                continue
            w = float(weights[pos])
            if math.isfinite(w) and w < best_w:
                best_w = w
                best_eid = eid
        if best_eid < 0:
            return None
        edge_path.append(best_eid)
        edge_weights.append(best_w)
    return rev_nodes, edge_path, edge_weights


def _classify_edge_leg(
    g: GraphBundle,
    eid: int,
    edge_path: list[int],
    pos: int,
    route_labels: dict[str, str],
) -> tuple[str, int | None, str | None]:
    lyr = int(g.layer[eid])
    rpid_raw = int(g.route_pattern_id[eid])
    rpid = rpid_raw if rpid_raw >= 0 else None
    if lyr == int(EdgeLayer.VEHICLE):
        return "vehicle", None, None
    if lyr == int(EdgeLayer.BUS_RIDE):
        label = route_labels.get(str(rpid)) if rpid is not None else None
        return "bus", rpid, label
    if lyr == int(EdgeLayer.METRO_RIDE):
        label = route_labels.get(str(rpid)) if rpid is not None else None
        return "metro", rpid, label
    if lyr == int(EdgeLayer.TRANSFER):
        return "transfer", None, None
    if lyr in (int(EdgeLayer.BOARD), int(EdgeLayer.ALIGHT)):
        mode: str | None = None
        eff_rpid = rpid
        neighbor_pos = pos + 1 if lyr == int(EdgeLayer.BOARD) else pos - 1
        if 0 <= neighbor_pos < len(edge_path):
            ne = edge_path[neighbor_pos]
            nlyr = int(g.layer[ne])
            if nlyr == int(EdgeLayer.BUS_RIDE):
                mode = "bus"
            elif nlyr == int(EdgeLayer.METRO_RIDE):
                mode = "metro"
            if mode is not None and eff_rpid is None:
                nrpid = int(g.route_pattern_id[ne])
                eff_rpid = nrpid if nrpid >= 0 else None
        if mode in ("bus", "metro"):
            label = route_labels.get(str(eff_rpid)) if eff_rpid is not None else None
            return mode, eff_rpid, label
        return "transfer", eff_rpid, None
    return "walk", None, None


def _build_legs(
    live: LiveCityBundle,
    node_path: list[int],
    edge_path: list[int],
    edge_weights: list[float],
    pid_crowding: dict[int, CrowdingLevel],
) -> tuple[list[RouteLeg], int, int]:
    g = live.graph
    needs_labels = any(
        int(g.layer[e]) in (int(EdgeLayer.BUS_RIDE), int(EdgeLayer.METRO_RIDE))
        for e in edge_path
    )
    route_labels = _get_route_labels(live) if needs_labels else {}

    legs: list[RouteLeg] = []
    total_slope_unknown = 0
    total_steps = 0
    coords_by_node = [_node_lonlat(live, nid) for nid in node_path]

    for i, eid in enumerate(edge_path):
        w = edge_weights[i]
        mode, rpid, rlabel = _classify_edge_leg(g, eid, edge_path, i, route_labels)
        lyr = int(g.layer[eid])
        is_walk_like = lyr in (int(EdgeLayer.WALK), int(EdgeLayer.TRANSFER))
        slope_inc = 1 if (is_walk_like and math.isnan(float(g.slope_pct[eid]))) else 0
        steps_inc = 1 if (is_walk_like and (int(g.flags[eid]) & int(EdgeFlag.STEPS)) != 0) else 0
        total_slope_unknown += slope_inc
        total_steps += steps_inc

        cr: CrowdingLevel | None = pid_crowding.get(rpid) if (rpid is not None and mode in ("bus", "metro")) else None
        u_coord = coords_by_node[i]
        v_coord = coords_by_node[i + 1]

        prev = legs[-1] if legs else None
        if prev is not None and prev.mode == mode and prev.routePatternId == rpid:
            prev.timeS += w
            prev.edgeCount += 1
            prev.slopeUnknownEdges += slope_inc
            prev.stepsCount += steps_inc
            if cr is not None and (
                prev.crowding is None
                or cr == "red"
                or (cr == "amber" and prev.crowding == "green")
            ):
                prev.crowding = cr
            if prev.coords is not None:
                prev.coords.append(v_coord)
        else:
            legs.append(
                RouteLeg(
                    mode=mode,  # type: ignore[arg-type]
                    timeS=w,
                    edgeCount=1,
                    routePatternId=rpid,
                    routeLabel=rlabel,
                    slopeUnknownEdges=slope_inc,
                    stepsCount=steps_inc,
                    crowding=cr,
                    coords=[u_coord, v_coord],
                )
            )
    return legs, total_slope_unknown, total_steps


def _red_hex_lookup(
    live: LiveCityBundle,
    cut_off_hex_ids: Sequence[str],
) -> tuple[dict[int, set[str]], list[Any], dict[str, str]]:
    cut_off_set = {hx for hx in cut_off_hex_ids if hx}
    real_by_res: dict[int, set[str]] = {}
    synthetic_ids: set[str] = set()
    hex_ward_map: dict[str, str] = {}
    for hid, ward in zip(live.hex_ids, live.hex_wards):
        if hid and ward:
            hex_ward_map[hid] = ward
    for hz in live.hex_zones:
        if hz.hex_id and hz.ward:
            hex_ward_map.setdefault(hz.hex_id, hz.ward)
    for hx in cut_off_set:
        if h3.is_valid_cell(hx):
            real_by_res.setdefault(h3.get_resolution(hx), set()).add(hx)
        else:
            synthetic_ids.add(hx)
    synthetic_zones = [
        hz for hz in live.hex_zones if hz.hex_id in synthetic_ids and len(hz.polygon) >= 3
    ]
    return real_by_res, synthetic_zones, hex_ward_map


def _find_red_hex_at(
    lat: float,
    lon: float,
    real_by_res: dict[int, set[str]],
    synthetic_zones: list[Any],
    hex_ward_map: dict[str, str],
) -> tuple[str | None, str | None]:
    for res, hset in real_by_res.items():
        try:
            cell = h3.latlng_to_cell(lat, lon, res)
        except Exception:
            continue
        if cell in hset:
            return cell, hex_ward_map.get(cell)
    for hz in synthetic_zones:
        if _point_in_polygon(lon, lat, hz.polygon):
            return hz.hex_id, hz.ward or hex_ward_map.get(hz.hex_id)
    return None, None


def _sum_path_distance_m(
    g: GraphBundle,
    path_coords: Sequence[tuple[float, float]],
    edge_path: Sequence[int],
) -> float:
    total = 0.0
    for i, eid in enumerate(edge_path):
        lm = float(g.len_m[eid])
        if math.isfinite(lm) and lm > 0.0:
            total += lm
        elif i + 1 < len(path_coords):
            u_lon, u_lat = path_coords[i]
            v_lon, v_lat = path_coords[i + 1]
            total += _haversine_m(u_lat, u_lon, v_lat, v_lon)
    return total


def _all_incident_edges_disabled(g: GraphBundle, disabled: np.ndarray, node_id: int) -> bool:
    if not (0 <= node_id < g.n_nodes):
        return False
    s0, s1 = int(g.indptr[node_id]), int(g.indptr[node_id + 1])
    r0, r1 = int(g.rev_indptr[node_id]), int(g.rev_indptr[node_id + 1])
    if s1 <= s0 and r1 <= r0:
        return False
    if s1 > s0 and not bool(np.all(disabled[g.edge_id_of_csr_pos[s0:s1]])):
        return False
    if r1 > r0 and not bool(np.all(disabled[g.rev_pos_to_edge_id[r0:r1]])):
        return False
    return True


def _check_dest_closed_or_flooded(
    live: LiveCityBundle,
    *,
    dest_lat: float,
    dest_lon: float,
    dest_node: int,
    stage_m: float,
    disabled: np.ndarray,
    open_facilities: list[FacilityItem] | None,
    blocked_station_ids: list[str],
    closed_ug_metro: list[str],
) -> tuple[bool, str | None]:
    if open_facilities is not None:
        open_ids = {f.id for f in open_facilities}
        for fac in live.facilities:
            if fac.id not in open_ids:
                if _haversine_m(dest_lat, dest_lon, float(fac.lat), float(fac.lon)) <= _CLOSED_ASSET_RADIUS_M:
                    return True, f"Destination near closed facility: {fac.name}"
    else:
        for i, fac in enumerate(live.facilities):
            fhand = float(live.fac_hand_m[i]) if i < len(live.fac_hand_m) else float("nan")
            flooded = stage_m > 0.0 and math.isfinite(fhand) and fhand <= stage_m
            if (not fac.open) or flooded:
                if _haversine_m(dest_lat, dest_lon, float(fac.lat), float(fac.lon)) <= _CLOSED_ASSET_RADIUS_M:
                    return True, f"Destination near closed facility: {fac.name}"

    closed_st_lower = {s.strip().lower() for s in blocked_station_ids if s and s.strip()}
    closed_ug_lower = {s.strip().lower() for s in closed_ug_metro if s and s.strip()}
    for st in live.metro_stations:
        st_lat = float(st.get("lat", float("nan")))
        st_lon = float(st.get("lon", float("nan")))
        if not (math.isfinite(st_lat) and math.isfinite(st_lon)):
            continue
        sname = str(st.get("station_name") or "").strip()
        stop_name = str(st.get("stop_name") or "").strip()
        stop_id = str(st.get("stop_id") or "").strip()
        matched_ug = str(st.get("matched_underground_name") or "").strip()
        nid_str = str(st.get("node_id", ""))
        keys = {k.lower() for k in (sname, stop_name, stop_id, matched_ug, nid_str) if k}
        is_ug_closed = bool(st.get("is_underground", False)) and bool(
            {sname.lower(), matched_ug.lower()} & closed_ug_lower
        )
        is_manual_closed = bool(keys & closed_st_lower)
        if is_ug_closed or is_manual_closed:
            if _haversine_m(dest_lat, dest_lon, st_lat, st_lon) <= _CLOSED_ASSET_RADIUS_M:
                label = sname or matched_ug or stop_name or stop_id or "station"
                return True, f"Destination near closed Metro station: {label}"

    for br in getattr(live, "bridges", ()):
        if not (math.isfinite(float(br.lat)) and math.isfinite(float(br.lon))):
            continue
        if _haversine_m(dest_lat, dest_lon, float(br.lat), float(br.lon)) > _CLOSED_ASSET_RADIUS_M:
            continue
        br_eids = _resolve_manual_edges(live, [br.id], [])
        if br_eids:
            valid_eids = [eid for eid in br_eids if 0 <= eid < live.graph.n_edges]
            if valid_eids and bool(np.all(disabled[valid_eids])):
                return True, f"Destination near closed/flooded bridge: {br.name or br.id}"

    if _all_incident_edges_disabled(live.graph, disabled, dest_node):
        return True, "All road/path connections to this destination are flooded or closed."

    return False, None


def _count_suspended_bus_routes(g: GraphBundle, disabled: np.ndarray) -> int:
    if g.n_edges == 0 or not np.any(disabled):
        return 0
    eff = propagate_bus_closures(g, disabled)
    sel = (g.layer == int(EdgeLayer.BUS_RIDE)) & (g.route_pattern_id >= 0) & eff
    if not np.any(sel):
        return 0
    return int(np.unique(g.route_pattern_id[sel]).size)


def _count_steps_avoided(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    *,
    disabled: np.ndarray,
    profile_cfg: dict[str, Any],
    travel_mode: str,
    start_node: int,
    dest_node: int,
    path_steps: int,
) -> int:
    if not bool(profile_cfg["step_free"]) or travel_mode == "vehicle":
        return 0
    if not _STEPS_AVOIDED_SEM.acquire(blocking=False):
        return 0
    try:
        fast_weights = build_citizen_point_weights(
            live,
            assumptions,
            disabled_edges=disabled,
            profile="fastest",
            travel_mode=travel_mode,
            crowding_by_pattern={},
            local_dark_way_ids=[],
            local_crowded_way_ids=[],
        )
        fast_dist, fast_pred = dijkstra(
            csr_matrix_view(live.graph, fast_weights, reverse=False),
            directed=True,
            indices=start_node,
            return_predecessors=True,
        )
        if not np.isfinite(fast_dist[dest_node]):
            return 0
        recon = _reconstruct_node_and_edge_path(live.graph, fast_weights, disabled, fast_pred, start_node, dest_node)
        if recon is None:
            return 0
        _, fast_edges, _ = recon
        fast_steps = sum(
            1
            for eid in fast_edges
            if int(live.graph.layer[eid]) in (int(EdgeLayer.WALK), int(EdgeLayer.TRANSFER))
            and (int(live.graph.flags[eid]) & int(EdgeFlag.STEPS)) != 0
        )
        return max(0, fast_steps - path_steps)
    finally:
        _STEPS_AVOIDED_SEM.release()


def route_citizen_point_to_point(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    *,
    req: CitizenPointRouteRequest,
    published_stage_m: float,
    published_discharge_cusecs: float,
    published_blocked_bridge_ids: list[str],
    published_blocked_edge_ids: list[int],
    published_override_open_bridge_ids: list[str],
    published_blocked_route_pattern_ids: list[str],
    published_blocked_station_ids: list[str],
    published_crowding_by_pattern: dict[str, str],
    published_cut_off_hex_ids: list[str],
    published_open_facilities: list[FacilityItem] | None,
    published_at: str | None,
    assumptions_hash: str,
) -> CitizenPointRouteResponse:
    """Route a citizen between arbitrary WGS84 origin and destination under published closures."""
    g = live.graph
    stage_m = float(published_stage_m)
    discharge_i = int(round(float(published_discharge_cusecs)))
    closed_bridge_count = len({b for b in published_blocked_bridge_ids if b})
    override_open_count = len({b for b in published_override_open_bridge_ids if b})
    profile_cfg = RIDER_PROFILE_PARAMS.get(req.profile, RIDER_PROFILE_PARAMS["fastest"])

    disabled, closed_ug_metro = _build_disabled_mask(
        live,
        req,
        stage_m=stage_m,
        blocked_bridge_ids=published_blocked_bridge_ids,
        blocked_edge_ids=published_blocked_edge_ids,
        override_open_bridge_ids=published_override_open_bridge_ids,
        blocked_route_pattern_ids=published_blocked_route_pattern_ids,
        blocked_station_ids=published_blocked_station_ids,
    )

    weights = build_citizen_point_weights(
        live,
        assumptions,
        disabled_edges=disabled,
        profile=req.profile,
        travel_mode=req.travel_mode,
        crowding_by_pattern=published_crowding_by_pattern,
        local_dark_way_ids=req.local_dark_way_ids,
        local_crowded_way_ids=req.local_crowded_way_ids,
    )

    common_meta: dict[str, Any] = {
        "travel_mode": req.travel_mode,
        "profile": req.profile,
        "published_at": published_at,
        "stage_m": stage_m,
        "discharge_cusecs": discharge_i,
        "closed_bridge_count": closed_bridge_count,
        "override_open_count": override_open_count,
        "assumptions_hash": assumptions_hash,
        "privacy_note": PRIVACY_NOTE,
    }

    if g.n_nodes == 0:
        return CitizenPointRouteResponse(
            status="unreachable",
            found=False,
            reached_destination=False,
            reason="Routing graph is empty.",
            **common_meta,
        )

    tree = _get_kdtree(live)
    has_in_finite = _build_edge_in_has_finite(g, weights)
    start_node = _snap_node(
        live,
        tree,
        weights,
        disabled,
        has_in_finite,
        req.origin_lon,
        req.origin_lat,
        prefer_outgoing=True,
        freeze_if_flooded=True,
    )
    dest_node = _snap_node(
        live,
        tree,
        weights,
        disabled,
        has_in_finite,
        req.dest_lon,
        req.dest_lat,
        prefer_outgoing=False,
        freeze_if_flooded=True,
    )
    if start_node < 0 or dest_node < 0:
        return CitizenPointRouteResponse(
            status="unreachable",
            found=False,
            reached_destination=False,
            reason="Could not snap origin or destination to the routing graph.",
            **common_meta,
        )

    start_lon, start_lat = _node_lonlat(live, start_node)
    dest_lon, dest_lat = _node_lonlat(live, dest_node)
    origin_snap_m = round(_haversine_m(req.origin_lat, req.origin_lon, start_lat, start_lon), 1)
    dest_snap_m = round(_haversine_m(req.dest_lat, req.dest_lon, dest_lat, dest_lon), 1)
    common_meta["origin_snap_m"] = origin_snap_m
    common_meta["dest_snap_m"] = dest_snap_m

    # Uncapped forward Dijkstra so heavy rider penalties never cause false "partial" results.
    if start_node == dest_node:
        dist = np.full(g.n_nodes, np.inf, dtype=np.float64)
        dist[start_node] = 0.0
        pred = np.full(g.n_nodes, -9999, dtype=np.int32)
    else:
        dist, pred = dijkstra(
            csr_matrix_view(g, weights, reverse=False),
            directed=True,
            indices=start_node,
            return_predecessors=True,
        )

    dest_reachable = bool(np.isfinite(dist[dest_node]))
    recon = (
        _reconstruct_node_and_edge_path(g, weights, disabled, pred, start_node, dest_node)
        if dest_reachable
        else None
    )
    if dest_reachable and recon is None:
        dest_reachable = False

    # Red-zone & closed-destination inspection
    real_by_res, synthetic_zones, hex_ward_map = _red_hex_lookup(live, published_cut_off_hex_ids)
    origin_hex_id, origin_ward = _find_red_hex_at(
        req.origin_lat, req.origin_lon, real_by_res, synthetic_zones, hex_ward_map
    )
    dest_hex_id, dest_ward = _find_red_hex_at(
        req.dest_lat, req.dest_lon, real_by_res, synthetic_zones, hex_ward_map
    )
    origin_in_red_zone = origin_hex_id is not None
    dest_in_red_zone = dest_hex_id is not None

    dest_closed_or_flooded, closed_reason = _check_dest_closed_or_flooded(
        live,
        dest_lat=req.dest_lat,
        dest_lon=req.dest_lon,
        dest_node=dest_node,
        stage_m=stage_m,
        disabled=disabled,
        open_facilities=published_open_facilities,
        blocked_station_ids=published_blocked_station_ids,
        closed_ug_metro=closed_ug_metro,
    )

    crossed_red_wards_set: list[str] = []
    seen_wards: set[str] = set()
    first_entered_hex: str | None = None
    first_entered_ward: str | None = None
    path_enters_red_zone = False
    path_crosses_red_zone = origin_in_red_zone or dest_in_red_zone

    if origin_in_red_zone and origin_ward and origin_ward not in seen_wards:
        seen_wards.add(origin_ward)
        crossed_red_wards_set.append(origin_ward)

    if recon is not None:
        node_path, _, _ = recon
        for nid in node_path:
            nlon, nlat = _node_lonlat(live, nid)
            hid, hward = _find_red_hex_at(nlat, nlon, real_by_res, synthetic_zones, hex_ward_map)
            if hid is not None:
                path_crosses_red_zone = True
                if hward and hward not in seen_wards:
                    seen_wards.add(hward)
                    crossed_red_wards_set.append(hward)
                if hid != origin_hex_id:
                    path_enters_red_zone = True
                    if first_entered_hex is None:
                        first_entered_hex = hid
                        first_entered_ward = hward

    if dest_in_red_zone and dest_ward and dest_ward not in seen_wards:
        seen_wards.add(dest_ward)
        crossed_red_wards_set.append(dest_ward)

    if not req.allow_red_zone and (dest_in_red_zone or dest_closed_or_flooded or path_enters_red_zone):
        trigger: RedZoneTrigger
        ctx_hex: str | None
        ctx_ward: str | None
        ctx_reason: str | None = None
        if dest_in_red_zone:
            trigger = "dest_red_zone"
            ctx_hex = dest_hex_id
            ctx_ward = dest_ward
            ctx_reason = closed_reason or "Destination is inside a cut-off / red zone."
        elif dest_closed_or_flooded:
            trigger = "dest_closed_or_flooded"
            ctx_hex = dest_hex_id
            ctx_ward = dest_ward
            ctx_reason = closed_reason
        else:
            trigger = "path_enters_red_zone"
            ctx_hex = first_entered_hex
            ctx_ward = first_entered_ward
            ctx_reason = "Shortest available route enters a cut-off / red zone."

        return CitizenPointRouteResponse(
            status="confirm_red_zone",
            found=False,
            requires_confirmation=True,
            reached_destination=False,
            path=[],
            legs=[],
            origin_in_red_zone=origin_in_red_zone,
            dest_in_red_zone=dest_in_red_zone,
            path_crosses_red_zone=path_crosses_red_zone,
            crossed_red_wards=crossed_red_wards_set,
            red_zone_context=RedZoneContext(
                trigger=trigger,
                ward=ctx_ward,
                hex_id=ctx_hex,
                stage_m=stage_m,
                discharge_cusecs=discharge_i,
                closed_bridge_count=closed_bridge_count,
                metro_closed=closed_ug_metro,
                bus_routes_suspended=_count_suspended_bus_routes(g, disabled),
                status_reason=ctx_reason,
                is_dest_flooded_or_isolated=not dest_reachable,
            ),
            reason=ctx_reason,
            **common_meta,
        )

    pid_crowding = _build_crowding_pid_map(published_crowding_by_pattern)

    if start_node == dest_node:
        return CitizenPointRouteResponse(
            status="ok",
            found=True,
            requires_confirmation=False,
            reached_destination=True,
            time_s=0.0,
            distance_m=0.0,
            path=[(start_lon, start_lat)],
            legs=[],
            origin_in_red_zone=origin_in_red_zone,
            dest_in_red_zone=dest_in_red_zone,
            path_crosses_red_zone=path_crosses_red_zone,
            crossed_red_wards=crossed_red_wards_set,
            **common_meta,
        )

    if dest_reachable and recon is not None:
        node_path, edge_path, edge_weights = recon
        path_coords = [_node_lonlat(live, nid) for nid in node_path]
        legs, slope_unknown_edges, path_steps = _build_legs(
            live, node_path, edge_path, edge_weights, pid_crowding
        )
        distance_m = _sum_path_distance_m(g, path_coords, edge_path)
        steps_avoided = _count_steps_avoided(
            live,
            assumptions,
            disabled=disabled,
            profile_cfg=profile_cfg,
            travel_mode=req.travel_mode,
            start_node=start_node,
            dest_node=dest_node,
            path_steps=path_steps,
        )
        return CitizenPointRouteResponse(
            status="ok",
            found=True,
            requires_confirmation=False,
            reached_destination=True,
            time_s=float(dist[dest_node]),
            distance_m=round(distance_m, 2),
            path=path_coords,
            legs=legs,
            steps_avoided=steps_avoided,
            slope_unknown_edges=slope_unknown_edges,
            origin_in_red_zone=origin_in_red_zone,
            dest_in_red_zone=dest_in_red_zone,
            path_crosses_red_zone=path_crosses_red_zone,
            crossed_red_wards=crossed_red_wards_set,
            **common_meta,
        )

    # Disconnected fallback: pick closest reachable node in node_xy to dest_node.
    reachable_nodes = np.flatnonzero(np.isfinite(dist))
    if reachable_nodes.size > 0:
        dxy = g.node_xy[reachable_nodes] - g.node_xy[dest_node]
        d2 = dxy[:, 0] ** 2 + dxy[:, 1] ** 2
        best_idx = int(np.argmin(d2))
        best_node = int(reachable_nodes[best_idx])
        best_d2 = float(d2[best_idx])
        sxy = g.node_xy[start_node] - g.node_xy[dest_node]
        start_d2 = float(sxy[0] ** 2 + sxy[1] ** 2)
        if best_node != start_node and best_d2 < start_d2:
            partial_recon = _reconstruct_node_and_edge_path(g, weights, disabled, pred, start_node, best_node)
            if partial_recon is not None:
                p_nodes, p_edges, p_weights = partial_recon
                p_coords = [_node_lonlat(live, nid) for nid in p_nodes]
                legs, slope_unknown_edges, _path_steps = _build_legs(
                    live, p_nodes, p_edges, p_weights, pid_crowding
                )
                distance_m = _sum_path_distance_m(g, p_coords, p_edges)
                best_lon, best_lat = _node_lonlat(live, best_node)
                shortfall_m = round(_haversine_m(best_lat, best_lon, req.dest_lat, req.dest_lon), 1)
                return CitizenPointRouteResponse(
                    status="partial",
                    found=True,
                    requires_confirmation=False,
                    reached_destination=False,
                    time_s=float(dist[best_node]),
                    distance_m=round(distance_m, 2),
                    path=p_coords,
                    legs=legs,
                    closest_reachable_point=(best_lon, best_lat),
                    shortfall_m=shortfall_m,
                    slope_unknown_edges=slope_unknown_edges,
                    origin_in_red_zone=origin_in_red_zone,
                    dest_in_red_zone=dest_in_red_zone,
                    path_crosses_red_zone=path_crosses_red_zone,
                    crossed_red_wards=crossed_red_wards_set,
                    reason=(
                        f"Destination is unreachable under active closures; "
                        f"showing closest reachable point ({shortfall_m:.0f} m short)."
                    ),
                    **common_meta,
                )

    return CitizenPointRouteResponse(
        status="unreachable",
        found=False,
        requires_confirmation=False,
        reached_destination=False,
        origin_in_red_zone=origin_in_red_zone,
        dest_in_red_zone=dest_in_red_zone,
        path_crosses_red_zone=path_crosses_red_zone,
        crossed_red_wards=crossed_red_wards_set,
        reason="No open route from this origin under active closures.",
        **common_meta,
    )
