"""T15: Multimodal graph builder (route-stop nodes, 3 views, layers 0-6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, IntFlag, StrEnum

import numpy as np

from anvexa import MIN_W


class EdgeLayer(IntEnum):
    WALK = 0
    VEHICLE = 1
    BUS_RIDE = 2
    METRO_RIDE = 3
    BOARD = 4
    ALIGHT = 5
    TRANSFER = 6


class EdgeFlag(IntFlag):
    NONE = 0
    BRIDGE = 1 << 0
    RIVER_BRIDGE = 1 << 1
    DRY_FLYOVER = 1 << 2
    UNDERPASS = 1 << 3
    STEPS = 1 << 4
    UNLIT = 1 << 5
    LIT = 1 << 6
    UNPAVED = 1 << 7
    ONEWAY = 1 << 8


class NodeKind(IntEnum):
    STREET = 0
    STOP = 1
    ROUTE_STOP = 2
    STATION = 3
    ROUTE_STATION = 4
    FACILITY = 5


class ModeView(StrEnum):
    VEHICLE = "VEHICLE"
    WALK_TRANSIT = "WALK_TRANSIT"
    WALK = "WALK"


@dataclass
class TransitPattern:
    """One directed transit pattern (e.g. a bus or metro route direction)."""

    route_pattern_id: int
    stop_nodes: list[int]  # physical stop/street node ids in sequence
    ride_times_s: list[float]  # len == len(stop_nodes) - 1
    headway_s: float
    is_metro: bool = False
    seg_road_edges: list[list[int]] = field(default_factory=list)


@dataclass
class EdgeList:
    """Dense edge arrays before CSR compilation (canonical A3 schema)."""

    n_nodes: int
    u: np.ndarray
    v: np.ndarray
    w_walk: np.ndarray
    w_vehicle: np.ndarray
    w_transit: np.ndarray
    layer: np.ndarray
    flags: np.ndarray
    len_m: np.ndarray
    hand_m: np.ndarray
    slope_pct: np.ndarray
    osm_way_id: np.ndarray
    route_pattern_id: np.ndarray
    node_xy: np.ndarray
    node_kind: np.ndarray
    seg_indptr: np.ndarray
    seg_road_edge_ids: np.ndarray


def _pos(w: float) -> float:
    return float(max(w, MIN_W)) if np.isfinite(w) else np.inf


def edges_from_simple(
    n_nodes: int,
    edges: list[tuple[int, int, float]],
    *,
    directed: bool = False,
    flags: list[int] | None = None,
    node_xy: np.ndarray | None = None,
) -> EdgeList:
    """Build an EdgeList from simple (u, v, weight_s) tuples for both walk and vehicle."""
    us: list[int] = []
    vs: list[int] = []
    ws: list[float] = []
    fs: list[int] = []
    for i, (u, v, w) in enumerate(edges):
        wp = _pos(w)
        fl = int(flags[i]) if flags is not None else 0
        us.append(u)
        vs.append(v)
        ws.append(wp)
        fs.append(fl)
        if not directed:
            us.append(v)
            vs.append(u)
            ws.append(wp)
            fs.append(fl)

    m = len(us)
    w_arr = np.asarray(ws, dtype=np.float64)
    return EdgeList(
        n_nodes=n_nodes,
        u=np.asarray(us, dtype=np.int32),
        v=np.asarray(vs, dtype=np.int32),
        w_walk=w_arr.copy(),
        w_vehicle=w_arr.copy(),
        w_transit=np.full(m, np.inf, dtype=np.float64),
        layer=np.full(m, EdgeLayer.VEHICLE, dtype=np.uint8),
        flags=np.asarray(fs, dtype=np.uint32),
        len_m=np.zeros(m, dtype=np.float32),
        hand_m=np.full(m, np.nan, dtype=np.float32),
        slope_pct=np.zeros(m, dtype=np.float32),
        osm_way_id=np.arange(m, dtype=np.int64),
        route_pattern_id=np.full(m, -1, dtype=np.int32),
        node_xy=np.zeros((n_nodes, 2), dtype=np.float64) if node_xy is None else np.asarray(node_xy, dtype=np.float64),
        node_kind=np.full(n_nodes, NodeKind.STREET, dtype=np.uint8),
        seg_indptr=np.zeros(1, dtype=np.int32),
        seg_road_edge_ids=np.empty(0, dtype=np.int32),
    )


def build_multimodal_graph(
    n_street_nodes: int,
    street_edges: list[dict],
    *,
    transit_patterns: list[TransitPattern] | None = None,
    transfer_links: list[tuple[int, int, float]] | None = None,
    node_xy: np.ndarray | None = None,
    alight_cost_s: float = MIN_W,
) -> EdgeList:
    """Build multimodal EdgeList with per-pattern route-stop nodes (no free transfers).

    Each dict in street_edges supports:
      u, v (int), len_m (float), walk_s (float, optional), vehicle_s (float, optional),
      flags (int, optional), hand_m (float, optional), slope_pct (float, optional),
      osm_way_id (int, optional), oneway (bool, optional).
    """
    us: list[int] = []
    vs: list[int] = []
    w_walk: list[float] = []
    w_veh: list[float] = []
    w_tr: list[float] = []
    layer: list[int] = []
    flags: list[int] = []
    len_m: list[float] = []
    hand_m: list[float] = []
    slope_pct: list[float] = []
    osm_way_id: list[int] = []
    route_pid: list[int] = []

    def add_edge(
        u: int,
        v: int,
        ww: float,
        wv: float,
        wt: float,
        lyr: EdgeLayer,
        fl: int = 0,
        lm: float = 0.0,
        hm: float = np.nan,
        spct: float = 0.0,
        wid: int = -1,
        rpid: int = -1,
    ) -> int:
        eid = len(us)
        us.append(u)
        vs.append(v)
        w_walk.append(_pos(ww))
        w_veh.append(_pos(wv))
        w_tr.append(_pos(wt))
        layer.append(int(lyr))
        flags.append(int(fl))
        len_m.append(float(lm))
        hand_m.append(float(hm))
        slope_pct.append(float(spct))
        osm_way_id.append(int(wid))
        route_pid.append(int(rpid))
        return eid

    for e in street_edges:
        u = int(e["u"])
        v = int(e["v"])
        fl = int(e.get("flags", 0))
        oneway = bool(e.get("oneway", False)) or bool(fl & EdgeFlag.ONEWAY)
        if oneway:
            fl |= int(EdgeFlag.ONEWAY)
        lm = float(e.get("len_m", 0.0))
        hm = float(e.get("hand_m", np.nan))
        spct = float(e.get("slope_pct", 0.0))
        wid = int(e.get("osm_way_id", -1))
        ww = float(e.get("walk_s", np.inf))
        wv = float(e.get("vehicle_s", np.inf))

        # Walk layer (bidirectional)
        if np.isfinite(ww):
            add_edge(u, v, ww, np.inf, np.inf, EdgeLayer.WALK, fl, lm, hm, spct, wid)
            add_edge(v, u, ww, np.inf, np.inf, EdgeLayer.WALK, fl, lm, hm, spct, wid)

        # Vehicle layer (respects one-way)
        if np.isfinite(wv):
            add_edge(u, v, np.inf, wv, np.inf, EdgeLayer.VEHICLE, fl, lm, hm, spct, wid)
            if not oneway:
                add_edge(v, u, np.inf, wv, np.inf, EdgeLayer.VEHICLE, fl, lm, hm, spct, wid)

    # Extra walk/transfer links (e.g. street <-> stop/station)
    for u, v, ws in transfer_links or ():
        add_edge(int(u), int(v), float(ws), np.inf, float(ws), EdgeLayer.TRANSFER)
        add_edge(int(v), int(u), float(ws), np.inf, float(ws), EdgeLayer.TRANSFER)

    # Route-stop nodes per pattern so switching routes requires alighting & re-boarding
    node_kinds: list[int] = [int(NodeKind.STREET)] * n_street_nodes
    next_node = n_street_nodes
    seg_lists: dict[int, list[int]] = {}  # transit edge_id -> road edge_ids
    base_xy = None if node_xy is None else np.asarray(node_xy, dtype=np.float64)
    xy_list: list[np.ndarray] = []
    if base_xy is not None:
        xy_base = np.zeros((n_street_nodes, 2), dtype=np.float64)
        n_copy = min(n_street_nodes, len(base_xy))
        xy_base[:n_copy] = base_xy[:n_copy]
        xy_list.append(xy_base)

    for pat in transit_patterns or ():
        if len(pat.stop_nodes) < 2:
            continue
        wait_s = _pos(0.5 * pat.headway_s)
        ride_layer = EdgeLayer.METRO_RIDE if pat.is_metro else EdgeLayer.BUS_RIDE
        rnode_kind = NodeKind.ROUTE_STATION if pat.is_metro else NodeKind.ROUTE_STOP

        rnodes: list[int] = []
        for phys_stop in pat.stop_nodes:
            rn = next_node
            next_node += 1
            node_kinds.append(int(rnode_kind))
            rnodes.append(rn)
            if base_xy is not None:
                xy_list.append(base_xy[phys_stop : phys_stop + 1] if phys_stop < len(base_xy) else np.zeros((1, 2)))
            # Board: physical stop -> route-stop (headway/2 wait)
            add_edge(int(phys_stop), rn, np.inf, np.inf, wait_s, EdgeLayer.BOARD, rpid=pat.route_pattern_id)
            # Alight: route-stop -> physical stop (MIN_W, never 0.0)
            add_edge(rn, int(phys_stop), np.inf, np.inf, alight_cost_s, EdgeLayer.ALIGHT, rpid=pat.route_pattern_id)

        for i, rt in enumerate(pat.ride_times_s):
            eid = add_edge(
                rnodes[i],
                rnodes[i + 1],
                np.inf,
                np.inf,
                float(rt),
                ride_layer,
                rpid=pat.route_pattern_id,
            )
            if pat.seg_road_edges and i < len(pat.seg_road_edges):
                seg_lists[eid] = [int(re) for re in pat.seg_road_edges[i]]

    n_edges = len(us)
    # Build CSR mapping transit edge_id -> underlying road edge_ids
    seg_indptr = np.zeros(n_edges + 1, dtype=np.int32)
    seg_flat: list[int] = []
    for eid in range(n_edges):
        re_list = seg_lists.get(eid)
        if re_list:
            seg_flat.extend(re_list)
        seg_indptr[eid + 1] = len(seg_flat)

    xy_out = np.zeros((next_node, 2), dtype=np.float64) if base_xy is None else np.vstack(xy_list)

    return EdgeList(
        n_nodes=next_node,
        u=np.asarray(us, dtype=np.int32),
        v=np.asarray(vs, dtype=np.int32),
        w_walk=np.asarray(w_walk, dtype=np.float64),
        w_vehicle=np.asarray(w_veh, dtype=np.float64),
        w_transit=np.asarray(w_tr, dtype=np.float64),
        layer=np.asarray(layer, dtype=np.uint8),
        flags=np.asarray(flags, dtype=np.uint32),
        len_m=np.asarray(len_m, dtype=np.float32),
        hand_m=np.asarray(hand_m, dtype=np.float32),
        slope_pct=np.asarray(slope_pct, dtype=np.float32),
        osm_way_id=np.asarray(osm_way_id, dtype=np.int64),
        route_pattern_id=np.asarray(route_pid, dtype=np.int32),
        node_xy=xy_out,
        node_kind=np.asarray(node_kinds, dtype=np.uint8),
        seg_indptr=seg_indptr,
        seg_road_edge_ids=np.asarray(seg_flat, dtype=np.int32),
    )
