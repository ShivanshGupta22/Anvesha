"""T21: Recovery baselines — Plan A (do nothing), Plan B (heuristic), Plan C (CELF)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.csgraph import dijkstra

from anvexa import MIN_W
from anvexa.graph.csr_engine import (
    GraphBundle,
    apply_edge_mask,
    csr_matrix_view,
    propagate_bus_closures,
)
from anvexa.graph.multimodal import EdgeFlag, EdgeLayer, NodeKind
from anvexa.graph.router import DEFAULT_SEARCH_LIMIT_S, MIN_ROUTE_LIMIT_S, route_reverse_multisource
from anvexa.recovery.celf_optimizer import celf_select


@dataclass
class RecoveryPlanResult:
    plan: str
    selected_indices: list[int]
    people_recovered: float
    remaining_cut_off: float
    marginal_gains: list[float] = field(default_factory=list)
    meta: dict[str, float | int] = field(default_factory=dict)


def plan_a_do_nothing(cut_off_weights: np.ndarray) -> RecoveryPlanResult:
    """Plan A: Do-nothing baseline (no shuttles deployed)."""
    raw_w = np.asarray(cut_off_weights, dtype=np.float64)
    if not np.all(np.isfinite(raw_w)):
        raise ValueError("cut_off_weights must contain only finite values")
    w = np.maximum(raw_w, 0.0)
    total_cut = float(np.sum(w))
    return RecoveryPlanResult(
        plan="A",
        selected_indices=[],
        people_recovered=0.0,
        remaining_cut_off=total_cut,
        marginal_gains=[],
        meta={"k": 0},
    )


def plan_b_heuristic(
    coverage: np.ndarray,
    cut_off_weights: np.ndarray,
    k: int,
) -> RecoveryPlanResult:
    """Plan B: Non-adaptive heuristic — pick top-K candidates by standalone covered population."""
    cov = np.asarray(coverage, dtype=bool)
    if cov.ndim != 2:
        raise ValueError(f"coverage must be a 2-D array, got shape {cov.shape}")
    raw_w = np.asarray(cut_off_weights, dtype=np.float64)
    if raw_w.ndim != 1 or raw_w.shape[0] != cov.shape[0]:
        raise ValueError(
            f"cut_off_weights shape {raw_w.shape} must be 1-D with length {cov.shape[0]}"
        )
    if not np.all(np.isfinite(raw_w)):
        raise ValueError("cut_off_weights must contain only finite values")
    w = np.maximum(raw_w, 0.0)
    k_eff = max(0, min(int(k), cov.shape[1]))
    standalone = (w @ cov.astype(np.float64)) if cov.shape[1] > 0 else np.empty(0, dtype=np.float64)
    # Stable descending sort by standalone coverage, tie-break ascending index
    order = np.argsort(-standalone, kind="mergesort")[:k_eff]
    selected = [int(i) for i in order]

    covered = np.zeros(cov.shape[0], dtype=bool)
    gains: list[float] = []
    for c in selected:
        g = float(np.sum(w[cov[:, c] & ~covered]))
        covered |= cov[:, c]
        gains.append(g)

    recovered = float(sum(gains))
    total_cut = float(np.sum(w))
    return RecoveryPlanResult(
        plan="B",
        selected_indices=selected,
        people_recovered=recovered,
        remaining_cut_off=max(total_cut - recovered, 0.0),
        marginal_gains=gains,
        meta={"k": k_eff},
    )


def plan_c_celf(
    coverage: np.ndarray,
    cut_off_weights: np.ndarray,
    k: int,
) -> RecoveryPlanResult:
    """Plan C: CELF lazy-greedy shuttle placement maximizing newly re-covered population."""
    raw_w = np.asarray(cut_off_weights, dtype=np.float64)
    if not np.all(np.isfinite(raw_w)):
        raise ValueError("cut_off_weights must contain only finite values")
    w = np.maximum(raw_w, 0.0)
    res = celf_select(coverage, w, k)
    total_cut = float(np.sum(w))
    return RecoveryPlanResult(
        plan="C",
        selected_indices=res.selected_indices,
        people_recovered=res.total_gain,
        remaining_cut_off=max(total_cut - res.total_gain, 0.0),
        marginal_gains=res.marginal_gains,
        meta={"k": len(res.selected_indices), "eval_count": res.eval_count},
    )


@dataclass(frozen=True)
class BusShortTurnExtension:
    """Short-turn/detour extension option for a blocked BUS_RIDE segment on the open scenario vehicle graph."""

    edge_id: int
    route_pattern_id: int
    from_node: int
    to_node: int
    detour_time_s: float
    detour_dist_m: float = 0.0
    node_path: tuple[int, ...] = ()


@dataclass(frozen=True)
class RankedShortTurn:
    """Short-turn extension paired with its standalone cut-off population restoration."""

    extension: BusShortTurnExtension
    standalone_people_restored: float
    patched_weight_s: float


@dataclass
class PlanCShortTurnResult:
    """Result of real Plan C recovery: open-road bus short-turns followed by residual CELF shuttles."""

    short_turns_feasible_total: int
    short_turns_applied_count: int
    applied_extensions: list[BusShortTurnExtension]
    ranked_extensions: list[RankedShortTurn]
    fleet_needed_patterns: int
    fleet_needed_buses: int
    fleet_needed_formula: str
    people_restored_by_short_turns: float
    people_restored_by_shuttles: float
    total_people_restored: float
    total_cut_off: float
    remaining_cut_off: float
    restored_by_short_turn_mask: np.ndarray
    remaining_cut_off_mask: np.ndarray
    selected_indices: list[int] = field(default_factory=list)
    marginal_gains: list[float] = field(default_factory=list)
    redundant_hub_flags: list[bool] = field(default_factory=list)
    celf_eval_count: int = 0
    apply_cap: int | None = None


def _normalize_blocked_mask(bundle: GraphBundle, blocked_edges: np.ndarray | list[int]) -> np.ndarray:
    """Convert a boolean edge mask or edge-ID sequence into a copied bool mask of shape (n_edges,)."""
    blocked_arr = np.asarray(blocked_edges)
    if blocked_arr.dtype == bool:
        if blocked_arr.shape != (bundle.n_edges,):
            raise ValueError(
                f"blocked_edges boolean mask must have shape ({bundle.n_edges},), got {blocked_arr.shape}"
            )
        return blocked_arr.copy()
    blocked_mask = np.zeros(bundle.n_edges, dtype=bool)
    if blocked_arr.size > 0:
        idx = blocked_arr.astype(np.int32, copy=False)
        valid = (idx >= 0) & (idx < bundle.n_edges)
        blocked_mask[idx[valid]] = True
    return blocked_mask


def reconstruct_node_path(
    pred: np.ndarray,
    target_node: int,
    max_hops: int = 400,
) -> list[int]:
    """Reconstruct forward source -> target node path from a Dijkstra predecessor array.

    Walks predecessors backward from ``target_node`` (bounded by ``max_hops`` and
    guarded against cycles) and returns the forward node sequence ``[src, ..., target]``.
    Returns ``[]`` if ``target_node`` is invalid, if a cycle is detected, or if
    ``max_hops`` is reached before arriving at a root (``pred < 0``).
    """
    n = int(len(pred))
    cur = int(target_node)
    if n == 0 or cur < 0 or cur >= n or max_hops < 0:
        return []
    rev: list[int] = [cur]
    seen: set[int] = {cur}
    for _ in range(int(max_hops)):
        prv = int(pred[cur])
        if prv < 0:
            rev.reverse()
            return rev
        if prv >= n or prv in seen:
            return []
        seen.add(prv)
        rev.append(prv)
        cur = prv
    if int(pred[cur]) < 0:
        rev.reverse()
        return rev
    return []


def validate_open_vehicle_path(
    bundle: GraphBundle,
    blocked_mask: np.ndarray | list[int],
    node_path: list[int] | tuple[int, ...] | np.ndarray,
    *,
    scen_veh_weights: np.ndarray | None = None,
) -> bool:
    """Return True iff every consecutive (u, v) hop maps to an open VEHICLE edge.

    Rejects paths with fewer than 2 nodes, out-of-bounds nodes, non-existent hops,
    hops that only exist on non-VEHICLE layers (e.g. WALK or BUS_RIDE), hops whose
    VEHICLE edge is blocked in ``blocked_mask``, or hops whose weight is non-finite
    in ``bundle.w_vehicle`` (or in ``scen_veh_weights`` when supplied).
    """
    if len(node_path) < 2 or bundle.n_nodes == 0 or bundle.n_edges == 0:
        return False
    blocked = _normalize_blocked_mask(bundle, blocked_mask)
    scen_w: np.ndarray | None = None
    if scen_veh_weights is not None:
        scen_w = np.asarray(scen_veh_weights, dtype=np.float64)
        if scen_w.shape != (bundle.n_edges,):
            raise ValueError(f"scen_veh_weights must have shape ({bundle.n_edges},), got {scen_w.shape}")

    veh_layer = int(EdgeLayer.VEHICLE)
    for raw_u, raw_v in zip(node_path[:-1], node_path[1:]):
        u = int(raw_u)
        v = int(raw_v)
        if not (0 <= u < bundle.n_nodes and 0 <= v < bundle.n_nodes):
            return False
        s, e = int(bundle.indptr[u]), int(bundle.indptr[u + 1])
        found_open = False
        for pos in range(s, e):
            if int(bundle.indices[pos]) != v:
                continue
            eid = int(bundle.edge_id_of_csr_pos[pos])
            if int(bundle.layer[eid]) != veh_layer:
                continue
            if bool(blocked[eid]):
                continue
            if not np.isfinite(float(bundle.w_vehicle[eid])):
                continue
            if scen_w is not None and not np.isfinite(float(scen_w[pos])):
                continue
            found_open = True
            break
        if not found_open:
            return False
    return True


def _edge_endpoints_fwd(bundle: GraphBundle) -> tuple[np.ndarray, np.ndarray]:
    """Recover (u, v) arrays indexed by edge_id from forward CSR arrays."""
    n_edges = bundle.n_edges
    edge_u = np.full(n_edges, -1, dtype=np.int32)
    edge_v = np.full(n_edges, -1, dtype=np.int32)
    if n_edges > 0:
        counts = np.diff(bundle.indptr)
        rows = np.repeat(np.arange(bundle.n_nodes, dtype=np.int32), counts)
        edge_u[bundle.edge_id_of_csr_pos] = rows
        edge_v[bundle.edge_id_of_csr_pos] = bundle.indices
    return edge_u, edge_v


def _resolve_physical_stop_node(bundle: GraphBundle, node_id: int) -> int:
    """Map a route-stop node back to its physical stop/street node via ALIGHT edges."""
    nid = int(node_id)
    if not (0 <= nid < bundle.n_nodes):
        return -1
    if int(bundle.node_kind[nid]) in (int(NodeKind.ROUTE_STOP), int(NodeKind.ROUTE_STATION)):
        s, e = int(bundle.indptr[nid]), int(bundle.indptr[nid + 1])
        best_phys = -1
        for pos in range(s, e):
            eid = int(bundle.edge_id_of_csr_pos[pos])
            if int(bundle.layer[eid]) == int(EdgeLayer.ALIGHT):
                cand = int(bundle.indices[pos])
                if best_phys < 0 or cand < best_phys:
                    best_phys = cand
        if best_phys >= 0:
            return best_phys
    return nid


def _min_edge_weight_between(
    bundle: GraphBundle,
    csr_weights: np.ndarray,
    u: int,
    v: int,
    aux_weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return (primary_weight, aux_weight) for the minimum-primary open edge u -> v in forward CSR."""
    s, e = int(bundle.indptr[u]), int(bundle.indptr[u + 1])
    best_p = np.inf
    best_a = 0.0
    for pos in range(s, e):
        if int(bundle.indices[pos]) == v:
            p = float(csr_weights[pos])
            if np.isfinite(p) and p < best_p:
                best_p = p
                best_a = float(aux_weights[pos]) if aux_weights is not None else 0.0
    return best_p, best_a


def compute_bus_short_turn_extensions(
    bundle: GraphBundle,
    blocked_edges: np.ndarray | list[int],
    scen_veh_weights: np.ndarray,
    *,
    max_detour_m: float = 1500.0,
    max_extensions: int | None = None,
    fallback_speed_mps: float = 4.17,
) -> list[BusShortTurnExtension]:
    """Identify blocked BUS_RIDE edges that can still be bridged on the open scenario vehicle graph.

    Parameters
    ----------
    bundle:
        Compiled multimodal ``GraphBundle``.
    blocked_edges:
        Boolean mask of length ``bundle.n_edges`` OR sequence of blocked edge IDs.
    scen_veh_weights:
        **Open scenario** vehicle edge weights in **forward CSR order**
        (e.g. ``build_view_weights(bundle, ModeView.VEHICLE, disabled_edges=..., reverse=False)``).
        Never pass unblocked baseline weights here.
    max_detour_m:
        Maximum allowed detour distance in meters (when ``bundle.len_m`` is populated on open
        vehicle edges); falls back to ``max_detour_m / fallback_speed_mps`` seconds when
        ``len_m`` is unavailable (e.g. synthetic graphs without lengths).
    max_extensions:
        Optional cap on returned short-turn extensions. Defaults to ``None``
        (uncapped full feasible set).
    """
    detour_limit_m = float(max_detour_m)
    if not math.isfinite(detour_limit_m) or detour_limit_m <= 0.0:
        raise ValueError(f"max_detour_m must be finite and > 0.0, got {max_detour_m!r}")
    if (
        (max_extensions is not None and max_extensions <= 0)
        or bundle.n_edges == 0
        or bundle.n_nodes == 0
    ):
        return []

    blocked_mask = _normalize_blocked_mask(bundle, blocked_edges)

    bus_eids = np.flatnonzero(blocked_mask & (bundle.layer == int(EdgeLayer.BUS_RIDE)))
    if bus_eids.size == 0:
        return []

    scen_w = np.asarray(scen_veh_weights, dtype=np.float64)
    if scen_w.shape != (bundle.n_edges,):
        raise ValueError(f"scen_veh_weights must have shape ({bundle.n_edges},), got {scen_w.shape}")

    # Enforce scenario open VEHICLE edges only (never unblocked baseline, never non-vehicle layers).
    pos_eids = bundle.edge_id_of_csr_pos
    open_veh_time = scen_w.copy()
    is_veh_csr = bundle.layer[pos_eids] == int(EdgeLayer.VEHICLE)
    open_veh_time[~is_veh_csr] = np.inf
    open_veh_time[blocked_mask[pos_eids]] = np.inf

    finite_pos = np.isfinite(open_veh_time)
    if not np.any(finite_pos):
        return []

    raw_len = bundle.len_m[pos_eids].astype(np.float64, copy=False)
    # Only use distance-based search when every open vehicle edge has a valid positive length.
    has_len = bool(np.all(np.isfinite(raw_len[finite_pos]) & (raw_len[finite_pos] > 0.0)))

    if has_len:
        veh_len_csr = np.full(bundle.n_edges, np.inf, dtype=np.float64)
        veh_len_csr[finite_pos] = raw_len[finite_pos]
        search_mat = csr_matrix_view(bundle, veh_len_csr, reverse=False)
        search_limit = detour_limit_m
    else:
        search_mat = csr_matrix_view(bundle, open_veh_time, reverse=False)
        spd = max(float(fallback_speed_mps), 0.1)
        search_limit = detour_limit_m / spd

    edge_u, edge_v = _edge_endpoints_fwd(bundle)
    # Group candidate edges by physical origin node so each Dijkstra tree is computed once and discarded immediately.
    by_u_phys: dict[int, list[tuple[int, int]]] = {}
    for eid_raw in bus_eids:
        eid = int(eid_raw)
        u_phys = _resolve_physical_stop_node(bundle, int(edge_u[eid]))
        v_phys = _resolve_physical_stop_node(bundle, int(edge_v[eid]))
        if u_phys < 0 or v_phys < 0 or u_phys == v_phys:
            continue
        by_u_phys.setdefault(u_phys, []).append((eid, v_phys))

    results: list[BusShortTurnExtension] = []
    for u_phys in sorted(by_u_phys.keys()):
        dist, pred = dijkstra(
            search_mat,
            directed=True,
            indices=u_phys,
            limit=search_limit,
            return_predecessors=True,
        )
        for eid, v_phys in by_u_phys[u_phys]:
            d_val = float(dist[v_phys])
            if not np.isfinite(d_val) or d_val > search_limit + 1e-9:
                continue

            # Reconstruct open-road polyline (bounded at 400 hops; fall back to full trace only for scalars).
            node_path = reconstruct_node_path(pred, v_phys, max_hops=400)
            if node_path and (node_path[0] != u_phys or node_path[-1] != v_phys):
                node_path = []
            if node_path and not validate_open_vehicle_path(
                bundle, blocked_mask, node_path, scen_veh_weights=open_veh_time
            ):
                continue

            if has_len:
                trace = node_path if node_path else reconstruct_node_path(pred, v_phys, max_hops=bundle.n_nodes)
                if not trace or trace[0] != u_phys or trace[-1] != v_phys:
                    continue
                if not node_path and not validate_open_vehicle_path(
                    bundle, blocked_mask, trace, scen_veh_weights=open_veh_time
                ):
                    continue
                # Sum exact scenario vehicle travel time and distance along validated open hops.
                detour_time_s = 0.0
                detour_dist_m = 0.0
                ok = True
                for prv, cur in zip(trace[:-1], trace[1:]):
                    step_dist, step_time = _min_edge_weight_between(bundle, veh_len_csr, prv, cur, open_veh_time)
                    if not (np.isfinite(step_dist) and np.isfinite(step_time)):
                        ok = False
                        break
                    detour_dist_m += step_dist
                    detour_time_s += step_time
                if not ok or detour_dist_m > detour_limit_m + 1e-9:
                    continue
            else:
                detour_time_s = d_val
                detour_dist_m = 0.0

            results.append(
                BusShortTurnExtension(
                    edge_id=eid,
                    route_pattern_id=int(bundle.route_pattern_id[eid]),
                    from_node=u_phys,
                    to_node=v_phys,
                    detour_time_s=round(float(detour_time_s), 3),
                    detour_dist_m=round(float(detour_dist_m), 2),
                    node_path=tuple(node_path),
                )
            )
        del dist, pred

    results.sort(key=lambda r: (r.route_pattern_id, r.edge_id))
    if max_extensions is not None:
        return results[: int(max_extensions)]
    return results


def _build_walk_transit_edge_weights(
    bundle: GraphBundle,
    w_transit_arr: np.ndarray,
    *,
    step_free: bool = False,
    slope_cap_pct: float = 8.0,
    safety_mode: bool = False,
    safety_lit_factor: float = 1.0,
    safety_unknown_factor: float = 1.6,
    safety_unlit_factor: float = 3.5,
    steps_multiplier: float = 1.5,
) -> np.ndarray:
    """Build per-edge WALK_TRANSIT weights from a transient w_transit copy without mutating bundle."""
    base = np.minimum(bundle.w_walk, w_transit_arr)
    is_walk_like = (bundle.layer == EdgeLayer.WALK) | (bundle.layer == EdgeLayer.TRANSFER)
    has_steps = (bundle.flags & np.uint32(EdgeFlag.STEPS)) != 0
    if step_free:
        steep = np.abs(bundle.slope_pct) > slope_cap_pct
        base[is_walk_like & (has_steps | steep)] = np.inf
    elif steps_multiplier != 1.0:
        sel = is_walk_like & has_steps & np.isfinite(base)
        base[sel] *= steps_multiplier

    if safety_mode:
        is_lit = (bundle.flags & np.uint32(EdgeFlag.LIT)) != 0
        is_unlit = (bundle.flags & np.uint32(EdgeFlag.UNLIT)) != 0
        is_unknown = ~is_lit & ~is_unlit
        base[is_walk_like & is_lit & np.isfinite(base)] *= safety_lit_factor
        base[is_walk_like & is_unlit & np.isfinite(base)] *= safety_unlit_factor
        base[is_walk_like & is_unknown & np.isfinite(base)] *= safety_unknown_factor
    return base


def _estimate_pattern_headways_s(bundle: GraphBundle) -> dict[int, float]:
    """Estimate headway_s = 2 * median(BOARD w_transit) per route_pattern_id from immutable bundle."""
    board_eids = np.flatnonzero(bundle.layer == int(EdgeLayer.BOARD))
    if board_eids.size == 0:
        return {}
    by_pat: dict[int, list[float]] = {}
    for eid in board_eids:
        w = float(bundle.w_transit[eid])
        if np.isfinite(w) and w > MIN_W:
            pid = int(bundle.route_pattern_id[eid])
            by_pat.setdefault(pid, []).append(2.0 * w)
    return {pid: float(np.median(vals)) for pid, vals in by_pat.items() if vals}


def evaluate_plan_c_short_turns_and_celf(
    bundle: GraphBundle,
    blocked_edges: np.ndarray | list[int],
    scen_veh_weights: np.ndarray,
    facility_nodes: np.ndarray | list[int],
    hex_snap_nodes: np.ndarray,
    hex_pop: np.ndarray,
    base_times: np.ndarray,
    scen_times: np.ndarray,
    *,
    connect_limit_s: float = 1800.0,
    search_limit_s: float = DEFAULT_SEARCH_LIMIT_S,
    max_detour_m: float = 1500.0,
    apply_cap: int | None = None,
    coverage: np.ndarray | None = None,
    shuttle_k: int = 0,
    fallback_speed_mps: float = 4.17,
    step_free: bool = False,
    slope_cap_pct: float = 8.0,
    safety_mode: bool = False,
    safety_lit_factor: float = 1.0,
    safety_unknown_factor: float = 1.6,
    safety_unlit_factor: float = 3.5,
    steps_multiplier: float = 1.5,
) -> PlanCShortTurnResult:
    """Evaluate real Plan C recovery: uncapped open-road bus short-turns + residual CELF shuttles.

    1. Finds ALL feasible open-road detours via ``compute_bus_short_turn_extensions(..., max_extensions=None)``.
    2. Scores and ranks detours deterministically by standalone cut-off residents restored
       (tie-break: ascending ``(detour_time_s, route_pattern_id, edge_id)``).
    3. Applies ``apply_cap`` ONLY when explicitly passed (models spare-bus budget).
    4. Patches a transient ``w_transit_patched`` copy (immutable ``bundle`` untouched,
       ``>= MIN_W``, never shortens below original bus segment weight) and re-runs
       ``WALK_TRANSIT`` reverse Dijkstra to measure real ``people_restored_by_short_turns``.
    5. Removes restored residents from ``remaining_cut_off_mask`` and runs CELF strictly on
       ``remaining_cut_off_mask`` (zero double-counting).
    """
    snap = np.asarray(hex_snap_nodes, dtype=np.int32)
    pop = np.maximum(np.asarray(hex_pop, dtype=np.float64), 0.0)
    base = np.asarray(base_times, dtype=np.float64)
    scen = np.asarray(scen_times, dtype=np.float64)
    if not (snap.shape == pop.shape == base.shape == scen.shape) or snap.ndim != 1:
        raise ValueError("hex_snap_nodes, hex_pop, base_times, and scen_times must be 1-D with equal shape")

    n_h = int(pop.shape[0])
    eff_connect = float(connect_limit_s)
    eff_search = float(max(search_limit_s, eff_connect, MIN_ROUTE_LIMIT_S))

    base_reach = np.isfinite(base) & (base <= eff_connect)
    scen_reach = np.isfinite(scen) & (scen <= eff_connect)
    initial_cut_off_mask = base_reach & ~scen_reach
    total_cut_off = float(np.sum(pop[initial_cut_off_mask]))

    blocked_mask = _normalize_blocked_mask(bundle, blocked_edges)
    # Propagate road closures onto mapped BUS_RIDE segments once (idempotent if already propagated).
    eff_disabled = propagate_bus_closures(bundle, blocked_mask)
    all_feasible = compute_bus_short_turn_extensions(
        bundle,
        eff_disabled,
        scen_veh_weights,
        max_detour_m=max_detour_m,
        max_extensions=None,
        fallback_speed_mps=fallback_speed_mps,
    )
    short_turns_feasible_total = len(all_feasible)

    # Precompute unpatched scenario WALK_TRANSIT reverse weights & distance-to-facility.
    wt_edge_base = _build_walk_transit_edge_weights(
        bundle,
        bundle.w_transit,
        step_free=step_free,
        slope_cap_pct=slope_cap_pct,
        safety_mode=safety_mode,
        safety_lit_factor=safety_lit_factor,
        safety_unknown_factor=safety_unknown_factor,
        safety_unlit_factor=safety_unlit_factor,
        steps_multiplier=steps_multiplier,
    )
    wt_base_rw = apply_edge_mask(wt_edge_base, eff_disabled, bundle.rev_pos_to_edge_id)

    ranked: list[RankedShortTurn] = []
    if all_feasible:
        d_to_fac = route_reverse_multisource(
            bundle,
            facility_nodes,
            wt_base_rw,
            limit_s=eff_search,
            return_predecessors=False,
        ).dist

        cut_snap_pop = np.zeros(bundle.n_nodes, dtype=np.float64)
        valid_cut = initial_cut_off_mask & (snap >= 0) & (snap < bundle.n_nodes)
        if np.any(valid_cut):
            np.add.at(cut_snap_pop, snap[valid_cut], pop[valid_cut])

        rev_wt_mat = csr_matrix_view(bundle, wt_base_rw, reverse=True)
        edge_u, edge_v = _edge_endpoints_fwd(bundle)
        has_cut_pop = bool(np.any(cut_snap_pop > 0.0))

        by_ru: dict[int, list[tuple[BusShortTurnExtension, float, float]]] = {}
        for ext in all_feasible:
            orig_w = float(bundle.w_transit[ext.edge_id])
            if not np.isfinite(orig_w):
                continue
            patched_w = max(MIN_W, orig_w, float(ext.detour_time_s))
            r_u = int(edge_u[ext.edge_id])
            r_v = int(edge_v[ext.edge_id])
            if has_cut_pop and 0 <= r_u < bundle.n_nodes and 0 <= r_v < bundle.n_nodes:
                rem_budget = eff_connect - (patched_w + float(d_to_fac[r_v]))
                if np.isfinite(rem_budget) and rem_budget >= 0.0:
                    by_ru.setdefault(r_u, []).append((ext, patched_w, rem_budget))
                    continue
            ranked.append(
                RankedShortTurn(
                    extension=ext,
                    standalone_people_restored=0.0,
                    patched_weight_s=patched_w,
                )
            )

        # Group by unique r_u so reverse Dijkstra runs once per source node and is immediately freed.
        for r_u in sorted(by_ru.keys()):
            items = by_ru[r_u]
            max_rem = max(rb for _, _, rb in items)
            d_from_ru = dijkstra(
                rev_wt_mat,
                directed=True,
                indices=r_u,
                limit=max_rem,
                return_predecessors=False,
            )
            for ext, patched_w, rem_budget in items:
                hit = np.isfinite(d_from_ru) & (d_from_ru <= rem_budget + 1e-9)
                standalone = float(np.sum(cut_snap_pop[hit])) if np.any(hit) else 0.0
                ranked.append(
                    RankedShortTurn(
                        extension=ext,
                        standalone_people_restored=standalone,
                        patched_weight_s=patched_w,
                    )
                )
            del d_from_ru

        ranked.sort(
            key=lambda item: (
                -item.standalone_people_restored,
                item.extension.detour_time_s,
                item.extension.route_pattern_id,
                item.extension.edge_id,
            )
        )

    if apply_cap is None:
        selected_ranked = ranked
    elif int(apply_cap) <= 0:
        selected_ranked = []
    else:
        selected_ranked = ranked[: int(apply_cap)]

    applied_exts = [item.extension for item in selected_ranked]
    short_turns_applied_count = len(applied_exts)

    # Patch transient copy of w_transit and re-run WALK_TRANSIT reverse Dijkstra.
    restored_by_st_mask = np.zeros(n_h, dtype=bool)
    if selected_ranked:
        w_transit_patched = bundle.w_transit.copy()
        patched_disabled = eff_disabled.copy()
        for item in selected_ranked:
            eid = item.extension.edge_id
            w_transit_patched[eid] = item.patched_weight_s
            patched_disabled[eid] = False

        wt_edge_patched = _build_walk_transit_edge_weights(
            bundle,
            w_transit_patched,
            step_free=step_free,
            slope_cap_pct=slope_cap_pct,
            safety_mode=safety_mode,
            safety_lit_factor=safety_lit_factor,
            safety_unknown_factor=safety_unknown_factor,
            safety_unlit_factor=safety_unlit_factor,
            steps_multiplier=steps_multiplier,
        )
        wt_patched_rw = apply_edge_mask(wt_edge_patched, patched_disabled, bundle.rev_pos_to_edge_id)
        wt_patched_dist = route_reverse_multisource(
            bundle,
            facility_nodes,
            wt_patched_rw,
            limit_s=eff_search,
            return_predecessors=False,
        ).dist

        patched_hex_times = np.full(n_h, np.inf, dtype=np.float64)
        valid_snap = (snap >= 0) & (snap < bundle.n_nodes)
        patched_hex_times[valid_snap] = wt_patched_dist[snap[valid_snap]]
        restored_by_st_mask = (
            initial_cut_off_mask & np.isfinite(patched_hex_times) & (patched_hex_times <= eff_connect)
        )

    people_restored_by_short_turns = float(np.sum(pop[restored_by_st_mask]))
    remaining_cut_off_mask = initial_cut_off_mask & ~restored_by_st_mask

    # Fleet estimate: unique patterns + headway-based extra bus estimate (disclosed honestly).
    headways_by_pat = _estimate_pattern_headways_s(bundle) if applied_exts else {}
    added_by_pat: dict[int, float] = {}
    for item in selected_ranked:
        eid = item.extension.edge_id
        pid = item.extension.route_pattern_id
        orig_w = float(bundle.w_transit[eid])
        added_s = max(0.0, item.patched_weight_s - orig_w) if np.isfinite(orig_w) else 0.0
        added_by_pat[pid] = added_by_pat.get(pid, 0.0) + added_s
    fleet_needed_patterns = len(added_by_pat)
    fleet_needed_buses = 0
    for pid, added_s in added_by_pat.items():
        hw_s = headways_by_pat.get(pid)
        if hw_s is not None and hw_s > 0.0:
            fleet_needed_buses += max(1, int(np.ceil(1.0 + added_s / hw_s)))
        else:
            fleet_needed_buses += 1
    fleet_needed_formula = (
        "sum_over_unique_patterns(max(1, ceil(1 + added_detour_s / headway_s))) "
        "where added_detour_s = max(0, patched_w - orig_bus_w) and headway_s = 2 * median(BOARD_wait_s) "
        "(fallback: 1 bus/pattern when BOARD edge absent)"
    )

    # Run CELF strictly on remaining_cut_off_mask (zero double-counting!).
    selected_indices: list[int] = []
    marginal_gains: list[float] = []
    redundant_hub_flags: list[bool] = []
    people_restored_by_shuttles = 0.0
    celf_eval_count = 0

    if coverage is not None and int(shuttle_k) > 0:
        cov_arr = np.asarray(coverage, dtype=bool)
        if cov_arr.ndim != 2 or cov_arr.shape[0] != n_h:
            raise ValueError(f"coverage must have shape ({n_h}, C), got {cov_arr.shape}")
        rem_weights = np.where(remaining_cut_off_mask, pop, 0.0)
        rem_cov = cov_arr & remaining_cut_off_mask[:, None]
        celf_res = celf_select(rem_cov, rem_weights, int(shuttle_k))
        selected_indices = celf_res.selected_indices
        marginal_gains = celf_res.marginal_gains
        redundant_hub_flags = [bool(g == 0.0) for g in marginal_gains]
        people_restored_by_shuttles = float(celf_res.total_gain)
        celf_eval_count = celf_res.eval_count

    total_people_restored = people_restored_by_short_turns + people_restored_by_shuttles
    remaining_cut_off = max(total_cut_off - total_people_restored, 0.0)

    return PlanCShortTurnResult(
        short_turns_feasible_total=short_turns_feasible_total,
        short_turns_applied_count=short_turns_applied_count,
        applied_extensions=applied_exts,
        ranked_extensions=ranked,
        fleet_needed_patterns=fleet_needed_patterns,
        fleet_needed_buses=fleet_needed_buses,
        fleet_needed_formula=fleet_needed_formula,
        people_restored_by_short_turns=people_restored_by_short_turns,
        people_restored_by_shuttles=people_restored_by_shuttles,
        total_people_restored=total_people_restored,
        total_cut_off=total_cut_off,
        remaining_cut_off=remaining_cut_off,
        restored_by_short_turn_mask=restored_by_st_mask,
        remaining_cut_off_mask=remaining_cut_off_mask,
        selected_indices=selected_indices,
        marginal_gains=marginal_gains,
        redundant_hub_flags=redundant_hub_flags,
        celf_eval_count=celf_eval_count,
        apply_cap=apply_cap,
    )
