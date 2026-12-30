"""T24 / T24B: Single-bridge criticality plus optional paired & seeded Monte Carlo ranking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
import math
import re
from typing import Any

import numpy as np
from scipy.stats import kendalltau

from anvexa.graph.csr_engine import GraphBundle, apply_edge_mask
from anvexa.graph.router import MIN_ROUTE_LIMIT_S, route_reverse_multisource
from anvexa.metrics.accessibility import compute_kpis


@dataclass
class CriticalityRow:
    group_id: str
    name: str
    edge_ids: list[int]
    people_cut_off: float
    pct_cut_off: float
    fixed_cohort_delta_s: float
    reachable_only_mean_s: float


def _checked_edge_ids(eids: Sequence[int], n_edges: int) -> np.ndarray:
    arr = np.asarray(eids, dtype=np.int32)
    if arr.size and (np.any(arr < 0) or np.any(arr >= n_edges)):
        bad = arr[(arr < 0) | (arr >= n_edges)].tolist()
        raise ValueError(f"Edge ID(s) out of range [0, {n_edges}): {bad}")
    return arr


def rank_single_edge_criticality(
    bundle: GraphBundle,
    edge_groups: dict[str, list[int]],
    facility_nodes: np.ndarray | list[int],
    hex_nodes: np.ndarray,
    hex_pop: np.ndarray,
    base_edge_weights: np.ndarray,
    *,
    names: dict[str, str] | None = None,
    limit_s: float = 1800.0,
    route_limit_s: float = MIN_ROUTE_LIMIT_S,
) -> list[CriticalityRow]:
    """Rank bridge/road/transit edge groups by people cut off and fixed-cohort delta."""
    hnodes = np.asarray(hex_nodes, dtype=np.int32)
    hpop = np.asarray(hex_pop, dtype=np.float64)
    eff_limit = float(max(route_limit_s, MIN_ROUTE_LIMIT_S))

    base_rev = apply_edge_mask(base_edge_weights, None, bundle.rev_pos_to_edge_id)
    base_dist = route_reverse_multisource(
        bundle, facility_nodes, base_rev, limit_s=eff_limit, return_predecessors=False
    ).dist[hnodes]

    rows: list[CriticalityRow] = []
    disabled = np.zeros(bundle.n_edges, dtype=bool)
    for gid, eids in edge_groups.items():
        disabled[:] = False
        if eids:
            disabled[_checked_edge_ids(eids, bundle.n_edges)] = True
        rev_w = apply_edge_mask(base_edge_weights, disabled, bundle.rev_pos_to_edge_id)
        scen_dist = route_reverse_multisource(
            bundle, facility_nodes, rev_w, limit_s=eff_limit, return_predecessors=False
        ).dist[hnodes]
        kpi = compute_kpis(
            base_dist,
            scen_dist,
            hpop,
            limit_s=limit_s,
            search_limit_s=eff_limit,
            sensitivities_s=(),
        )
        rows.append(
            CriticalityRow(
                group_id=gid,
                name=(names or {}).get(gid, gid),
                edge_ids=[int(x) for x in eids],
                people_cut_off=kpi.people_cut_off,
                pct_cut_off=kpi.pct_cut_off,
                fixed_cohort_delta_s=0.0 if np.isnan(kpi.fixed_cohort_delta_s) else kpi.fixed_cohort_delta_s,
                reachable_only_mean_s=0.0 if np.isnan(kpi.reachable_only_mean_s) else kpi.reachable_only_mean_s,
            )
        )

    rows.sort(key=lambda r: (-r.people_cut_off, -r.fixed_cohort_delta_s, r.group_id))
    return rows


def paired_criticality(
    bundle: GraphBundle,
    edge_groups: dict[str, list[int]],
    facility_nodes: np.ndarray | list[int],
    hex_nodes: np.ndarray,
    hex_pop: np.ndarray,
    base_edge_weights: np.ndarray,
    *,
    top_m: int = 10,
    limit_s: float = 1800.0,
    route_limit_s: float = MIN_ROUTE_LIMIT_S,
) -> list[CriticalityRow]:
    """Optional T24 paired failure ranking over the top-M single-edge groups."""
    singles = rank_single_edge_criticality(
        bundle, edge_groups, facility_nodes, hex_nodes, hex_pop, base_edge_weights,
        limit_s=limit_s, route_limit_s=route_limit_s,
    )[:top_m]
    pairs: dict[str, list[int]] = {}
    names: dict[str, str] = {}
    for a, b in combinations(singles, 2):
        pid = f"{a.group_id}+{b.group_id}"
        pairs[pid] = list(dict.fromkeys(a.edge_ids + b.edge_ids))
        names[pid] = f"{a.name} + {b.name}"
    return rank_single_edge_criticality(
        bundle, pairs, facility_nodes, hex_nodes, hex_pop, base_edge_weights,
        names=names, limit_s=limit_s, route_limit_s=route_limit_s,
    )


def monte_carlo_criticality(
    bundle: GraphBundle,
    edge_groups: dict[str, list[int]],
    facility_nodes: np.ndarray | list[int],
    hex_nodes: np.ndarray,
    hex_pop: np.ndarray,
    base_edge_weights: np.ndarray,
    *,
    fail_prob: float = 0.25,
    n_samples: int = 64,
    seed: int = 20270101,
    limit_s: float = 1800.0,
    route_limit_s: float = MIN_ROUTE_LIMIT_S,
) -> dict[str, float]:
    """Optional T24 seeded Monte Carlo mean cut-off contribution per edge group."""
    rng = np.random.default_rng(seed)
    group_ids = list(edge_groups.keys())
    if not group_ids or n_samples <= 0:
        return {}

    hnodes = np.asarray(hex_nodes, dtype=np.int32)
    hpop = np.asarray(hex_pop, dtype=np.float64)
    eff_limit = float(max(route_limit_s, MIN_ROUTE_LIMIT_S))
    base_rev = apply_edge_mask(base_edge_weights, None, bundle.rev_pos_to_edge_id)
    base_dist = route_reverse_multisource(
        bundle, facility_nodes, base_rev, limit_s=eff_limit, return_predecessors=False
    ).dist[hnodes]

    # ponytail: simple difference of conditional sample means (fast, deterministic)
    hit_sum = np.zeros(len(group_ids), dtype=np.float64)
    hit_cnt = np.zeros(len(group_ids), dtype=np.int32)
    miss_sum = np.zeros(len(group_ids), dtype=np.float64)
    miss_cnt = np.zeros(len(group_ids), dtype=np.int32)
    disabled = np.zeros(bundle.n_edges, dtype=bool)

    for _ in range(n_samples):
        draws = rng.random(len(group_ids)) < fail_prob
        disabled[:] = False
        for i, fail in enumerate(draws):
            if fail and edge_groups[group_ids[i]]:
                disabled[_checked_edge_ids(edge_groups[group_ids[i]], bundle.n_edges)] = True
        rev_w = apply_edge_mask(base_edge_weights, disabled, bundle.rev_pos_to_edge_id)
        scen_dist = route_reverse_multisource(
            bundle, facility_nodes, rev_w, limit_s=eff_limit, return_predecessors=False
        ).dist[hnodes]
        cut = compute_kpis(base_dist, scen_dist, hpop, limit_s=limit_s, sensitivities_s=()).people_cut_off
        hit_sum[draws] += cut
        hit_cnt[draws] += 1
        miss_sum[~draws] += cut
        miss_cnt[~draws] += 1

    out: dict[str, float] = {}
    for i, gid in enumerate(group_ids):
        if hit_cnt[i] == 0 or miss_cnt[i] == 0:
            out[gid] = float("nan")
        else:
            out[gid] = float((hit_sum[i] / hit_cnt[i]) - (miss_sum[i] / miss_cnt[i]))
    return out


def rank_arterial_and_transit_criticality(
    bundle: GraphBundle,
    facility_nodes: np.ndarray | list[int],
    hex_nodes: np.ndarray,
    hex_pop: np.ndarray,
    base_edge_weights: np.ndarray,
    *,
    max_arterial_groups: int = 20,
    max_transit_groups: int = 20,
    limit_s: float = 1800.0,
    route_limit_s: float = MIN_ROUTE_LIMIT_S,
) -> dict[str, list[CriticalityRow]]:
    """T24B: Rank critical non-bridge arterial roads (by osm_way_id) and transit route patterns.

    Uses ``rank_single_edge_criticality`` over grouped edge indices, selecting the
    longest arterial ways and largest transit patterns up to the supplied caps.
    """
    from anvexa.graph.multimodal import EdgeFlag, EdgeLayer

    # Group non-bridge arterial road edges (WALK/VEHICLE) by osm_way_id
    bridge_bits = int(EdgeFlag.BRIDGE | EdgeFlag.RIVER_BRIDGE | EdgeFlag.DRY_FLYOVER)
    road_groups: dict[int, list[int]] = {}
    road_len: dict[int, float] = {}
    transit_groups: dict[int, list[int]] = {}

    for eid in range(bundle.n_edges):
        lyr = int(bundle.layer[eid])
        if lyr in (int(EdgeLayer.WALK), int(EdgeLayer.VEHICLE)):
            if int(bundle.flags[eid]) & bridge_bits:
                continue
            wid = int(bundle.osm_way_id[eid])
            if wid > 0:
                road_groups.setdefault(wid, []).append(eid)
                road_len[wid] = road_len.get(wid, 0.0) + float(bundle.len_m[eid])
        elif lyr in (int(EdgeLayer.BUS_RIDE), int(EdgeLayer.METRO_RIDE)):
            rpid = int(bundle.route_pattern_id[eid])
            if rpid >= 0:
                transit_groups.setdefault(rpid, []).append(eid)

    top_wids = sorted(road_groups.keys(), key=lambda w: (-road_len.get(w, 0.0), w))[:max_arterial_groups]
    arterial_dict = {f"way:{w}": road_groups[w] for w in top_wids}
    arterial_names = {f"way:{w}": f"Arterial way:{w}" for w in top_wids}

    top_rpids = sorted(transit_groups.keys(), key=lambda p: (-len(transit_groups[p]), p))[:max_transit_groups]
    transit_dict = {f"pattern:{p}": transit_groups[p] for p in top_rpids}
    transit_names = {f"pattern:{p}": f"Transit pattern:{p}" for p in top_rpids}

    arterial_rows = (
        rank_single_edge_criticality(
            bundle,
            arterial_dict,
            facility_nodes,
            hex_nodes,
            hex_pop,
            base_edge_weights,
            names=arterial_names,
            limit_s=limit_s,
            route_limit_s=route_limit_s,
        )
        if arterial_dict
        else []
    )
    transit_rows = (
        rank_single_edge_criticality(
            bundle,
            transit_dict,
            facility_nodes,
            hex_nodes,
            hex_pop,
            base_edge_weights,
            names=transit_names,
            limit_s=limit_s,
            route_limit_s=route_limit_s,
        )
        if transit_dict
        else []
    )
    return {"arterials": arterial_rows, "transit_patterns": transit_rows}


@dataclass(frozen=True)
class BetweennessRow:
    group_id: str
    edge_ids: list[int]
    betweenness: float
    len_m: float
    is_river_bridge: bool


def compute_arterial_edge_betweenness(
    bundle: GraphBundle,
    *,
    min_speed_mps: float = 8.0,
    min_len_m: float = 150.0,
    include_river_bridges: bool = True,
    cutoff_s: float | None = 3600.0,
    edge_groups: dict[str, list[int]] | None = None,
) -> list[BetweennessRow]:
    """Compute igraph edge betweenness strictly on an arterial skeleton (never the full graph).

    Only ``EdgeLayer.VEHICLE`` (layer == 1) edges with finite ``w_vehicle`` that are either
    river bridges (when ``include_river_bridges=True``) or meet ``speed >= min_speed_mps`` /
    ``len_m >= min_len_m`` are included. Walk, bus, metro, board, alight, and transfer layers
    are always excluded (avoiding trap T-13).
    """
    import igraph as ig

    from anvexa.graph.multimodal import EdgeFlag, EdgeLayer

    if bundle.n_edges == 0 or bundle.n_nodes == 0:
        return []

    is_veh = (bundle.layer == int(EdgeLayer.VEHICLE)) & np.isfinite(bundle.w_vehicle)
    if not np.any(is_veh):
        return []

    len_m = bundle.len_m.astype(np.float64, copy=False)
    w_veh = bundle.w_vehicle.astype(np.float64, copy=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed_mps = np.where(is_veh & (len_m > 0.0), len_m / np.maximum(w_veh, 1e-9), 0.0)
    is_rb = (bundle.flags & np.uint32(EdgeFlag.RIVER_BRIDGE)) != 0

    keep = is_veh & (
        (speed_mps >= float(min_speed_mps))
        | (len_m >= float(min_len_m))
        | (is_rb if include_river_bridges else False)
    )
    if edge_groups:
        # Ensure explicitly requested group vehicle edges are present on the skeleton.
        for eids in edge_groups.values():
            for eid in eids:
                if 0 <= int(eid) < bundle.n_edges and bool(is_veh[int(eid)]):
                    keep[int(eid)] = True

    kept_eids = np.flatnonzero(keep)
    if kept_eids.size == 0:
        return []

    # Map edge_id -> (u, v) from forward CSR arrays
    counts = np.diff(bundle.indptr)
    rows_csr = np.repeat(np.arange(bundle.n_nodes, dtype=np.int32), counts)
    edge_u = np.full(bundle.n_edges, -1, dtype=np.int32)
    edge_v = np.full(bundle.n_edges, -1, dtype=np.int32)
    edge_u[bundle.edge_id_of_csr_pos] = rows_csr
    edge_v[bundle.edge_id_of_csr_pos] = bundle.indices

    # Compact active vertices only so igraph never allocates isolated non-skeleton nodes
    ku = edge_u[kept_eids]
    kv = edge_v[kept_eids]
    valid_ep = (ku >= 0) & (kv >= 0)
    kept_eids = kept_eids[valid_ep]
    ku = ku[valid_ep]
    kv = kv[valid_ep]
    if kept_eids.size == 0:
        return []

    uniq_nodes, inv = np.unique(np.concatenate([ku, kv]), return_inverse=True)
    m = len(kept_eids)
    mu = inv[:m].tolist()
    mv = inv[m:].tolist()
    weights = w_veh[kept_eids].tolist()

    g = ig.Graph(n=int(len(uniq_nodes)), edges=list(zip(mu, mv)), directed=True)
    eb_vals = g.edge_betweenness(
        directed=True,
        weights=weights,
        cutoff=float(cutoff_s) if cutoff_s is not None else None,
    )
    eb_by_eid = {int(eid): float(val) for eid, val in zip(kept_eids.tolist(), eb_vals)}

    out: list[BetweennessRow] = []
    if edge_groups is not None:
        for gid in sorted(edge_groups.keys()):
            eids = [int(x) for x in edge_groups[gid] if 0 <= int(x) < bundle.n_edges]
            scores = [eb_by_eid[e] for e in eids if e in eb_by_eid]
            score = float(max(scores)) if scores else 0.0
            grp_len = float(sum(max(0.0, float(len_m[e])) for e in eids if int(bundle.layer[e]) == int(EdgeLayer.VEHICLE)))
            grp_rb = any(bool(is_rb[e]) for e in eids)
            out.append(
                BetweennessRow(
                    group_id=gid,
                    edge_ids=eids,
                    betweenness=score,
                    len_m=grp_len,
                    is_river_bridge=grp_rb,
                )
            )
    else:
        grouped: dict[str, list[int]] = {}
        for eid in kept_eids.tolist():
            wid = int(bundle.osm_way_id[eid])
            gid = f"way:{wid}" if wid > 0 else f"edge:{eid}"
            grouped.setdefault(gid, []).append(eid)
        for gid in sorted(grouped.keys()):
            eids = sorted(grouped[gid])
            score = float(max(eb_by_eid[e] for e in eids))
            grp_len = float(sum(max(0.0, float(len_m[e])) for e in eids))
            grp_rb = any(bool(is_rb[e]) for e in eids)
            out.append(
                BetweennessRow(
                    group_id=gid,
                    edge_ids=eids,
                    betweenness=score,
                    len_m=grp_len,
                    is_river_bridge=grp_rb,
                )
            )

    out.sort(key=lambda r: (-r.betweenness, r.group_id))
    return out


_RAW_WAY_ID_RE = re.compile(r"^\s*way\s*:\s*\d+\s*$", re.IGNORECASE)
_PLACEHOLDER_LABELS = frozenset({"", "nan", "none", "null", "unnamed"})
CRITICALITY_HONESTY_NOTE = "rank by people impact; centrality alone can mislead"


def _clean_bridge_label(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in _PLACEHOLDER_LABELS or _RAW_WAY_ID_RE.match(text):
        return ""
    return text


def resolve_bridge_display_name(
    raw_name: str | None,
    nearby_road_name: str | None = None,
    ward_or_area: str | None = None,
) -> str:
    """Resolve a human-readable display name for a bridge without exposing raw ``way:<id>``.

    Fallback chain:
    1. OSM ``raw_name`` if non-empty and not a raw ``way:<id>`` placeholder.
    2. Nearest named road (``nearby_road_name``) if non-empty and not ``way:<id>``.
    3. ``"unnamed bridge near <ward_or_area>"`` (or ``"unnamed bridge near unknown area"``).
    """
    cleaned_raw = _clean_bridge_label(raw_name)
    if cleaned_raw:
        return cleaned_raw
    cleaned_road = _clean_bridge_label(nearby_road_name)
    if cleaned_road:
        return cleaned_road
    cleaned_area = _clean_bridge_label(ward_or_area)
    if cleaned_area:
        return f"unnamed bridge near {cleaned_area}"
    return "unnamed bridge near unknown area"


def compute_exceedance_probability(
    samples: np.ndarray | Sequence[float],
    threshold: float = 10000.0,
) -> float:
    """Empirical exceedance probability P(sample >= threshold) over finite MC samples."""
    arr = np.asarray(samples, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr >= float(threshold)))


def compute_kendall_tau_b_with_ci(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    *,
    seed: int = 20270101,
    n_boot: int = 2000,
    ci_level: float = 0.95,
) -> dict[str, Any]:
    """Compute tie-aware Kendall tau-b with deterministic percentile bootstrap CI.

    Handles ties, short inputs (n < 2), and constant arrays cleanly without returning NaN.
    """
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.shape != ya.shape:
        raise ValueError("x and y must have the same length")

    finite = np.isfinite(xa) & np.isfinite(ya)
    xa = xa[finite]
    ya = ya[finite]
    n = int(xa.size)
    n_unique_x = int(np.unique(xa).size) if n > 0 else 0
    n_unique_y = int(np.unique(ya).size) if n > 0 else 0

    if n < 2 or n_unique_x < 2 or n_unique_y < 2:
        return {
            "tau": 0.0,
            "p": 1.0,
            "ci_95_low": 0.0,
            "ci_95_high": 0.0,
            "n_bridges": n,
            "n_boot": int(max(0, n_boot)),
            "n_boot_valid": 0,
            "seed": int(seed),
            "degenerate": True,
            "n_unique_x": n_unique_x,
            "n_unique_y": n_unique_y,
            "note": CRITICALITY_HONESTY_NOTE,
        }

    res = kendalltau(xa, ya, variant="b")
    tau = float(res.statistic) if math.isfinite(float(res.statistic)) else 0.0
    pval = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0

    alpha = max(0.0, min(1.0, 1.0 - float(ci_level)))
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    rng = np.random.default_rng(int(seed))
    boot_vals: list[float] = []
    for _ in range(int(max(0, n_boot))):
        idx = rng.integers(0, n, size=n)
        bx = xa[idx]
        by = ya[idx]
        if bx.min() == bx.max() or by.min() == by.max():
            continue
        br = kendalltau(bx, by, variant="b")
        bt = float(br.statistic)
        if math.isfinite(bt):
            boot_vals.append(bt)

    if boot_vals:
        b_arr = np.asarray(boot_vals, dtype=np.float64)
        ci_lo, ci_hi = np.percentile(b_arr, [lo_q, hi_q])
        ci_low = float(ci_lo)
        ci_high = float(ci_hi)
        degenerate = False
    else:
        ci_low = float("nan")
        ci_high = float("nan")
        degenerate = True

    return {
        "tau": tau,
        "p": pval,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "n_bridges": n,
        "n_boot": int(max(0, n_boot)),
        "n_boot_valid": len(boot_vals),
        "seed": int(seed),
        "degenerate": degenerate,
        "n_unique_x": n_unique_x,
        "n_unique_y": n_unique_y,
        "note": CRITICALITY_HONESTY_NOTE,
    }


def _normalize_preset_row(row: CriticalityRow | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(row, CriticalityRow):
        return {
            "rank": None,
            "bridge_id": str(row.group_id),
            "name": str(row.name),
            "edge_ids": [int(e) for e in row.edge_ids],
            "people_affected": float(row.people_cut_off),
            "cut_off_pct_if_closed": float(row.pct_cut_off * 100.0),
            "mean_delta_s": float(row.fixed_cohort_delta_s),
        }
    if isinstance(row, Mapping):
        bid = str(row.get("bridge_id") or row.get("group_id") or row.get("id") or "")
        name = str(row.get("name") or row.get("display_name") or bid)
        raw_eids = row.get("edge_ids") or []
        eids = [int(e) for e in raw_eids]
        people = float(
            row["people_affected"]
            if "people_affected" in row and row["people_affected"] is not None
            else row.get("people_cut_off", 0.0)
        )
        if "cut_off_pct_if_closed" in row and row["cut_off_pct_if_closed"] is not None:
            pct = float(row["cut_off_pct_if_closed"])
        else:
            pct = float(row.get("pct_cut_off", 0.0)) * 100.0
        delta = float(
            row["mean_delta_s"]
            if "mean_delta_s" in row and row["mean_delta_s"] is not None
            else row.get("fixed_cohort_delta_s", 0.0)
        )
        raw_rank = row.get("rank")
        rank_val = int(raw_rank) if raw_rank is not None else None
        return {
            "rank": rank_val,
            "bridge_id": bid,
            "name": name,
            "edge_ids": eids,
            "people_affected": people,
            "cut_off_pct_if_closed": pct,
            "mean_delta_s": delta,
        }
    raise TypeError(f"Unsupported criticality row type: {type(row).__name__}")


def build_critical_bridge_preset(
    criticality_rows: Sequence[CriticalityRow | Mapping[str, Any]],
    k: int = 3,
    *,
    preset_id: str = "critical_bridges",
    label: str | None = None,
) -> dict[str, Any]:
    """Generate a data-driven bridge closure preset strictly from top-k criticality rows.

    If every row carries an explicit ``rank``, rows are ordered by ``(rank, bridge_id)`` to
    match the ranking file verbatim; otherwise they are ordered by
    ``(-people_affected, -mean_delta_s, bridge_id)``.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    normalized = [_normalize_preset_row(r) for r in criticality_rows]
    if normalized and all(r["rank"] is not None for r in normalized):
        normalized.sort(key=lambda r: (int(r["rank"]), r["bridge_id"]))
    else:
        normalized.sort(key=lambda r: (-r["people_affected"], -r["mean_delta_s"], r["bridge_id"]))

    selected = normalized[: int(k)] if k > 0 else []
    bridges_out: list[dict[str, Any]] = []
    blocked_bridge_ids: list[str] = []
    blocked_edge_ids: list[int] = []
    seen_eids: set[int] = set()
    for idx, item in enumerate(selected, start=1):
        rank_out = item["rank"] if item["rank"] is not None else idx
        bridges_out.append(
            {
                "rank": int(rank_out),
                "bridge_id": item["bridge_id"],
                "name": item["name"],
                "people_affected": round(item["people_affected"], 2),
                "cut_off_pct_if_closed": round(item["cut_off_pct_if_closed"], 4),
                "mean_delta_s": round(item["mean_delta_s"], 2),
            }
        )
        blocked_bridge_ids.append(item["bridge_id"])
        for eid in item["edge_ids"]:
            if eid not in seen_eids:
                seen_eids.add(eid)
                blocked_edge_ids.append(eid)

    return {
        "preset_id": str(preset_id),
        "label": label or f"Top-{len(bridges_out)} critical bridges",
        "k": int(k),
        "blocked_bridge_ids": blocked_bridge_ids,
        "blocked_edge_ids": blocked_edge_ids,
        "bridges": bridges_out,
        "generated_from": "criticality_ranking",
    }
