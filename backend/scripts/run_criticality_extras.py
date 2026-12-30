"""Track 1 Extras: All-241 river-bridge criticality, Kendall tau-b (2000-boot CI),
paired top-15 failures, seeded Monte Carlo (N=200) with P(cut_off >= 10000),
unnamed-bridge name resolution, and data-driven critical_bridges preset generation.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from anvexa.api.loader import (
    LiveCityBundle,
    _facility_pool,
    load_live_snapshot,
    resolve_live_discharge_stage,
)
from anvexa.config import AssumptionsConfig, load_assumptions, load_city_profile
from anvexa.graph.csr_engine import build_view_weights, propagate_bus_closures
from anvexa.graph.multimodal import EdgeFlag, EdgeLayer, ModeView
from anvexa.graph.router import MIN_ROUTE_LIMIT_S, route_reverse_multisource
from anvexa.metrics.accessibility import compute_kpis
from anvexa.metrics.criticality import (
    CRITICALITY_HONESTY_NOTE,
    _clean_bridge_label,
    build_critical_bridge_preset,
    compute_arterial_edge_betweenness,
    compute_exceedance_probability,
    compute_kendall_tau_b_with_ci,
    resolve_bridge_display_name,
)

SEED = 20270101
DISCHARGE_CUSECS = 40000
MC_SAMPLES = 200
MC_FAIL_PROB = 0.25
MC_CUTOFF_THRESHOLD = 10000.0
KENDALL_BOOT_N = 2000
PAIRED_TIMEOUT_S = 60.0

_ROAD_CLASS_PRIORITY: dict[str, int] = {
    "motorway": 0,
    "trunk": 1,
    "primary": 2,
    "secondary": 3,
    "tertiary": 4,
    "motorway_link": 5,
    "trunk_link": 5,
    "primary_link": 6,
    "secondary_link": 6,
    "tertiary_link": 6,
    "unclassified": 7,
    "residential": 8,
    "living_street": 9,
    "service": 10,
    "pedestrian": 11,
    "footway": 12,
    "path": 13,
}


def _precompute_base_views(
    live: LiveCityBundle,
    assumptions: AssumptionsConfig,
    fac_nodes: np.ndarray,
) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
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
    return base_views, base_best


def _eval_mask_3views(
    live: LiveCityBundle,
    fac_nodes: np.ndarray,
    base_views: tuple[np.ndarray, ...],
    base_hex: np.ndarray,
    hex_nodes: np.ndarray,
    hex_pop: np.ndarray,
    mask_csr: np.ndarray,
    limit_s: float,
) -> tuple[float, float, float]:
    scen_best = np.full(live.graph.n_nodes, np.inf, dtype=np.float64)
    for bw in base_views:
        masked = bw.copy()
        masked[mask_csr] = np.inf
        r = route_reverse_multisource(
            live.graph, fac_nodes, masked, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=False
        )
        np.minimum(scen_best, r.dist, out=scen_best)
    kpi = compute_kpis(base_hex, scen_best[hex_nodes], hex_pop, limit_s=limit_s, sensitivities_s=())
    delta = 0.0 if math.isnan(kpi.fixed_cohort_delta_s) else float(kpi.fixed_cohort_delta_s)
    return float(kpi.people_cut_off), float(kpi.pct_cut_off), delta


def _percentile_ci_90(values: np.ndarray) -> tuple[float, float]:
    if values.size == 0:
        return 0.0, 0.0
    lo, hi = np.percentile(values, [5.0, 95.0])
    return float(lo), float(hi)


def _bootstrap_diff_ci_90(
    hit_vals: np.ndarray,
    miss_vals: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 500,
) -> tuple[float, float, float]:
    if hit_vals.size == 0 or miss_vals.size == 0:
        return 0.0, 0.0, 0.0
    point = float(np.mean(hit_vals) - np.mean(miss_vals))
    diffs = np.empty(n_boot, dtype=np.float64)
    nh, nm = hit_vals.size, miss_vals.size
    for b in range(n_boot):
        bh = hit_vals[rng.integers(0, nh, size=nh)]
        bm = miss_vals[rng.integers(0, nm, size=nm)]
        diffs[b] = float(np.mean(bh) - np.mean(bm))
    lo, hi = np.percentile(diffs, [5.0, 95.0])
    return point, float(lo), float(hi)


def _lookup_ward_names(
    bridges: list[Any],
    wards_geojson: dict[str, Any] | None,
) -> dict[str, str]:
    """Map each bridge ID to its containing ward (or nearest ward polygon) name."""
    out: dict[str, str] = {}
    features = (wards_geojson or {}).get("features") or []
    if not features:
        return out
    try:
        from shapely.geometry import Point, shape
    except Exception:
        return out

    polys: list[tuple[Any, str]] = []
    for feat in features:
        geom = feat.get("geometry")
        props = feat.get("properties") or {}
        wname = str(
            props.get("Name2")
            or props.get("name")
            or props.get("Name1")
            or props.get("ward_name")
            or ""
        ).strip()
        if not geom or not wname:
            continue
        try:
            polys.append((shape(geom), wname))
        except Exception:
            continue
    if not polys:
        return out

    for b in bridges:
        pt = Point(float(b.lon), float(b.lat))
        found = ""
        for poly, wname in polys:
            if poly.contains(pt) or poly.touches(pt):
                found = wname
                break
        if not found:
            best_dist = float("inf")
            for poly, wname in polys:
                d = poly.distance(pt)
                if d < best_dist:
                    best_dist = d
                    found = wname
        if found:
            out[str(b.id)] = found
    return out


def _lookup_connected_osm_roads(
    unnamed_bridge_ids: list[str],
    osm_pbf_path: Path | None,
) -> dict[str, str]:
    """Stream OSM PBF once/twice to find named highway ways sharing a node with unnamed bridges."""
    if not unnamed_bridge_ids or osm_pbf_path is None or not osm_pbf_path.is_file():
        return {}
    try:
        import osmium
    except Exception:
        return {}

    target_wids: dict[int, str] = {}
    for bid in unnamed_bridge_ids:
        if bid.startswith("way:"):
            try:
                target_wids[int(bid.split(":", 1)[1])] = bid
            except ValueError:
                continue
    if not target_wids:
        return {}

    # Pass 1: collect OSM node IDs belonging to each unnamed bridge way.
    node_to_bids: dict[int, list[str]] = {}
    direct_name: dict[str, str] = {}

    class _BridgeNodeCollector(osmium.SimpleHandler):
        def way(self, w: Any) -> None:
            bid = target_wids.get(int(w.id))
            if bid is None:
                return
            nm = _clean_bridge_label(w.tags.get("name"))
            if nm:
                direct_name[bid] = nm
            for n in w.nodes:
                node_to_bids.setdefault(int(n.ref), []).append(bid)

    _BridgeNodeCollector().apply_file(str(osm_pbf_path), locations=False)
    if not node_to_bids:
        return direct_name

    # Pass 2: find named highway ways sharing any node with those unnamed bridges.
    best_road: dict[str, tuple[int, str]] = {}

    class _ConnectedRoadFinder(osmium.SimpleHandler):
        def way(self, w: Any) -> None:
            wid = int(w.id)
            if wid in target_wids:
                return
            hw = w.tags.get("highway")
            if not hw:
                return
            rname = _clean_bridge_label(w.tags.get("name"))
            if not rname:
                return
            prio = _ROAD_CLASS_PRIORITY.get(str(hw), 20)
            for n in w.nodes:
                hits = node_to_bids.get(int(n.ref))
                if not hits:
                    continue
                for bid in hits:
                    cur = best_road.get(bid)
                    if cur is None or (prio, rname) < cur:
                        best_road[bid] = (prio, rname)

    _ConnectedRoadFinder().apply_file(str(osm_pbf_path), locations=False)

    out = dict(direct_name)
    for bid, (_prio, rname) in best_road.items():
        out.setdefault(bid, rname)
    return out


def _resolve_all_bridge_names(
    river_bridges: list[Any],
    live: LiveCityBundle,
    repo_root: Path,
    profile: Any,
) -> tuple[dict[str, dict[str, str]], dict[str, int]]:
    ward_map = _lookup_ward_names(river_bridges, live.wards_geojson)
    unnamed_ids = [str(b.id) for b in river_bridges if not _clean_bridge_label(b.name)]

    raw_osm_pbf = (profile.raw_files or {}).get("osm_pbf") if hasattr(profile, "raw_files") else None
    pbf_path = (repo_root / raw_osm_pbf) if raw_osm_pbf else None
    if pbf_path is not None and not pbf_path.is_file() and Path(raw_osm_pbf).is_file():
        pbf_path = Path(raw_osm_pbf)
    road_map = _lookup_connected_osm_roads(unnamed_ids, pbf_path)

    resolved: dict[str, dict[str, str]] = {}
    source_counts = {"osm_name": 0, "nearby_road": 0, "ward_fallback": 0}
    for b in river_bridges:
        bid = str(b.id)
        raw_clean = _clean_bridge_label(b.name)
        nearby_road = road_map.get(bid, "")
        ward_name = ward_map.get(bid, "")
        display = resolve_bridge_display_name(raw_clean or None, nearby_road or None, ward_name or None)
        if raw_clean:
            src = "osm_name"
        elif _clean_bridge_label(nearby_road):
            src = "nearby_road"
        else:
            src = "ward_fallback"
        source_counts[src] += 1
        resolved[bid] = {
            "raw_name": str(b.name),
            "display_name": display,
            "name_source": src,
            "nearby_road_name": nearby_road,
            "ward_name": ward_name,
        }
    return resolved, source_counts


def run_extras(
    snapshot_dir: Path,
    profile_path: Path,
    assumptions_path: Path,
    crit_preset_path: Path,
    out_path: Path,
    *,
    discharge_cusecs: int = DISCHARGE_CUSECS,
    mc_samples: int = MC_SAMPLES,
    mc_fail_prob: float = MC_FAIL_PROB,
    mc_cutoff_threshold: float = MC_CUTOFF_THRESHOLD,
    kendall_boot_n: int = KENDALL_BOOT_N,
    seed: int = SEED,
    paired_timeout_s: float = PAIRED_TIMEOUT_S,
) -> dict[str, Any]:
    t_total0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[2]
    profile = load_city_profile(profile_path)
    assumptions = load_assumptions(assumptions_path)
    live = load_live_snapshot(snapshot_dir, assumptions, profile=profile)
    _crit_preset = json.loads(crit_preset_path.read_text(encoding="utf-8")) if crit_preset_path.is_file() else {}

    if live.snapshot_mode != "full":
        raise RuntimeError(f"Expected full snapshot mode, got {live.snapshot_mode!r}")

    river_bridges = [b for b in live.bridges if b.kind == "river_bridge"]
    if not river_bridges:
        raise ValueError("No river_bridge assets found in snapshot")

    # Resolve display names for ALL river bridges (never raw way:<id>).
    t_name0 = time.perf_counter()
    name_meta_by_bid, name_source_counts = _resolve_all_bridge_names(river_bridges, live, repo_root, profile)
    name_ms = (time.perf_counter() - t_name0) * 1000.0

    _fi, fac_nodes, _n2f = _facility_pool(live, "hospital")
    valid_hex = live.hex_snap_nodes >= 0
    hex_nodes = live.hex_snap_nodes[valid_hex]
    hex_pop = live.hex_pop[valid_hex]
    limit_s = float(assumptions.hospital_limit_s.value)

    d_val, stage_m = resolve_live_discharge_stage(live, discharge_cusecs, None)

    t0 = time.perf_counter()
    base_views, base_best = _precompute_base_views(live, assumptions, fac_nodes)
    base_hex = base_best[hex_nodes]
    base_ms = (time.perf_counter() - t0) * 1000.0

    # Precompute propagated CSR closure masks for ALL 241 river bridges.
    t0 = time.perf_counter()
    br_by_id = {str(b.id): b for b in river_bridges}
    all_groups: dict[str, list[int]] = {}
    prop_csr_by_bid: dict[str, np.ndarray] = {}
    disabled = np.zeros(live.graph.n_edges, dtype=bool)
    for b in river_bridges:
        bid = str(b.id)
        eids = list(live.bridge_edge_ids.get(bid, []))
        all_groups[bid] = eids
        disabled[:] = False
        if eids:
            disabled[np.asarray(eids, dtype=np.int32)] = True
        eff = propagate_bus_closures(live.graph, disabled)
        prop_csr_by_bid[bid] = eff[live.graph.rev_pos_to_edge_id]
    prep_ms = (time.perf_counter() - t0) * 1000.0

    # --- 1) Full all-241 single-bridge criticality (3-view + propagated bus closures) ---
    t_all0 = time.perf_counter()
    all_single_rows: list[dict[str, Any]] = []
    for b in river_bridges:
        bid = str(b.id)
        cut, pct, delta = _eval_mask_3views(
            live, fac_nodes, base_views, base_hex, hex_nodes, hex_pop, prop_csr_by_bid[bid], limit_s
        )
        nm = name_meta_by_bid[bid]
        all_single_rows.append(
            {
                "bridge_id": bid,
                "name": nm["display_name"],
                "raw_name": nm["raw_name"],
                "name_source": nm["name_source"],
                "nearby_road_name": nm["nearby_road_name"],
                "ward_name": nm["ward_name"],
                "kind": "river_bridge",
                "discharge_threshold": int(b.discharge_threshold),
                "people_affected": round(cut, 2),
                "cut_off_pct_if_closed": round(pct * 100.0, 4),
                "mean_delta_s": round(delta, 2),
                "edge_ids": all_groups[bid],
                "people_affected_raw": cut,
                "delta_s_raw": delta,
                "lon": float(b.lon),
                "lat": float(b.lat),
            }
        )
    all_single_rows.sort(
        key=lambda r: (-r["people_affected_raw"], -r["delta_s_raw"], r["bridge_id"])
    )
    for rank, row in enumerate(all_single_rows, start=1):
        row["rank"] = rank
    all_241_ms = (time.perf_counter() - t_all0) * 1000.0

    top15 = all_single_rows[:15]
    top_ids = [r["bridge_id"] for r in top15]
    single_by_bid = {r["bridge_id"]: r for r in all_single_rows}

    top15_closed_at_discharge = [
        {
            "rank": int(item["rank"]),
            "bridge_id": item["bridge_id"],
            "name": item["name"],
            "discharge_threshold": int(item["discharge_threshold"]),
        }
        for item in top15
        if int(item["discharge_threshold"]) <= int(d_val)
    ]

    # --- 2) Paired failures (Top-15 = 105 pairs; fall back to Top-10 if > paired_timeout_s) ---
    pair_candidates = list(combinations(top_ids, 2))
    paired_top_m = len(top_ids)
    paired_rows: list[dict[str, Any]] = []
    t_pair0 = time.perf_counter()
    fell_back_top10 = False
    for idx_p, (bid_a, bid_b) in enumerate(pair_candidates):
        if idx_p == 15 and paired_top_m > 10:
            est_total_s = (time.perf_counter() - t_pair0) / 15.0 * len(pair_candidates)
            if est_total_s > paired_timeout_s:
                fell_back_top10 = True
                paired_top_m = 10
                allowed = set(top_ids[:10])
                pair_candidates = [(a, b) for a, b in combinations(top_ids[:10], 2)]
                paired_rows = [r for r in paired_rows if r["bridge_a"] in allowed and r["bridge_b"] in allowed]
                break
        mask_csr = prop_csr_by_bid[bid_a] | prop_csr_by_bid[bid_b]
        cut, pct, delta = _eval_mask_3views(
            live, fac_nodes, base_views, base_hex, hex_nodes, hex_pop, mask_csr, limit_s
        )
        single_sum = float(single_by_bid[bid_a]["people_affected_raw"]) + float(
            single_by_bid[bid_b]["people_affected_raw"]
        )
        paired_rows.append(
            {
                "pair_id": f"{bid_a}+{bid_b}",
                "bridge_a": bid_a,
                "name_a": single_by_bid[bid_a]["name"],
                "bridge_b": bid_b,
                "name_b": single_by_bid[bid_b]["name"],
                "people_cut_off": round(cut, 2),
                "pct_cut_off": round(pct * 100.0, 3),
                "fixed_cohort_delta_s": round(delta, 2),
                "single_sum_people": round(single_sum, 2),
                "synergy_people": round(cut - single_sum, 2),
            }
        )

    if fell_back_top10:
        done_pairs = {r["pair_id"] for r in paired_rows}
        for bid_a, bid_b in pair_candidates:
            pid = f"{bid_a}+{bid_b}"
            if pid in done_pairs:
                continue
            mask_csr = prop_csr_by_bid[bid_a] | prop_csr_by_bid[bid_b]
            cut, pct, delta = _eval_mask_3views(
                live, fac_nodes, base_views, base_hex, hex_nodes, hex_pop, mask_csr, limit_s
            )
            single_sum = float(single_by_bid[bid_a]["people_affected_raw"]) + float(
                single_by_bid[bid_b]["people_affected_raw"]
            )
            paired_rows.append(
                {
                    "pair_id": pid,
                    "bridge_a": bid_a,
                    "name_a": single_by_bid[bid_a]["name"],
                    "bridge_b": bid_b,
                    "name_b": single_by_bid[bid_b]["name"],
                    "people_cut_off": round(cut, 2),
                    "pct_cut_off": round(pct * 100.0, 3),
                    "fixed_cohort_delta_s": round(delta, 2),
                    "single_sum_people": round(single_sum, 2),
                    "synergy_people": round(cut - single_sum, 2),
                }
            )

    paired_ms = (time.perf_counter() - t_pair0) * 1000.0
    paired_rows.sort(key=lambda r: (-r["people_cut_off"], -r["fixed_cohort_delta_s"], r["pair_id"]))

    # --- 3) Seeded Monte Carlo (N=200, seed 20270101) + P(cut_off >= 10000) ---
    t_mc0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_groups = len(top_ids)
    draws_mat = rng.random((mc_samples, n_groups)) < mc_fail_prob
    mc_cuts = np.empty(mc_samples, dtype=np.float64)
    mc_pcts = np.empty(mc_samples, dtype=np.float64)
    mc_deltas = np.empty(mc_samples, dtype=np.float64)
    empty_mask = np.zeros(live.graph.n_edges, dtype=bool)
    mask_buf = np.empty(live.graph.n_edges, dtype=bool)

    for s in range(mc_samples):
        mask_buf[:] = empty_mask
        row_d = draws_mat[s]
        for i in range(n_groups):
            if row_d[i]:
                mask_buf |= prop_csr_by_bid[top_ids[i]]
        if not np.any(mask_buf):
            mc_cuts[s] = 0.0
            mc_pcts[s] = 0.0
            mc_deltas[s] = 0.0
        else:
            cut, pct, delta = _eval_mask_3views(
                live, fac_nodes, base_views, base_hex, hex_nodes, hex_pop, mask_buf, limit_s
            )
            mc_cuts[s] = cut
            mc_pcts[s] = pct * 100.0
            mc_deltas[s] = delta

    cut_lo, cut_hi = _percentile_ci_90(mc_cuts)
    pct_lo, pct_hi = _percentile_ci_90(mc_pcts)
    del_lo, del_hi = _percentile_ci_90(mc_deltas)
    p_cutoff_ge_10000 = compute_exceedance_probability(mc_cuts, mc_cutoff_threshold)
    count_ge_10000 = int(np.sum(mc_cuts >= mc_cutoff_threshold))

    boot_rng = np.random.default_rng(seed + 1)
    mc_per_bridge: list[dict[str, Any]] = []
    for i, bid in enumerate(top_ids):
        hit = mc_cuts[draws_mat[:, i]]
        miss = mc_cuts[~draws_mat[:, i]]
        mean_diff, ci_lo, ci_hi = _bootstrap_diff_ci_90(hit, miss, boot_rng, n_boot=500)
        mc_per_bridge.append(
            {
                "bridge_id": bid,
                "name": single_by_bid[bid]["name"],
                "disruption_rank": int(single_by_bid[bid]["rank"]),
                "n_failed": int(hit.size),
                "n_open": int(miss.size),
                "mean_marginal_cut_off_people": round(mean_diff, 2),
                "ci_90_low_people": round(ci_lo, 2),
                "ci_90_high_people": round(ci_hi, 2),
            }
        )
    mc_per_bridge.sort(key=lambda r: (-r["mean_marginal_cut_off_people"], r["bridge_id"]))
    mc_ms = (time.perf_counter() - t_mc0) * 1000.0

    # --- 4) igraph arterial-skeleton edge betweenness over ALL 241 river bridges ---
    t_eb0 = time.perf_counter()
    is_veh = (live.graph.layer == int(EdgeLayer.VEHICLE)) & np.isfinite(live.graph.w_vehicle)
    len_m = live.graph.len_m.astype(np.float64, copy=False)
    w_veh = live.graph.w_vehicle.astype(np.float64, copy=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        spd = np.where(is_veh & (len_m > 0.0), len_m / np.maximum(w_veh, 1e-9), 0.0)
    is_rb = (live.graph.flags & np.uint32(EdgeFlag.RIVER_BRIDGE)) != 0
    skel_mask = is_veh & ((spd >= 8.0) | (len_m >= 150.0) | is_rb)
    for eids in all_groups.values():
        for eid in eids:
            if 0 <= int(eid) < live.graph.n_edges and bool(is_veh[int(eid)]):
                skel_mask[int(eid)] = True
    n_skel_edges = int(np.sum(skel_mask))

    eb_rows = compute_arterial_edge_betweenness(
        live.graph,
        min_speed_mps=8.0,
        min_len_m=150.0,
        include_river_bridges=True,
        cutoff_s=3600.0,
        edge_groups=all_groups,
    )
    eb_ms = (time.perf_counter() - t_eb0) * 1000.0

    eb_by_bid = {r.group_id: r for r in eb_rows}
    eb_rank_by_bid = {r.group_id: rank for rank, r in enumerate(eb_rows, start=1)}

    people_arr = np.array([float(item["people_affected_raw"]) for item in all_single_rows], dtype=np.float64)
    delay_arr = np.array([float(item["delta_s_raw"]) for item in all_single_rows], dtype=np.float64)
    betweenness_scores = np.array(
        [eb_by_bid[item["bridge_id"]].betweenness for item in all_single_rows], dtype=np.float64
    )
    # Tie-honest composite impact score: any bridge cutting off >0 people strictly exceeds
    # 0-cutoff bridges, ordered by people_cut_off then fixed_cohort_delta_s. Zero-impact
    # bridges remain EXACTLY tied (never tie-broken by lexicographical OSM bridge_id!).
    max_delay = float(np.max(delay_arr)) if delay_arr.size else 0.0
    impact_score = np.where(
        people_arr > 0.0,
        people_arr + max_delay + 1.0,
        delay_arr,
    )

    t_kt0 = time.perf_counter()
    # Primary: tie-honest people+delay impact score vs arterial edge betweenness over ALL 241 river bridges.
    kendall_primary = compute_kendall_tau_b_with_ci(
        impact_score, betweenness_scores, seed=seed, n_boot=kendall_boot_n
    )
    kendall_people = compute_kendall_tau_b_with_ci(
        people_arr, betweenness_scores, seed=seed, n_boot=kendall_boot_n
    )
    kendall_delay = compute_kendall_tau_b_with_ci(
        delay_arr, betweenness_scores, seed=seed, n_boot=kendall_boot_n
    )
    kt_ms = (time.perf_counter() - t_kt0) * 1000.0

    def _round_kt(d: dict[str, Any]) -> dict[str, Any]:
        return {
            "tau": round(float(d["tau"]), 4),
            "p": round(float(d["p"]), 6),
            "ci_95_low": round(float(d["ci_95_low"]), 4),
            "ci_95_high": round(float(d["ci_95_high"]), 4),
            "n_bridges": int(d["n_bridges"]),
            "n_boot": int(d["n_boot"]),
            "n_boot_valid": int(d["n_boot_valid"]),
            "seed": int(d["seed"]),
            "degenerate": bool(d["degenerate"]),
            "n_unique_x": int(d["n_unique_x"]),
            "n_unique_y": int(d["n_unique_y"]),
            "note": str(d["note"]),
        }

    kendall_primary_out = _round_kt(kendall_primary)
    kendall_people_out = _round_kt(kendall_people)
    kendall_delay_out = _round_kt(kendall_delay)

    resolved_top15_names = [
        {
            "rank": int(item["rank"]),
            "bridge_id": item["bridge_id"],
            "name": item["name"],
            "raw_name": item["raw_name"],
            "name_source": item["name_source"],
            "nearby_road_name": item["nearby_road_name"],
            "ward_name": item["ward_name"],
            "people_affected": item["people_affected"],
            "cut_off_pct_if_closed": item["cut_off_pct_if_closed"],
            "mean_delta_s": item["mean_delta_s"],
            "betweenness_rank": int(eb_rank_by_bid[item["bridge_id"]]),
            "betweenness": round(float(eb_by_bid[item["bridge_id"]].betweenness), 4),
        }
        for item in top15
    ]

    all_241_comparison = [
        {
            "rank": int(item["rank"]),
            "bridge_id": item["bridge_id"],
            "name": item["name"],
            "name_source": item["name_source"],
            "people_affected": item["people_affected"],
            "cut_off_pct_if_closed": item["cut_off_pct_if_closed"],
            "mean_delta_s": item["mean_delta_s"],
            "betweenness_rank": int(eb_rank_by_bid[item["bridge_id"]]),
            "betweenness": round(float(eb_by_bid[item["bridge_id"]].betweenness), 4),
            "vehicle_len_m": round(float(eb_by_bid[item["bridge_id"]].len_m), 2),
        }
        for item in all_single_rows
    ]

    # Data-driven preset closure generated strictly from ranking rows (never hand-written).
    preset_rows_clean = [
        {
            "rank": int(r["rank"]),
            "bridge_id": r["bridge_id"],
            "name": r["name"],
            "edge_ids": r["edge_ids"],
            "people_affected": r["people_affected"],
            "cut_off_pct_if_closed": r["cut_off_pct_if_closed"],
            "mean_delta_s": r["mean_delta_s"],
        }
        for r in all_single_rows
    ]
    critical_bridges_preset = build_critical_bridge_preset(preset_rows_clean, k=3)

    n_nonzero_cutoff = int(np.sum(people_arr > 0.0))
    n_nonzero_delay = int(np.sum(delay_arr > 0.0))
    n_nonzero_eb = int(np.sum(betweenness_scores > 0.0))
    max_single = all_single_rows[0]
    max_pair = paired_rows[0] if paired_rows else None

    robust_network_summary: dict[str, Any] = {
        "n_river_bridges": len(all_single_rows),
        "n_nonzero_cutoff_bridges": n_nonzero_cutoff,
        "n_nonzero_delay_bridges": n_nonzero_delay,
        "n_nonzero_betweenness_bridges": n_nonzero_eb,
        "max_single_bridge_id": max_single["bridge_id"],
        "max_single_bridge_name": max_single["name"],
        "max_single_bridge_cutoff_people": max_single["people_affected"],
        "max_single_bridge_pct_cutoff": max_single["cut_off_pct_if_closed"],
        "max_pair_id": max_pair["pair_id"] if max_pair else None,
        "max_pair_cutoff_people": max_pair["people_cut_off"] if max_pair else 0.0,
        "max_pair_pct_cutoff": max_pair["pct_cut_off"] if max_pair else 0.0,
        "mc_n_samples": mc_samples,
        "mc_mean_cutoff_people": round(float(np.mean(mc_cuts)), 2),
        "mc_max_cutoff_people": round(float(np.max(mc_cuts)), 2),
        "mc_ci_90_high_people": round(cut_hi, 2),
        "p_cutoff_ge_10000": round(p_cutoff_ge_10000, 4),
        "count_ge_10000": count_ge_10000,
        "statement": (
            f"Across all {len(all_single_rows)} river bridges, {n_nonzero_cutoff} cut off >0 people "
            f"individually and {n_nonzero_delay} add measurable fixed-cohort delay; "
            f"in {mc_samples} seeded MC compound draws (p={mc_fail_prob}), "
            f"P(cut_off >= 10,000) = {p_cutoff_ge_10000:.4f} ({count_ge_10000}/{mc_samples}). "
            f"{CRITICALITY_HONESTY_NOTE}."
        ),
    }

    payload: dict[str, Any] = {
        "city_id": profile.id,
        "scope": live.snapshot_mode,
        "is_synthetic": bool(live.is_synthetic),
        "assumptions_hash": live.assumptions_hash,
        "data_year": live.data_year,
        "seed": seed,
        "kendall_tau_b": kendall_primary_out,
        "p_cutoff_ge_10000": round(p_cutoff_ge_10000, 4),
        "robust_network_summary": robust_network_summary,
        "resolved_top15_names": resolved_top15_names,
        "critical_bridges_preset": critical_bridges_preset,
        "name_resolution_counts": name_source_counts,
        "scenario_context": {
            "discharge_cusecs": int(d_val),
            "stage_m": round(float(stage_m), 3),
            "hospital_limit_s": limit_s,
            "n_river_bridges_evaluated": len(all_single_rows),
            "top15_closed_at_discharge_count": len(top15_closed_at_discharge),
            "top15_closed_at_discharge": top15_closed_at_discharge,
            "mode_views": ["VEHICLE", "WALK_TRANSIT", "WALK"],
            "n_hexes_evaluated": int(hex_nodes.size),
            "n_hospital_facilities": int(fac_nodes.size),
            "preset_bridges_file": str(crit_preset_path.name),
            "preset_top1_matches_all241_top1": bool(
                (_crit_preset.get("bridges") or [{}])[0].get("bridge_id") == top15[0]["bridge_id"]
            )
            if _crit_preset.get("bridges")
            else None,
        },
        "timings_ms": {
            "name_resolution_ms": round(name_ms, 2),
            "base_3views_ms": round(base_ms, 2),
            "propagate_all241_ms": round(prep_ms, 2),
            "single_all241_ms": round(all_241_ms, 2),
            "paired_ms": round(paired_ms, 2),
            "monte_carlo_ms": round(mc_ms, 2),
            "betweenness_ms": round(eb_ms, 2),
            "kendall_bootstrap_ms": round(kt_ms, 2),
            "total_ms": round((time.perf_counter() - t_total0) * 1000.0, 2),
        },
        "paired_failures": {
            "top_m": paired_top_m,
            "n_pairs": len(paired_rows),
            "fell_back_from_top15": fell_back_top10,
            "top_10_pairs": paired_rows[:10],
            "max_synergy_pair": max(paired_rows, key=lambda r: (r["synergy_people"], r["pair_id"]))
            if paired_rows
            else None,
            "all_pairs": paired_rows,
        },
        "monte_carlo": {
            "n_samples": mc_samples,
            "fail_prob": mc_fail_prob,
            "seed": seed,
            "threshold_people": mc_cutoff_threshold,
            "p_cutoff_ge_10000": round(p_cutoff_ge_10000, 4),
            "count_ge_10000": count_ge_10000,
            "scenario_cut_off_people": {
                "mean": round(float(np.mean(mc_cuts)), 2),
                "std": round(float(np.std(mc_cuts)), 2),
                "max": round(float(np.max(mc_cuts)), 2),
                "ci_90_low": round(cut_lo, 2),
                "ci_90_high": round(cut_hi, 2),
            },
            "scenario_cut_off_pct": {
                "mean": round(float(np.mean(mc_pcts)), 4),
                "ci_90_low": round(pct_lo, 4),
                "ci_90_high": round(pct_hi, 4),
            },
            "scenario_fixed_cohort_delta_s": {
                "mean": round(float(np.mean(mc_deltas)), 2),
                "ci_90_low": round(del_lo, 2),
                "ci_90_high": round(del_hi, 2),
            },
            "per_bridge_conditional_contribution": mc_per_bridge,
        },
        "arterial_betweenness": {
            "method": "igraph.Graph.edge_betweenness (directed=True, weighted by w_vehicle, cutoff_s=3600.0)",
            "skeleton_rule": "layer == 1 (VEHICLE) & finite w_vehicle & (speed >= 8.0 m/s | len_m >= 150 m | RIVER_BRIDGE | all river bridge vehicle edges)",
            "full_graph_edges": int(live.graph.n_edges),
            "full_graph_nodes": int(live.graph.n_nodes),
            "skeleton_edges": n_skel_edges,
            "skeleton_edge_fraction": round(n_skel_edges / max(live.graph.n_edges, 1), 4),
            "n_river_bridges_scored": len(all_single_rows),
            "kendall_tau_b": kendall_primary_out,
            "kendall_tau_b_by_metric": {
                "impact_score_vs_betweenness": kendall_primary_out,
                "people_cut_off_vs_betweenness": kendall_people_out,
                "fixed_cohort_delta_s_vs_betweenness": kendall_delay_out,
            },
            "rank_note": (
                "Replaces top-15 Spearman with tie-aware Kendall tau-b (variant='b') "
                f"and deterministic bootstrap 95% CI (n_boot={kendall_boot_n}, seed={seed}) "
                f"over ALL {len(all_single_rows)} river bridges. "
                "Uses a tie-honest impact score (people_cut_off > 0 above fixed_cohort_delta_s; "
                "zero-impact bridges remain tied rather than tie-broken by lexicographical bridge_id). "
                "Positive tau means higher betweenness aligns with higher disruption impact. "
                f"Honest takeaway: {CRITICALITY_HONESTY_NOTE}."
            ),
            "top15_comparison": all_241_comparison[:15],
            "all_river_bridges_comparison": all_241_comparison,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = tmp_fh.name
            tmp_fh.write(json.dumps(payload, indent=2))
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return payload


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    res = run_extras(
        snapshot_dir=repo / "data" / "snapshots" / "pune",
        profile_path=repo / "backend" / "config" / "cities" / "pune.yaml",
        assumptions_path=repo / "backend" / "config" / "assumptions.default.json",
        crit_preset_path=repo / "data" / "presets" / "pune" / "criticality.json",
        out_path=repo / "data" / "benchmarks" / "pune_criticality_extras.json",
    )
    print(
        json.dumps(
            {
                "scope": res["scope"],
                "timings_ms": res["timings_ms"],
                "n_river_bridges": res["robust_network_summary"]["n_river_bridges"],
                "name_resolution_counts": res["name_resolution_counts"],
                "kendall_tau_b": res["kendall_tau_b"],
                "kendall_tau_b_by_metric": res["arterial_betweenness"]["kendall_tau_b_by_metric"],
                "p_cutoff_ge_10000": res["p_cutoff_ge_10000"],
                "mc_mean_cut_off_people": res["monte_carlo"]["scenario_cut_off_people"],
                "critical_bridges_preset": res["critical_bridges_preset"]["blocked_bridge_ids"],
                "resolved_top15_names": [
                    (r["rank"], r["bridge_id"], r["name"], r["name_source"])
                    for r in res["resolved_top15_names"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
