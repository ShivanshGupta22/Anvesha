"""T18: Vertical slice CLI running baseline vs blocked-bridge KPIs + 30-rep timing on a compiled snapshot."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from anvexa.graph.csr_engine import GraphBundle
from anvexa.graph.multimodal import ModeView
from anvexa.graph.router import MIN_ROUTE_LIMIT_S, route_all_views
from anvexa.metrics.accessibility import compute_kpis


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def load_graph_bundle(graph_npz: Path) -> GraphBundle:
    with np.load(graph_npz, allow_pickle=False) as z:
        indptr = z["indptr"]
        return GraphBundle(
            n_nodes=int(len(indptr) - 1),
            indptr=indptr,
            indices=z["indices"],
            edge_id_of_csr_pos=z["edge_id_of_csr_pos"],
            rev_indptr=z["rev_indptr"],
            rev_indices=z["rev_indices"],
            rev_pos_to_edge_id=z["rev_pos_to_edge_id"],
            w_walk=z["w_walk"],
            w_vehicle=z["w_vehicle"],
            w_transit=z["w_transit"],
            layer=z["layer"],
            flags=z["flags"],
            len_m=z["len_m"],
            hand_m=z["hand_m"],
            slope_pct=z["slope_pct"],
            osm_way_id=z["osm_way_id"],
            route_pattern_id=z["route_pattern_id"],
            seg_indptr=z["seg_indptr"],
            seg_road_edge_ids=z["seg_road_edge_ids"],
            node_xy=z["node_xy"],
            node_kind=z["node_kind"],
        )


def resolve_block_edges(
    block_arg: str,
    bundle: GraphBundle,
    bridges: pd.DataFrame,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Resolve bridge name or edge_id into a boolean disabled_edges mask (full way directions)."""
    disabled = np.zeros(bundle.n_edges, dtype=bool)
    matched_rows: pd.DataFrame

    raw = block_arg.strip()
    if raw.isdigit():
        eid = int(raw)
        if eid < 0 or eid >= bundle.n_edges:
            raise SystemExit(f"edge_id {eid} out of range [0, {bundle.n_edges - 1}]")
        wid = int(bundle.osm_way_id[eid])
        if wid >= 0:
            disabled |= bundle.osm_way_id == wid
        else:
            disabled[eid] = True
        matched_rows = bridges[bridges["edge_id"] == eid]
        if len(matched_rows) == 0 and wid >= 0:
            matched_rows = bridges[bridges["osm_way_id"] == wid]
        info = matched_rows[["edge_id", "osm_way_id", "name", "cls", "hand_m"]].to_dict("records")
        if not info:
            info = [{"edge_id": eid, "osm_way_id": wid, "name": "", "cls": "edge", "hand_m": float(bundle.hand_m[eid])}]
        return disabled, info

    names = bridges["name"].fillna("").astype(str)
    low = raw.lower()
    exact = bridges[names.str.strip().str.lower() == low]
    sub = bridges[names.str.lower().str.contains(low, regex=False)]
    cand = exact if len(exact) > 0 else sub
    rb_cand = cand[cand["cls"] == "river_bridge"]
    matched_rows = rb_cand if len(rb_cand) > 0 else cand
    if len(matched_rows) == 0:
        avail = sorted(set(bridges.loc[bridges["cls"] == "river_bridge", "name"].fillna("").astype(str).str.strip()))
        avail = [a for a in avail if a][:20]
        raise SystemExit(f"No bridge matched {block_arg!r}. Sample named river bridges: {avail}")

    wids = sorted({int(w) for w in matched_rows["osm_way_id"].to_numpy() if int(w) >= 0})
    for wid in wids:
        disabled |= bundle.osm_way_id == wid
    if not wids:
        for eid in matched_rows["edge_id"].to_numpy(dtype=np.int64):
            disabled[int(eid)] = True

    info = matched_rows[["edge_id", "osm_way_id", "name", "cls", "hand_m"]].to_dict("records")
    return disabled, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Run corridor vertical slice: baseline vs blocked bridge KPIs.")
    parser.add_argument("--snapshot", type=Path, required=True, help="Compiled snapshot directory.")
    parser.add_argument("--block", type=str, required=True, help="River bridge name or GraphBundle edge_id to block.")
    parser.add_argument("--facility-type", type=str, default="hospital")
    parser.add_argument("--limit-s", type=float, default=1800.0)
    parser.add_argument("--reps", type=int, default=30)
    args = parser.parse_args()

    snap = args.snapshot
    manifest = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
    bundle = load_graph_bundle(snap / "graph.npz")
    hexes = pd.read_parquet(snap / "hexes.parquet")
    facilities = pd.read_parquet(snap / "facilities.parquet")
    bridges = pd.read_parquet(snap / "bridges.parquet")

    mode_label = str(manifest.get("mode", "corridor"))
    fac_sub = facilities[facilities["type"] == args.facility_type]
    fac_nodes = np.unique(fac_sub["node_id"].to_numpy(dtype=np.int32))
    snap_nodes = hexes["snap_node_id"].to_numpy(dtype=np.int32)
    hex_pop = hexes["pop"].to_numpy(dtype=np.float64)
    ward_ids = hexes["ward_id"].fillna("").astype(str).tolist() if "ward_id" in hexes.columns else None

    views = (ModeView.VEHICLE, ModeView.WALK_TRANSIT, ModeView.WALK)
    route_limit = max(float(args.limit_s), MIN_ROUTE_LIMIT_S)

    base_dist, _ = route_all_views(bundle, fac_nodes, views=views, limit_s=route_limit)
    disabled, matched = resolve_block_edges(args.block, bundle, bridges)
    blocked_dist, _ = route_all_views(bundle, fac_nodes, views=views, disabled_edges=disabled, limit_s=route_limit)

    report = compute_kpis(
        base_dist[snap_nodes],
        blocked_dist[snap_nodes],
        hex_pop,
        limit_s=float(args.limit_s),
        ward_ids=ward_ids,
    )

    # Warmup + N-rep benchmark of blocked scenario (NOT full city!)
    _ = route_all_views(bundle, fac_nodes, views=views, disabled_edges=disabled, limit_s=route_limit)
    timings_ms: list[float] = []
    for _ in range(max(1, int(args.reps))):
        t0 = time.perf_counter()
        route_all_views(bundle, fac_nodes, views=views, disabled_edges=disabled, limit_s=route_limit)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr_ms = np.asarray(timings_ms, dtype=np.float64)
    rss = round(_rss_mb(), 2)

    out = {
        "scope": mode_label,
        "scope_note": f"{mode_label} snapshot ONLY (NOT full city)",
        "city_id": manifest.get("city_id"),
        "is_synthetic": manifest.get("is_synthetic"),
        "assumptions_hash": manifest.get("assumptions_hash"),
        "data_year": manifest.get("data_year"),
        "facility_type": args.facility_type,
        "facility_nodes": int(len(fac_nodes)),
        "graph_nodes": bundle.n_nodes,
        "graph_edges": bundle.n_edges,
        "blocked_query": args.block,
        "blocked_edges_direct": int(disabled.sum()),
        "blocked_matches": matched,
        "kpis": {
            "limit_s": report.limit_s,
            "total_pop": round(report.total_pop, 2),
            "reachable_pop_base": round(report.reachable_pop_base, 2),
            "reachable_pop_scenario": round(report.reachable_pop_scenario, 2),
            "people_cut_off": round(report.people_cut_off, 2),
            "pct_cut_off": round(report.pct_cut_off * 100.0, 4),
            "baseline_mean_s": None if np.isnan(report.baseline_mean_s) else round(report.baseline_mean_s, 2),
            "reachable_only_mean_s": (
                None if np.isnan(report.reachable_only_mean_s) else round(report.reachable_only_mean_s, 2)
            ),
            "fixed_cohort_delta_s": (
                None if np.isnan(report.fixed_cohort_delta_s) else round(report.fixed_cohort_delta_s, 2)
            ),
            "newly_unreachable_pop": round(report.newly_unreachable_pop, 2),
            "always_unreachable_pop": round(report.always_unreachable_pop, 2),
            "p50_base_s": None if np.isnan(report.p50_base_s) else round(report.p50_base_s, 2),
            "p90_base_s": None if np.isnan(report.p90_base_s) else round(report.p90_base_s, 2),
            "p50_scenario_fixed_s": (
                None if np.isnan(report.p50_scenario_fixed_s) else round(report.p50_scenario_fixed_s, 2)
            ),
            "p90_scenario_fixed_s": (
                None if np.isnan(report.p90_scenario_fixed_s) else round(report.p90_scenario_fixed_s, 2)
            ),
            "sensitivity": [
                {
                    "limit_s": row["limit_s"],
                    "people_cut_off": round(row["people_cut_off"], 2),
                    "pct_cut_off": round(row["pct_cut_off"] * 100.0, 4),
                    "fixed_cohort_delta_s": (
                        None if np.isnan(row["fixed_cohort_delta_s"]) else round(row["fixed_cohort_delta_s"], 2)
                    ),
                }
                for row in report.sensitivity
            ],
        },
        "timing": {
            "scope": mode_label,
            "reps": int(len(arr_ms)),
            "median_ms": round(float(np.median(arr_ms)), 2),
            "p95_ms": round(float(np.percentile(arr_ms, 95)), 2),
            "min_ms": round(float(np.min(arr_ms)), 2),
            "max_ms": round(float(np.max(arr_ms)), 2),
            "rss_mb": rss,
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
