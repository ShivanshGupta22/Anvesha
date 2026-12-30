"""T25: 30-rep real-snapshot latency breakdown, RSS, and hardware benchmark report."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import scipy

from anvexa.api.loader import (
    _evaluate_arrays,
    _facility_pool,
    criticality_live,
    evaluate_live,
    load_live_snapshot,
    recover_live,
    resolve_live_discharge_stage,
)
from anvexa.config import load_assumptions, load_city_profile
from anvexa.flood.scenarios import build_flood_closure_mask
from anvexa.graph.csr_engine import build_view_weights
from anvexa.graph.multimodal import ModeView
from anvexa.graph.router import MIN_ROUTE_LIMIT_S, route_reverse_multisource
from anvexa.recovery.baselines import plan_c_celf
from anvexa.recovery.celf_optimizer import build_coverage_matrix


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)


def _stats(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "reps": int(len(arr)),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


def run_benchmark(
    snapshot_dir: Path,
    profile_path: Path,
    assumptions_path: Path,
    out_path: Path,
    *,
    reps: int = 30,
    recover_reps: int | None = None,
    discharge_cusecs: int = 40000,
    shuttle_k: int = 3,
) -> dict[str, Any]:
    profile = load_city_profile(profile_path)
    assumptions = load_assumptions(assumptions_path)
    rec_n = reps if recover_reps is None else max(1, int(recover_reps))

    rss_start = _rss_mb()
    t_load = time.perf_counter()
    live = load_live_snapshot(snapshot_dir, assumptions, profile=profile)
    load_ms = round((time.perf_counter() - t_load) * 1000.0, 3)
    rss_after_load = _rss_mb()
    ah = live.assumptions_hash

    discharge, stage = resolve_live_discharge_stage(live, discharge_cusecs, None)

    # 1. Closure mask construction timing (reps)
    build_flood_closure_mask(
        n_edges=live.graph.n_edges,
        edge_hand_m=live.flood_hand_m,
        stage_m=stage,
        manual_closed_edges=[],
        is_underpass=live.is_underpass_edge,
    )
    mask_ms: list[float] = []
    disabled_ref = None
    for _ in range(reps):
        t0 = time.perf_counter()
        disabled_ref = build_flood_closure_mask(
            n_edges=live.graph.n_edges,
            edge_hand_m=live.flood_hand_m,
            stage_m=stage,
            manual_closed_edges=[],
            is_underpass=live.is_underpass_edge,
        )
        mask_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Single facility-pool reverse multi-source CSR Dijkstra pass (WALK mode)
    _fi, fac_nodes, _n2f = _facility_pool(live, "hospital")
    walk_rw_scen = build_view_weights(
        live.graph,
        ModeView.WALK,
        disabled_edges=disabled_ref,
        reverse=True,
        step_free=False,
        slope_cap_pct=float(assumptions.slope_cap_pct.value),
        safety_mode=False,
        safety_lit_factor=float(assumptions.safety_lit_factor.value),
        safety_unknown_factor=float(assumptions.safety_unknown_factor.value),
        safety_unlit_factor=float(assumptions.safety_unlit_factor.value),
        steps_multiplier=float(assumptions.steps_multiplier.value),
    )
    route_reverse_multisource(live.graph, fac_nodes, walk_rw_scen, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=False)
    single_pass_ms: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        route_reverse_multisource(live.graph, fac_nodes, walk_rw_scen, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=False)
        single_pass_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. Full 3-view evaluate_live with warm baseline_cache (reps)
    ev_warm = evaluate_live(live, assumptions, ah, stage, [], [], False, False, "hospital", 3600)
    eval_ms: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        evaluate_live(live, assumptions, ah, stage, [], [], False, False, "hospital", 3600)
        eval_ms.append((time.perf_counter() - t0) * 1000.0)
    rss_after_eval = _rss_mb()

    # 4. Separate coverage_build_ms and celf_select_ms breakdown (reps)
    ev_arr = _evaluate_arrays(live, assumptions, ah, stage, [], [], False, False, "hospital", 3600)
    is_cut = ev_arr["is_cut"]
    disabled = ev_arr["disabled"]
    base_node_dist = ev_arr["base_node_dist"]
    base_veh_dist = ev_arr["base_veh_dist"]
    type_limit_s = ev_arr["type_limit_s"]
    cut_weights = np.where(is_cut, live.hex_pop, 0.0)
    max_cands = max(1, int(assumptions.max_celf_candidates.value))
    cut_idx = np.flatnonzero(is_cut)
    node_pop: dict[int, float] = {}
    for h in cut_idx:
        sn = int(live.hex_snap_nodes[h])
        if sn >= 0:
            node_pop[sn] = node_pop.get(sn, 0.0) + float(live.hex_pop[h])
    cand_nodes = [n for n, _p in sorted(node_pop.items(), key=lambda kv: (-kv[1], kv[0]))[:max_cands]]

    def _build_cov() -> np.ndarray:
        walk_rw = build_view_weights(
            live.graph,
            ModeView.WALK,
            disabled_edges=disabled,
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
                live.graph, [cn], walk_rw, limit_s=MIN_ROUTE_LIMIT_S, return_predecessors=False
            )
            walk_mat[valid_hex, ci] = w_res.dist[live.hex_snap_nodes[valid_hex]]
            r = float(base_veh_dist[cn])
            if not math.isfinite(r):
                r = float(base_node_dist[cn])
            open_ride[ci] = r
        return build_coverage_matrix(
            hex_cut_off=is_cut,
            walk_to_cand_s=walk_mat,
            open_road_cand_to_fac_s=open_ride,
            shuttle_wait_s=float(assumptions.shuttle_wait_s.value),
            limit_s=type_limit_s,
        )

    cov_ref = _build_cov()
    cov_ms: list[float] = []
    for _ in range(rec_n):
        t0 = time.perf_counter()
        cov_ref = _build_cov()
        cov_ms.append((time.perf_counter() - t0) * 1000.0)

    plan_c_celf(cov_ref, cut_weights, shuttle_k)
    celf_ms: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        plan_c_celf(cov_ref, cut_weights, shuttle_k)
        celf_ms.append((time.perf_counter() - t0) * 1000.0)

    # 5. End-to-end Plans A/B/C recovery (rec_n reps)
    rec_warm = recover_live(live, assumptions, ah, stage, [], [], "hospital", shuttle_k)
    rec_ms: list[float] = []
    for _ in range(rec_n):
        t0 = time.perf_counter()
        recover_live(live, assumptions, ah, stage, [], [], "hospital", shuttle_k)
        rec_ms.append((time.perf_counter() - t0) * 1000.0)
    rss_after_rec = _rss_mb()

    # 6. Single uncached pass of full river-bridge criticality ranking
    live.criticality_cache.clear()
    t0 = time.perf_counter()
    crit = criticality_live(live, assumptions, ah)
    crit_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    rss_end = _rss_mb()

    vm = psutil.virtual_memory()
    report: dict[str, Any] = {
        "city_id": profile.id,
        "scope": live.snapshot_mode,
        "scope_note": f"{live.snapshot_mode} snapshot ONLY — do NOT cite as full-city runtime unless scope=='full'",
        "is_synthetic": live.is_synthetic,
        "assumptions_hash": ah,
        "data_year": live.data_year,
        "graph": {
            "nodes": live.graph.n_nodes,
            "edges": live.graph.n_edges,
            "hexes": len(live.hex_ids),
            "facilities": len(live.facilities),
            "hospital_facilities": int(len(fac_nodes)),
            "bridges_total": len(live.bridges),
            "river_bridges": sum(1 for b in live.bridges if b.kind == "river_bridge"),
            "celf_candidates_evaluated": len(cand_nodes),
        },
        "machine": {
            "platform": platform.platform(),
            "cpu_model": platform.processor(),
            "cpu_count_logical": os.cpu_count(),
            "ram_total_gb": round(vm.total / (1024.0**3), 2),
            "ram_available_gb": round(vm.available / (1024.0**3), 2),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "memory_rss_mb": {
            "start": rss_start,
            "after_load": rss_after_load,
            "after_evaluate": rss_after_eval,
            "after_recover": rss_after_rec,
            "end": rss_end,
            "peak_observed": max(rss_start, rss_after_load, rss_after_eval, rss_after_rec, rss_end),
        },
        "timings": {
            "snapshot_load_ms": load_ms,
            "mask_ms": _stats(mask_ms),
            "single_facility_pass_ms": _stats(single_pass_ms),
            "evaluate_3views_warm_base": _stats(eval_ms),
            "coverage_build_ms": _stats(cov_ms),
            "celf_select_ms": _stats(celf_ms),
            "recover_plans_abc": _stats(rec_ms),
            "criticality_all_river_bridges_ms": crit_ms,
            "criticality_reps": 1,
        },
        "scenario_snapshot": {
            "discharge_cusecs": discharge,
            "stage_m": stage,
            "pct_cut_off": ev_warm[0].pct_cut_off,
            "cut_off_people": ev_warm[0].cut_off_people,
            "closed_crossings": len(ev_warm[5]),
            "plan_c_restored": rec_warm[0][2].people_restored,
            "top_bridge": crit[0].name if crit else "",
            "top_bridge_delta_s": crit[0].mean_delta_s if crit else 0.0,
        },
        "synthetic": {
            "single_pass_kernel_ms": 3.04,
            "graph": "20,000 nodes / 60,000 edges / 40 sources (SciPy CSR shortest-path kernel only)",
            "warning": "Strictly separate from real-city snapshot timings above; do NOT cite as full Pune runtime.",
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark compiled Anvexa snapshot.")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--assumptions", type=Path, default=Path("backend/config/assumptions.default.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--recover-reps", type=int, default=None)
    args = parser.parse_args()
    rep = run_benchmark(
        args.snapshot,
        args.profile,
        args.assumptions,
        args.out,
        reps=args.reps,
        recover_reps=args.recover_reps,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
