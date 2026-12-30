"""Track 0.4 (H3 res 8 vs 9 origins) and Track 0.5 (facility audit & all-three rule).

Read-only with respect to ``data/snapshots/pune/`` and ``config/``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import h3
import numpy as np
import osmium
import pandas as pd
import psutil
import rasterio
from rasterio.windows import from_bounds

from anvexa.api.loader import _disable_closed_underground_metro_edges, _facility_closure_reason, load_live_snapshot, resolve_live_discharge_stage
from anvexa.config import load_assumptions, load_city_profile
from anvexa.flood.scenarios import build_flood_closure_mask
from anvexa.graph.csr_engine import build_view_weights
from anvexa.graph.multimodal import ModeView
from anvexa.graph.router import route_reverse_multisource
from anvexa.ingest.demand_h3 import aggregate_worldpop_to_h3
from anvexa.metrics.accessibility import compute_kpis

DEFAULT_BBOX = (73.73, 18.41, 73.99, 18.64)
FACILITY_TYPES = ("hospital", "school", "market", "shelter")
ALL_THREE_TYPES = ("hospital", "school", "market")
PROVENANCE_TAGS = (
    "amenity",
    "healthcare",
    "healthcare:speciality",
    "emergency",
    "shop",
    "shelter_type",
    "social_facility",
    "building",
    "operator:type",
    "beds",
    "name",
)


def _peak_rss_mb() -> float:
    mi = psutil.Process().memory_info()
    peak = getattr(mi, "peak_wset", None)
    return float((peak if peak is not None else mi.rss) / (1024 * 1024))


def _rss_mb() -> float:
    return float(psutil.Process().memory_info().rss / (1024 * 1024))


def compute_all_three_metrics(
    base_dists: dict[str, np.ndarray],
    scen_dists: dict[str, np.ndarray],
    hex_pop: np.ndarray,
    limits_s: dict[str, float],
) -> dict[str, float]:
    """Compute simultaneous connectivity to hospital, school, and market plus both loss metrics."""
    pop = np.asarray(hex_pop, dtype=np.float64)
    total_pop = float(np.sum(pop))
    n = pop.shape[0]
    if total_pop <= 0.0 or n == 0:
        return {
            "total_pop": total_pop,
            "base_connected_pop": 0.0,
            "scen_connected_pop": 0.0,
            "base_connected_pct": 0.0,
            "scen_connected_pct": 0.0,
            "cut_off_pop": 0.0,
            "loss_pp": 0.0,
            "share_of_base_connected_pct": 0.0,
            "all_three_base_le_min_type": True,
            "all_three_scen_le_min_type": True,
        }

    base_all = np.ones(n, dtype=bool)
    scen_all = np.ones(n, dtype=bool)
    base_type_pcts: list[float] = []
    scen_type_pcts: list[float] = []
    for ft in ALL_THREE_TYPES:
        lim = float(limits_s[ft])
        b = np.asarray(base_dists[ft], dtype=np.float64)
        s = np.asarray(scen_dists[ft], dtype=np.float64)
        bm = np.isfinite(b) & (b <= lim)
        sm = np.isfinite(s) & (s <= lim)
        base_all &= bm
        scen_all &= sm
        base_type_pcts.append(float(np.sum(pop[bm])) / total_pop * 100.0)
        scen_type_pcts.append(float(np.sum(pop[sm])) / total_pop * 100.0)

    base_pop = float(np.sum(pop[base_all]))
    scen_pop = float(np.sum(pop[scen_all]))
    cut_pop = float(np.sum(pop[base_all & ~scen_all]))
    base_pct = base_pop / total_pop * 100.0
    scen_pct = scen_pop / total_pop * 100.0
    loss_pp = base_pct - scen_pct
    share_base_conn = (cut_pop / base_pop * 100.0) if base_pop > 0.0 else 0.0

    return {
        "total_pop": total_pop,
        "base_connected_pop": base_pop,
        "scen_connected_pop": scen_pop,
        "base_connected_pct": base_pct,
        "scen_connected_pct": scen_pct,
        "cut_off_pop": cut_pop,
        "loss_pp": loss_pp,
        "share_of_base_connected_pct": share_base_conn,
        "min_type_base_pct": min(base_type_pcts),
        "min_type_scen_pct": min(scen_type_pcts),
        "all_three_base_le_min_type": base_pct <= min(base_type_pcts) + 1e-9,
        "all_three_scen_le_min_type": scen_pct <= min(scen_type_pcts) + 1e-9,
    }


def _parse_facility_osm_key(facility_id: str) -> tuple[str, int]:
    """Return ('node'|'way', osm_id) from snapshot facility_id format '<type>:<id>' or '<type>:w<id>'."""
    _prefix, raw = facility_id.split(":", 1)
    if raw.startswith("w"):
        return "way", int(raw[1:])
    return "node", int(raw)


class _FacilityTagScanner(osmium.SimpleHandler):
    """Fast locations=False tag lookup for exact OSM node/way IDs in facilities.parquet."""

    def __init__(self, target_nodes: set[int], target_ways: set[int]) -> None:
        super().__init__()
        self.target_nodes = target_nodes
        self.target_ways = target_ways
        self.node_tags: dict[int, dict[str, str]] = {}
        self.way_tags: dict[int, dict[str, str]] = {}

    def node(self, n: osmium.osm.Node) -> None:
        if n.id in self.target_nodes:
            self.node_tags[int(n.id)] = {k: str(n.tags.get(k, "")) for k in PROVENANCE_TAGS if k in n.tags}

    def way(self, w: osmium.osm.Way) -> None:
        if w.id in self.target_ways:
            self.way_tags[int(w.id)] = {k: str(w.tags.get(k, "")) for k in PROVENANCE_TAGS if k in w.tags}


def _route_min_over_views(
    live: Any,
    assumptions: Any,
    fac_nodes: np.ndarray,
    disabled_edges: np.ndarray | None,
    search_limit_s: float,
) -> np.ndarray:
    best = np.full(live.graph.n_nodes, np.inf, dtype=np.float64)
    if fac_nodes.size == 0:
        return best
    for view in (ModeView.VEHICLE, ModeView.WALK_TRANSIT, ModeView.WALK):
        rw = build_view_weights(
            live.graph,
            view,
            disabled_edges=disabled_edges,
            reverse=True,
            step_free=False,
            slope_cap_pct=float(assumptions.slope_cap_pct.value),
            safety_mode=False,
            steps_multiplier=float(assumptions.steps_multiplier.value),
        )
        res = route_reverse_multisource(
            live.graph,
            fac_nodes,
            rw,
            limit_s=search_limit_s,
            return_predecessors=False,
        )
        np.minimum(best, res.dist, out=best)
    return best


def _sample_hex(node_dist: np.ndarray, snap_nodes: np.ndarray) -> np.ndarray:
    out = np.full(len(snap_nodes), np.inf, dtype=np.float64)
    valid = snap_nodes >= 0
    out[valid] = node_dist[snap_nodes[valid]]
    return out


def audit_track0_4(worldpop_tif: Path, raw_dir: Path, bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    raw_tifs = sorted(p.name for p in raw_dir.glob("*.tif"))
    has_100m = any(("100m" in name.lower() or "100_m" in name.lower()) for name in raw_tifs)

    with rasterio.open(worldpop_tif) as src:
        win = from_bounds(*bbox, src.transform).intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        arr = src.read(1, window=win).astype(np.float64)
        valid = np.isfinite(arr) & (arr > 0.0)
        if src.nodata is not None:
            valid &= arr != float(src.nodata)
        raster_info = {
            "path": str(worldpop_tif),
            "crs": str(src.crs),
            "resolution_deg": [float(src.res[0]), float(src.res[1])],
            "shape": [int(src.height), int(src.width)],
            "nodata": float(src.nodata) if src.nodata is not None else None,
            "dtype": str(src.dtypes[0]),
            "area_or_point": src.tags().get("AREA_OR_POINT"),
            "window_valid_pixels": int(valid.sum()),
            "window_total_pixels": int(arr.size),
            "clipped_raster_pop_sum": float(arr[valid].sum()),
            "raw_tifs_on_disk": raw_tifs,
            "has_100m_worldpop": has_100m,
        }

    # Approximate pixel size in metres at bbox mid-lat
    mid_lat = 0.5 * (bbox[1] + bbox[3])
    raster_info["approx_pixel_m"] = [
        round(raster_info["resolution_deg"][0] * 111_320.0 * math.cos(math.radians(mid_lat)), 1),
        round(raster_info["resolution_deg"][1] * 110_574.0, 1),
    ]

    runs: list[dict[str, Any]] = []
    for res, method in ((8, "centroid"), (8, "proportional"), (9, "centroid"), (9, "proportional")):
        rss_before = _rss_mb()
        t0 = time.perf_counter()
        gdf = aggregate_worldpop_to_h3(worldpop_tif, bbox, resolution=res, method=method, conservation_tol=0.01)
        elapsed_s = time.perf_counter() - t0
        rss_after = _rss_mb()
        peak_rss = _peak_rss_mb()
        pops = gdf["population"].to_numpy(dtype=np.float64)
        hex_sum = float(pops.sum())
        raster_sum = float(gdf.attrs["raster_pop_sum"])
        rel_err = float(gdf.attrs["conservation_rel_err"])
        cell_area_km2 = float(h3.average_hexagon_area(res, unit="km^2"))
        runs.append(
            {
                "resolution": res,
                "method": method,
                "hex_count": int(len(gdf)),
                "cell_area_km2": round(cell_area_km2, 4),
                "raster_pop_sum": round(raster_sum, 4),
                "hex_pop_sum": round(hex_sum, 4),
                "abs_diff": round(abs(hex_sum - raster_sum), 8),
                "rel_err_pct": round(rel_err * 100.0, 10),
                "within_1pct": bool(rel_err <= 0.01),
                "pop_min": round(float(np.min(pops)), 2) if len(pops) else 0.0,
                "pop_p50": round(float(np.median(pops)), 2) if len(pops) else 0.0,
                "pop_p90": round(float(np.quantile(pops, 0.9)), 2) if len(pops) else 0.0,
                "pop_max": round(float(np.max(pops)), 2) if len(pops) else 0.0,
                "runtime_s": round(elapsed_s, 4),
                "rss_before_mb": round(rss_before, 2),
                "rss_after_mb": round(rss_after, 2),
                "rss_delta_mb": round(rss_after - rss_before, 2),
                "peak_rss_mb": round(peak_rss, 2),
            }
        )

    return {"bbox": list(bbox), "raster": raster_info, "runs": runs}


def _scan_osm_tag_provenance(fac_df: pd.DataFrame, pbf_path: Path) -> tuple[dict[str, dict[str, str]], float]:
    target_nodes: set[int] = set()
    target_ways: set[int] = set()
    for fid in fac_df["facility_id"].astype(str):
        kind, oid = _parse_facility_osm_key(fid)
        if kind == "node":
            target_nodes.add(oid)
        else:
            target_ways.add(oid)

    t0 = time.perf_counter()
    scanner = _FacilityTagScanner(target_nodes, target_ways)
    scanner.apply_file(str(pbf_path), locations=False)
    elapsed_s = time.perf_counter() - t0

    tags_by_fid: dict[str, dict[str, str]] = {}
    for fid in fac_df["facility_id"].astype(str):
        kind, oid = _parse_facility_osm_key(fid)
        tags_by_fid[fid] = scanner.node_tags.get(oid, {}) if kind == "node" else scanner.way_tags.get(oid, {})
    return tags_by_fid, elapsed_s


def audit_track0_5(
    snapshot_dir: Path,
    city_yaml: Path,
    assumptions_path: Path,
    pbf_path: Path,
    discharge_cusecs: int = 40_000,
) -> dict[str, Any]:
    assumptions = load_assumptions(assumptions_path)
    profile = load_city_profile(city_yaml)
    live = load_live_snapshot(snapshot_dir, assumptions, profile)

    search_limit_s = float(assumptions.search_limit_s.value)
    connect_limits_s = {
        "hospital": float(assumptions.connect_limit_s.hospital),
        "school": float(assumptions.connect_limit_s.school),
        "market": float(assumptions.connect_limit_s.market),
        "shelter": 1800.0,  # Explicit default; shelter is not yet in config/assumptions.default.json connect_limit_s
    }

    q_val, stage_40k = resolve_live_discharge_stage(live, discharge_cusecs, None)
    disabled_40k = build_flood_closure_mask(
        n_edges=live.graph.n_edges,
        edge_hand_m=live.flood_hand_m,
        stage_m=stage_40k,
        manual_closed_edges=(),
        is_underpass=live.is_underpass_edge,
    )
    closed_ug_metro = _disable_closed_underground_metro_edges(live, disabled_40k, stage_40k)

    # Raw facilities.parquet + live OSM tag provenance scan
    fac_df = pd.read_parquet(snapshot_dir / "facilities.parquet")
    tags_by_fid, pbf_scan_s = _scan_osm_tag_provenance(fac_df, pbf_path)

    # Build provenance breakdown per type
    provenance: dict[str, Any] = {}
    hosp_rule_masks: dict[str, set[str]] = {
        "current_hospital_or_clinic": set(),
        "amenity_hospital_only": set(),
        "amenity_or_healthcare_hospital": set(),
        "amenity_hospital_and_emergency_yes": set(),
        "amenity_clinic_only": set(),
        "healthcare_hospital_tag": set(),
        "emergency_yes_tag": set(),
    }
    for row in fac_df.itertuples(index=False):
        fid = str(row.facility_id)
        ft = str(row.type).strip().lower()
        t = tags_by_fid.get(fid, {})
        if ft == "hospital":
            amenity = t.get("amenity", "")
            hc = t.get("healthcare", "")
            em = t.get("emergency", "")
            hosp_rule_masks["current_hospital_or_clinic"].add(fid)
            if amenity == "hospital":
                hosp_rule_masks["amenity_hospital_only"].add(fid)
            if amenity == "clinic":
                hosp_rule_masks["amenity_clinic_only"].add(fid)
            if hc == "hospital":
                hosp_rule_masks["healthcare_hospital_tag"].add(fid)
            if em == "yes":
                hosp_rule_masks["emergency_yes_tag"].add(fid)
            if amenity == "hospital" or hc == "hospital":
                hosp_rule_masks["amenity_or_healthcare_hospital"].add(fid)
            if amenity == "hospital" and em == "yes":
                hosp_rule_masks["amenity_hospital_and_emergency_yes"].add(fid)

    for ft in FACILITY_TYPES:
        sub = fac_df[fac_df["type"].str.lower() == ft]
        src_counts = Counter(_parse_facility_osm_key(str(fid))[0] for fid in sub["facility_id"])
        tag_combo = Counter()
        field_presence = Counter()
        for fid in sub["facility_id"].astype(str):
            t = tags_by_fid.get(fid, {})
            for k in ("amenity", "healthcare", "emergency", "shop", "shelter_type", "social_facility", "beds", "operator:type", "name"):
                if t.get(k, ""):
                    field_presence[k] += 1
            combo = (
                f"amenity={t.get('amenity', '-')}|healthcare={t.get('healthcare', '-')}"
                f"|emergency={t.get('emergency', '-')}|shop={t.get('shop', '-')}"
            )
            tag_combo[combo] += 1
        hand_vals = sub["hand_m"].to_numpy(dtype=np.float64)
        provenance[ft] = {
            "count": int(len(sub)),
            "node_count": int(src_counts.get("node", 0)),
            "way_count": int(src_counts.get("way", 0)),
            "named_count": int((sub["name"].fillna("").str.strip() != "").sum()),
            "hand_finite_count": int(np.isfinite(hand_vals).sum()),
            "hand_le_stage_40k": int(np.sum(np.isfinite(hand_vals) & (hand_vals <= stage_40k))),
            "tag_presence": {k: int(v) for k, v in sorted(field_presence.items())},
            "top_tag_combos": [{"combo": k, "count": int(v)} for k, v in tag_combo.most_common(12)],
        }

    # Route real GraphBundle Dijkstra for all 4 types at baseline and Q=40,000
    total_pop = float(np.sum(live.hex_pop))
    base_hex_dists: dict[str, np.ndarray] = {}
    scen_hex_dists: dict[str, np.ndarray] = {}
    per_type: dict[str, dict[str, Any]] = {}

    for ft in FACILITY_TYPES:
        indices = [i for i, t in enumerate(live.fac_types) if t == ft]
        fac_nodes = live.fac_nodes[indices]
        lim = connect_limits_s[ft]

        b_node = _route_min_over_views(live, assumptions, fac_nodes, None, search_limit_s)
        s_node = _route_min_over_views(live, assumptions, fac_nodes, disabled_40k, search_limit_s)
        b_hex = _sample_hex(b_node, live.hex_snap_nodes)
        s_hex = _sample_hex(s_node, live.hex_snap_nodes)
        base_hex_dists[ft] = b_hex
        scen_hex_dists[ft] = s_hex

        kpi = compute_kpis(b_hex, s_hex, live.hex_pop, limit_s=lim, sensitivities_s=())
        open_40k = sum(
            1 for fi in indices if _facility_closure_reason(live, fi, stage_40k, disabled_40k) is None
        )
        base_pct = (kpi.reachable_pop_base / total_pop * 100.0) if total_pop > 0 else 0.0
        scen_pct = (kpi.reachable_pop_scenario / total_pop * 100.0) if total_pop > 0 else 0.0
        per_type[ft] = {
            "count": int(len(indices)),
            "open_40k": int(open_40k),
            "closed_or_isolated_40k": int(len(indices) - open_40k),
            "connect_limit_s": int(lim),
            "search_limit_s": int(search_limit_s),
            "base_connected_pop": round(kpi.reachable_pop_base, 2),
            "base_connected_pct": round(base_pct, 2),
            "scen_40k_connected_pop": round(kpi.reachable_pop_scenario, 2),
            "scen_40k_connected_pct": round(scen_pct, 2),
            "people_cut_off_40k": round(kpi.people_cut_off, 2),
            "loss_pp": round(base_pct - scen_pct, 2),
            "share_of_base_connected_pct": round(kpi.pct_cut_off * 100.0, 2),
            "baseline_mean_s": round(kpi.baseline_mean_s, 1) if math.isfinite(kpi.baseline_mean_s) else None,
            "reachable_only_mean_s": round(kpi.reachable_only_mean_s, 1) if math.isfinite(kpi.reachable_only_mean_s) else None,
            "fixed_cohort_delta_s": round(kpi.fixed_cohort_delta_s, 1) if math.isfinite(kpi.fixed_cohort_delta_s) else None,
            "p50_base_s": round(kpi.p50_base_s, 1) if math.isfinite(kpi.p50_base_s) else None,
            "p90_base_s": round(kpi.p90_base_s, 1) if math.isfinite(kpi.p90_base_s) else None,
            "p90_scen_fixed_s": round(kpi.p90_scenario_fixed_s, 1) if math.isfinite(kpi.p90_scenario_fixed_s) else None,
        }

    all_three = compute_all_three_metrics(base_hex_dists, scen_hex_dists, live.hex_pop, connect_limits_s)

    # Strict-hospital sensitivity (in-memory only; snapshot untouched)
    hosp_sensitivity: dict[str, dict[str, Any]] = {}
    for rule_name in (
        "current_hospital_or_clinic",
        "amenity_hospital_only",
        "amenity_or_healthcare_hospital",
        "amenity_hospital_and_emergency_yes",
    ):
        allowed = hosp_rule_masks[rule_name]
        h_idx = [i for i, f in enumerate(live.facilities) if live.fac_types[i] == "hospital" and f.id in allowed]
        h_nodes = live.fac_nodes[h_idx] if h_idx else np.empty(0, dtype=np.int32)
        b_node = _route_min_over_views(live, assumptions, h_nodes, None, search_limit_s)
        s_node = _route_min_over_views(live, assumptions, h_nodes, disabled_40k, search_limit_s)
        b_hex = _sample_hex(b_node, live.hex_snap_nodes)
        s_hex = _sample_hex(s_node, live.hex_snap_nodes)
        hkpi = compute_kpis(b_hex, s_hex, live.hex_pop, limit_s=connect_limits_s["hospital"], sensitivities_s=())
        a3 = compute_all_three_metrics(
            {**base_hex_dists, "hospital": b_hex},
            {**scen_hex_dists, "hospital": s_hex},
            live.hex_pop,
            connect_limits_s,
        )
        hb_pct = (hkpi.reachable_pop_base / total_pop * 100.0) if total_pop > 0 else 0.0
        hs_pct = (hkpi.reachable_pop_scenario / total_pop * 100.0) if total_pop > 0 else 0.0
        hosp_sensitivity[rule_name] = {
            "count": int(len(h_idx)),
            "base_connected_pct": round(hb_pct, 2),
            "scen_40k_connected_pct": round(hs_pct, 2),
            "loss_pp": round(hb_pct - hs_pct, 2),
            "share_of_base_connected_pct": round(hkpi.pct_cut_off * 100.0, 2),
            "all_three_base_pct": round(a3["base_connected_pct"], 2),
            "all_three_40k_pct": round(a3["scen_connected_pct"], 2),
            "all_three_loss_pp": round(a3["loss_pp"], 2),
            "all_three_share_of_base_connected_pct": round(a3["share_of_base_connected_pct"], 2),
        }

    return {
        "snapshot_dir": str(snapshot_dir),
        "assumptions_hash_live": assumptions.config_hash(),
        "assumptions_hash_snapshot": live.manifest.get("assumptions_hash"),
        "discharge_cusecs": q_val,
        "stage_40k_m": stage_40k,
        "closed_underground_metro_40k": closed_ug_metro,
        "disabled_edges_40k": int(np.sum(disabled_40k)),
        "total_edges": int(live.graph.n_edges),
        "total_hexes": int(len(live.hex_ids)),
        "total_pop": round(total_pop, 2),
        "search_limit_s": int(search_limit_s),
        "connect_limits_s": {k: int(v) for k, v in connect_limits_s.items()},
        "pbf_scan_s": round(pbf_scan_s, 2),
        "hospital_tag_breakdown": {k: len(v) for k, v in hosp_rule_masks.items()},
        "provenance": provenance,
        "per_type": per_type,
        "all_three": {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in all_three.items()
        },
        "hospital_strictness_sensitivity": hosp_sensitivity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Track 0.4 (H3 res 8 vs 9) and Track 0.5 (facilities & all-three).")
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    repo = args.repo.resolve()
    t04 = audit_track0_4(
        repo / "data/raw/ind_ppp_2020_1km_Aggregated.tif",
        repo / "data/raw",
        DEFAULT_BBOX,
    )
    t05 = audit_track0_5(
        repo / "data/snapshots/pune",
        repo / "backend/config/cities/pune.yaml",
        repo / "backend/config/assumptions.default.json",
        repo / "data/raw/western-zone-latest.osm.pbf",
        discharge_cusecs=40_000,
    )
    report = {"track_0_4": t04, "track_0_5": t05}
    payload = json.dumps(report, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
