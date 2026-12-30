"""T29 / SC1 v2: Pre-bake deterministic scenario matrix & declarative presets."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

from anvexa.api.loader import (
    _edge_endpoints,
    _facility_pool,
    criticality_live,
    edge_group_lonlat,
    evaluate_live_v2,
    load_live_snapshot,
    recover_live_v2,
    resolve_live_discharge_stage,
)
from anvexa.config import load_assumptions, load_city_profile
from anvexa.graph.csr_engine import build_view_weights
from anvexa.graph.multimodal import EdgeLayer, ModeView
from anvexa.metrics.criticality import (
    build_critical_bridge_preset,
    rank_arterial_and_transit_criticality,
    resolve_bridge_display_name,
)

DEFAULT_DISCHARGES = (18000, 30000, 40000, 60000)
DEFAULT_RECOVERY_KS = (3, 5, 10)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = tmp_fh.name
            tmp_fh.write(content)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _load_route_meta_labels(city_id: str) -> dict[str, str]:
    """Load optional GTFS route labels from data/phone_packs/{city}[_full]/route_meta.json[.gz]."""
    phone_packs_root = REPO_ROOT / "data" / "phone_packs"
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


def _lookup_osm_way_names(way_ids: set[int], profile_raw: dict[str, Any]) -> dict[int, str]:
    """Look up real OSM highway names for a small set of arterial way IDs if PBF is present."""
    if not way_ids:
        return {}
    raw_files = profile_raw.get("raw_files") or {}
    raw_pbf = raw_files.get("osm_pbf")
    if not raw_pbf:
        return {}
    pbf_path = REPO_ROOT / str(raw_pbf)
    if not pbf_path.is_file() and Path(str(raw_pbf)).is_file():
        pbf_path = Path(str(raw_pbf))
    if not pbf_path.is_file():
        return {}
    try:
        import osmium
    except Exception:
        return {}

    names: dict[int, str] = {}

    class _WayNameHandler(osmium.SimpleHandler):
        def way(self, w: Any) -> None:
            wid = int(w.id)
            if wid not in way_ids:
                return
            nm = str(w.tags.get("name") or w.tags.get("ref") or "").strip()
            if nm:
                names[wid] = nm

    try:
        _WayNameHandler().apply_file(str(pbf_path), locations=False)
    except Exception:
        return {}
    return names


def _nearest_ward_name(live: Any, lon: float, lat: float) -> str:
    if not live.hex_zones:
        return f"{lat:.4f},{lon:.4f}"
    cos_lat = max(0.1, math.cos(math.radians(lat)))
    best = min(
        live.hex_zones,
        key=lambda hx: ((hx.center[0] - lon) * cos_lat) ** 2 + (hx.center[1] - lat) ** 2,
    )
    return best.ward.removeprefix("Near ").strip() or f"{lat:.4f},{lon:.4f}"


def _load_extras_json(city_id: str, extras_path: Path | None) -> dict[str, Any] | None:
    candidate = extras_path if extras_path is not None else (REPO_ROOT / "data" / "benchmarks" / f"{city_id}_criticality_extras.json")
    if not candidate.is_file():
        return None
    raw = json.loads(candidate.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else None


def _derive_bridge_preset_from_extras(
    live: Any,
    extras: dict[str, Any],
    *,
    k: int,
    preset_id: str = "critical_bridges",
    label: str | None = None,
) -> dict[str, Any]:
    """Derive a bridge-closure preset strictly by code via build_critical_bridge_preset()."""
    raw_rows = extras.get("resolved_top15_names") or []
    all_cmp = (extras.get("arterial_betweenness") or {}).get("all_river_bridges_comparison") or []
    cmp_pct_by_bid = {
        str(r.get("bridge_id") or ""): float(r["cut_off_pct_if_closed"])
        for r in all_cmp
        if r.get("bridge_id") is not None and r.get("cut_off_pct_if_closed") is not None
    }
    preset_bridges = (extras.get("critical_bridges_preset") or {}).get("bridges") or []
    preset_pct_by_bid = {
        str(r.get("bridge_id") or ""): float(r["cut_off_pct_if_closed"])
        for r in preset_bridges
        if r.get("bridge_id") is not None and r.get("cut_off_pct_if_closed") is not None
    }
    enriched_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        bid = str(row.get("bridge_id") or "")
        item = dict(row)
        item["edge_ids"] = list(live.bridge_edge_ids.get(bid, []))
        if item.get("cut_off_pct_if_closed") is None:
            if bid in cmp_pct_by_bid:
                item["cut_off_pct_if_closed"] = cmp_pct_by_bid[bid]
            elif bid in preset_pct_by_bid:
                item["cut_off_pct_if_closed"] = preset_pct_by_bid[bid]
            elif float(item.get("people_affected", 0.0) or 0.0) > 0.0:
                total_pop = float(live.hex_pop.sum()) if getattr(live, "hex_pop", None) is not None else 0.0
                if total_pop > 0.0:
                    item["cut_off_pct_if_closed"] = round(
                        float(item["people_affected"]) / total_pop * 100.0, 4
                    )
        enriched_rows.append(item)
    return build_critical_bridge_preset(enriched_rows, k=k, preset_id=preset_id, label=label)


def _slice_recovery_for_k(
    max_rec: dict[str, Any],
    *,
    target_k: int,
    total_base_pop: float,
    total_cut_off_pop: float,
    amber: float,
    red: float,
) -> dict[str, Any]:
    """Slice a single max-K deterministic CELF/Plan-B recovery run down to target_k."""
    def _cflag(ratio: float) -> str:
        if ratio > red:
            return "red"
        if ratio > amber:
            return "amber"
        return "green"

    plans_out: list[dict[str, Any]] = []
    c_shuttles_k: list[dict[str, Any]] = []
    tot_base = max(1.0, float(total_base_pop))
    for p in max_rec["plans"]:
        pd = p.model_dump()
        if pd["plan_id"] == "A":
            plans_out.append(pd)
            continue
        sh_k = list(pd["shuttles"][:target_k])
        sh_restored = round(sum(float(s["marginal_gain"]) for s in sh_k), 1)
        sh_capped = round(sum(float(s["people_restored_capped"]) for s in sh_k), 1)
        st_restored = float(pd.get("people_restored_by_short_turns", 0.0)) if pd["plan_id"] == "C" else 0.0
        tot_restored = round(st_restored + sh_restored, 1)
        tot_capped = min(round(st_restored + sh_capped, 1), tot_restored)
        max_lr = max((float(s["load_ratio"]) for s in sh_k), default=0.0)
        pd["shuttles"] = sh_k
        pd["shuttle_count"] = len(sh_k)
        pd["people_restored"] = tot_restored
        pd["people_restored_capped"] = tot_capped
        if pd["plan_id"] == "C":
            pd["people_restored_by_shuttles"] = sh_restored
            c_shuttles_k = sh_k
        pd["pct_cut_off"] = round(max(0.0, (float(total_cut_off_pop) - tot_restored) / tot_base * 100.0), 2)
        pd["crowding_max_ratio"] = round(max_lr, 2)
        pd["crowding_flag"] = _cflag(max_lr)
        plans_out.append(pd)

    return {
        "shuttle_k": int(target_k),
        "plans": plans_out,
        "selected_shuttles": c_shuttles_k,
        "crowding_flags": {s["shuttle_id"]: s["crowding_flag"] for s in c_shuttles_k},
        "short_turns_feasible_total": int(max_rec["short_turns_feasible_total"]),
        "short_turns_applied_count": int(max_rec["short_turns_applied_count"]),
        "fleet_needed_patterns": int(max_rec["fleet_needed_patterns"]),
        "fleet_needed_buses": int(max_rec["fleet_needed_buses"]),
        "people_restored_by_short_turns": float(max_rec["people_restored_by_short_turns"]),
        "people_restored_by_shuttles": round(sum(float(s["marginal_gain"]) for s in c_shuttles_k), 1),
        "background_occupancy": max_rec["background_occupancy"],
        "calibration_status": max_rec["calibration_status"],
        "crowded_corridors": [c.model_dump() for c in max_rec["crowded_corridors"]],
        "n_amber_routes": int(max_rec["n_amber_routes"]),
        "n_red_routes": int(max_rec["n_red_routes"]),
        "baseline_red_share": float(max_rec["baseline_red_share"]),
        "short_turn_detour_coords": list(max_rec["short_turn_detour_coords"]),
    }


def _build_preset_specs(
    profile_raw: dict[str, Any],
    live: Any,
    extras: dict[str, Any] | None,
    discharges: tuple[int, ...],
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for d in discharges:
        tag = f"{int(d) // 1000}k" if int(d) % 1000 == 0 else str(int(d))
        specs.append(
            {
                "preset_id": f"flood_{tag}",
                "label": f"Flood {int(d):,} cusecs",
                "description": f"River discharge scenario at {int(d):,} cusecs with connected HAND closures.",
                "discharge_cusecs": int(d),
                "blocked_bridge_ids": [],
                "blocked_edge_ids": [],
                "blocked_route_pattern_ids": [],
                "blocked_station_ids": [],
            }
        )

    if extras is not None and extras.get("resolved_top15_names"):
        cb = _derive_bridge_preset_from_extras(
            live,
            extras,
            k=3,
            preset_id="critical_bridges",
            label="Top-3 critical bridges",
        )
        specs.append(
            {
                "preset_id": "critical_bridges",
                "label": cb["label"],
                "description": "Derived strictly from criticality extras top-3 ranking via build_critical_bridge_preset().",
                "discharge_cusecs": 0,
                "blocked_bridge_ids": list(cb["blocked_bridge_ids"]),
                "blocked_edge_ids": [str(e) for e in cb["blocked_edge_ids"]],
                "blocked_route_pattern_ids": [],
                "blocked_station_ids": [],
                "derived_from_extras": cb,
            }
        )

    for decl in profile_raw.get("presets") or []:
        if not isinstance(decl, dict) or not decl.get("id"):
            continue
        pid = str(decl["id"])
        blocked_bridges = [str(x) for x in (decl.get("blocked_bridge_ids") or [])]
        blocked_edges = [str(x) for x in (decl.get("blocked_edge_ids") or [])]
        blocked_patterns = [str(x) for x in (decl.get("blocked_route_pattern_ids") or [])]
        blocked_stations = [str(x) for x in (decl.get("blocked_station_ids") or [])]
        selector = decl.get("bridge_selector")
        derived_meta: dict[str, Any] | None = None
        if isinstance(selector, dict) and selector.get("source") == "criticality_extras":
            if extras is not None and extras.get("resolved_top15_names"):
                top_k = int(selector.get("top_k", 1))
                derived_meta = _derive_bridge_preset_from_extras(
                    live,
                    extras,
                    k=top_k,
                    preset_id=pid,
                    label=str(decl.get("label") or pid),
                )
                for bid in derived_meta["blocked_bridge_ids"]:
                    if bid not in blocked_bridges:
                        blocked_bridges.append(bid)
                for eid in derived_meta["blocked_edge_ids"]:
                    s_eid = str(eid)
                    if s_eid not in blocked_edges:
                        blocked_edges.append(s_eid)
            else:
                continue
        specs.append(
            {
                "preset_id": pid,
                "label": str(decl.get("label") or pid),
                "description": str(decl.get("description") or ""),
                "discharge_cusecs": int(decl.get("discharge_cusecs", 0)),
                "blocked_bridge_ids": blocked_bridges,
                "blocked_edge_ids": blocked_edges,
                "blocked_route_pattern_ids": blocked_patterns,
                "blocked_station_ids": blocked_stations,
                **({"derived_from_extras": derived_meta} if derived_meta is not None else {}),
            }
        )
    return specs


def prebake_city(
    snapshot_dir: Path,
    profile_path: Path,
    assumptions_path: Path,
    out_dir: Path,
    *,
    discharges: tuple[int, ...] = DEFAULT_DISCHARGES,
    recovery_ks: tuple[int, ...] = DEFAULT_RECOVERY_KS,
    facility_type: str = "hospital",
    shuttle_k: int = 3,
    limit_s: int = 3600,
    extras_path: Path | None = None,
    clean_legacy: bool = True,
) -> dict[str, Any]:
    profile_raw = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    profile = load_city_profile(profile_path)
    assumptions = load_assumptions(assumptions_path)
    live = load_live_snapshot(snapshot_dir, assumptions, profile=profile)
    # Stamp presets with the active config/assumptions.default.json hash (single source of truth).
    ah = assumptions.config_hash()
    extras = _load_extras_json(profile.id, extras_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    if clean_legacy:
        for old_file in out_dir.glob(f"d*_{facility_type}_k*.json"):
            old_file.unlink(missing_ok=True)

    t_start = time.perf_counter()

    # Pre-bake Top-15 river-bridge criticality + T24B arterial & transit criticality
    crit_items = criticality_live(live, assumptions, ah)
    _fi, fac_nodes, _n2f = _facility_pool(live, facility_type)
    base_wt_w = build_view_weights(live.graph, ModeView.WALK_TRANSIT, reverse=False)
    valid_hx = live.hex_snap_nodes >= 0
    t24b = rank_arterial_and_transit_criticality(
        live.graph,
        fac_nodes,
        live.hex_snap_nodes[valid_hx],
        live.hex_pop[valid_hx],
        base_wt_w,
        max_arterial_groups=10,
        max_transit_groups=10,
        limit_s=float(assumptions.hospital_limit_s.value),
    )

    edge_u, edge_v = _edge_endpoints(live.graph)
    top_arterials = list(t24b["arterials"][:10])
    top_transit = list(t24b["transit_patterns"][:10])
    arterial_wids = {
        int(r.group_id[4:])
        for r in top_arterials
        if r.group_id.startswith("way:") and r.group_id[4:].isdigit()
    }
    osm_way_names = _lookup_osm_way_names(arterial_wids, profile_raw)
    route_labels = _load_route_meta_labels(profile.id)
    metro_layer_int = int(EdgeLayer.METRO_RIDE)

    def _row_to_item(rank: int, row: Any, kind: str) -> dict[str, Any]:
        lon, lat = edge_group_lonlat(live, row.edge_ids, edge_u=edge_u, edge_v=edge_v)
        gid = str(row.group_id)
        if kind == "arterial":
            wid = int(gid[4:]) if gid.startswith("way:") and gid[4:].isdigit() else -1
            osm_name = osm_way_names.get(wid)
            if osm_name:
                display_name = osm_name
            else:
                ward = _nearest_ward_name(live, lon, lat)
                display_name = f"Arterial near {ward}"
        elif kind == "transit_pattern":
            pid_str = gid.removeprefix("pattern:")
            if pid_str in route_labels:
                display_name = route_labels[pid_str]
            else:
                is_metro = any(
                    0 <= int(eid) < live.graph.n_edges and int(live.graph.layer[int(eid)]) == metro_layer_int
                    for eid in row.edge_ids
                )
                prefix = "Metro" if is_metro else "Bus"
                display_name = f"{prefix} #{pid_str}"
        else:
            area = _nearest_ward_name(live, lon, lat)
            display_name = resolve_bridge_display_name(row.name, ward_or_area=area)
        return {
            "rank": rank,
            "bridge_id": gid,
            "name": display_name,
            "kind": kind,
            "discharge_threshold": 0,
            "cut_off_pct_if_closed": round(float(row.pct_cut_off * 100.0), 2),
            "people_affected": round(float(row.people_cut_off), 1),
            "mean_delta_s": round(float(row.fixed_cohort_delta_s), 1),
            "lon": lon,
            "lat": lat,
        }

    tau_val: float | None = None
    if extras is not None:
        k_obj = extras.get("kendall_tau_b")
        if isinstance(k_obj, dict) and isinstance(k_obj.get("tau"), (int, float)):
            tau_val = float(k_obj["tau"])

    crit_payload = {
        "city_id": profile.id,
        "scope": live.snapshot_mode,
        "data_mode": "prebaked",
        "is_synthetic": live.is_synthetic,
        "assumptions_hash": ah,
        "data_year": live.data_year,
        "kendall_tau_b": tau_val,
        "bridges": [item.model_dump() for item in crit_items],
        "arterials": [_row_to_item(i, r, "arterial") for i, r in enumerate(top_arterials, start=1)],
        "transit_patterns": [_row_to_item(i, r, "transit_pattern") for i, r in enumerate(top_transit, start=1)],
    }
    _atomic_write_text(out_dir / "criticality.json", json.dumps(crit_payload, indent=2))

    specs = _build_preset_specs(profile_raw, live, extras, discharges)
    primary_k = int(shuttle_k)
    ks_ordered = sorted(set([primary_k, *(int(k) for k in recovery_ks)]))

    baked_entries: list[dict[str, Any]] = []
    for spec in specs:
        t0 = time.perf_counter()
        pid = spec["preset_id"]
        discharge, stage = resolve_live_discharge_stage(live, spec["discharge_cusecs"], None)
        ev = evaluate_live_v2(
            live=live,
            assumptions=assumptions,
            assumptions_hash=ah,
            stage_m=stage,
            blocked_bridge_ids=spec["blocked_bridge_ids"],
            blocked_edge_ids=spec["blocked_edge_ids"],
            well_lit_safe=False,
            step_free=False,
            facility_type=facility_type,
            limit_s=limit_s,
            blocked_route_pattern_ids=spec["blocked_route_pattern_ids"],
            blocked_station_ids=spec["blocked_station_ids"],
        )

        # Run deterministic CELF + Plan B + short-turns ONCE at max(ks_ordered), then slice for each K.
        max_k = max(ks_ordered)
        max_rec = recover_live_v2(
            live=live,
            assumptions=assumptions,
            assumptions_hash=ah,
            stage_m=stage,
            blocked_bridge_ids=spec["blocked_bridge_ids"],
            blocked_edge_ids=spec["blocked_edge_ids"],
            facility_type=facility_type,
            shuttle_k=max_k,
            blocked_route_pattern_ids=spec["blocked_route_pattern_ids"],
            blocked_station_ids=spec["blocked_station_ids"],
            limit_s=limit_s,
        )
        kpis = ev["kpis"]
        tot_base_pop = float(kpis.total_people) * float(kpis.baseline_connected_pct or 100.0) / 100.0
        amber_thr = float(assumptions.crowding_amber.value)
        red_thr = float(assumptions.crowding_red.value)
        recoveries_by_k: dict[str, dict[str, Any]] = {
            str(k_val): _slice_recovery_for_k(
                max_rec,
                target_k=k_val,
                total_base_pop=tot_base_pop,
                total_cut_off_pop=float(kpis.cut_off_people),
                amber=amber_thr,
                red=red_thr,
            )
            for k_val in ks_ordered
        }
        primary_rec = recoveries_by_k[str(primary_k)]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fname = f"{pid}.json"
        closed_list = ev["closed_bridge_ids"]
        print(
            f"[prebake] {pid}: {kpis.pct_cut_off:.2f}% cut off, "
            f"short_turns={primary_rec['short_turns_applied_count']}/{primary_rec['short_turns_feasible_total']}, "
            f"all_three={kpis.pct_all_three}, {elapsed_ms:.0f} ms",
            flush=True,
        )
        eval_payload = {
            "preset_id": pid,
            "label": spec["label"],
            "description": spec["description"],
            "city_id": profile.id,
            "scope": live.snapshot_mode,
            "data_mode": "prebaked",
            "is_synthetic": live.is_synthetic,
            "timing_ms": elapsed_ms,
            "assumptions_hash": ah,
            "data_year": live.data_year,
            "scenario_label": f"[PRE-BAKED {live.snapshot_mode}] {spec['label']} ({len(closed_list)} closed)",
            "discharge_cusecs": discharge,
            "stage_m": stage,
            "facility_type": facility_type,
            "limit_s": limit_s,
            "search_limit_s": ev["search_limit_s"],
            "connect_limit_s": ev["connect_limit_s"],
            "shuttle_k": primary_k,
            "blocked_bridge_ids": closed_list,
            "blocked_edge_ids": spec["blocked_edge_ids"],
            "blocked_route_pattern_ids": ev["blocked_route_pattern_ids"],
            "blocked_station_ids": ev["blocked_station_ids"],
            "kpis": kpis.model_dump(),
            "cut_off_hexes": [h.model_dump() for h in ev["cut_off_hexes"]],
            "all_hexes": [h.model_dump() for h in ev["all_hexes"]],
            "unreachable_facilities": [u.model_dump() for u in ev["unreachable"]],
            "sensitivity_sweep": [s.model_dump() for s in ev["sweep"]],
            "underground_metro_closed": ev["underground_metro_closed"],
            "crowded_corridors": [c.model_dump() for c in ev["crowded_corridors"]],
            "n_amber_routes": ev["n_amber_routes"],
            "n_red_routes": ev["n_red_routes"],
            "baseline_red_share": ev["baseline_red_share"],
            "calibration_status": ev["calibration_status"],
            # Primary K=3 recovery fields at top level for direct read compatibility
            **primary_rec,
            # Compact K in {3, 5, 10} recovery summaries (no duplicated hex arrays)
            "recoveries_by_k": recoveries_by_k,
        }
        if "derived_from_extras" in spec:
            eval_payload["derived_from_extras"] = spec["derived_from_extras"]

        _atomic_write_text(out_dir / fname, json.dumps(eval_payload, separators=(",", ":")))
        baked_entries.append(
            {
                "id": pid,
                "label": spec["label"],
                "description": spec["description"],
                "file": fname,
                "discharge_cusecs": discharge,
                "stage_m": stage,
                "blocked_bridge_ids": spec["blocked_bridge_ids"],
                "blocked_station_ids": ev["blocked_station_ids"],
                "blocked_route_pattern_ids": ev["blocked_route_pattern_ids"],
                "facility_type": facility_type,
                "shuttle_k": primary_k,
                "recovery_ks": ks_ordered,
                "limit_s": limit_s,
                "pct_cut_off": kpis.pct_cut_off,
                "cut_off_people": kpis.cut_off_people,
                "pct_all_three": kpis.pct_all_three,
                "closed_crossings": len(closed_list),
                "short_turns_feasible_total": int(primary_rec["short_turns_feasible_total"]),
                "short_turns_applied_count": int(primary_rec["short_turns_applied_count"]),
                "calibration_status": ev["calibration_status"],
                "bake_ms": elapsed_ms,
            }
        )

    index_payload = {
        "city_id": profile.id,
        "scope": live.snapshot_mode,
        "data_mode": "prebaked",
        "is_synthetic": live.is_synthetic,
        "assumptions_hash": ah,
        "snapshot_manifest_hash": live.assumptions_hash,
        "data_year": live.data_year,
        "recovery_ks": ks_ordered,
        "total_bake_s": round(time.perf_counter() - t_start, 2),
        "criticality_file": "criticality.json",
        "presets": baked_entries,
    }
    _atomic_write_text(out_dir / "index.json", json.dumps(index_payload, indent=2))
    return index_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-bake deterministic Anvexa scenario presets.")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--assumptions", type=Path, default=Path("backend/config/assumptions.default.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--discharges", type=int, nargs="+", default=list(DEFAULT_DISCHARGES))
    parser.add_argument("--recovery-ks", type=int, nargs="+", default=list(DEFAULT_RECOVERY_KS))
    parser.add_argument("--facility-type", type=str, default="hospital")
    parser.add_argument("--shuttle-k", type=int, default=3)
    parser.add_argument("--extras", type=Path, default=None)
    parser.add_argument("--keep-legacy", action="store_true")
    args = parser.parse_args()
    idx = prebake_city(
        args.snapshot,
        args.profile,
        args.assumptions,
        args.out,
        discharges=tuple(args.discharges),
        recovery_ks=tuple(args.recovery_ks),
        facility_type=args.facility_type,
        shuttle_k=args.shuttle_k,
        extras_path=args.extras,
        clean_legacy=not args.keep_legacy,
    )
    print(json.dumps(idx, indent=2))


if __name__ == "__main__":
    main()
