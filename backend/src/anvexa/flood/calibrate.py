"""T14B: Monotone discharge-to-stage calibration anchored on river-bridge asset thresholds.

# ponytail: fits cumulative-max isotonic anchors using token-matched named river bridges
(plus diagnostic comparison against flood_ladder 30m DEM HAND readings) so a single
inland coordinate never flatlines the stage curve.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pyproj import Transformer

from anvexa.config import CityProfile, load_city_profile
from anvexa.flood.scenarios import discharge_to_stage_m, fit_monotone_calibration_curve
from anvexa.graph.multimodal import EdgeFlag

_STOP_WORDS = {"bridge", "flyover", "road", "marg", "path", "peth", "the", "of"}


def _tokens(name: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", name.lower()) if t and t not in _STOP_WORDS]


def _bridge_matches_name(target: str, candidate: str) -> bool:
    """Match abbreviated profile bridge names against longer OSM names via token prefix overlap."""
    tlow = target.strip().lower()
    clow = candidate.strip().lower()
    if not tlow or not clow:
        return False
    if tlow in clow or clow in tlow:
        return True
    tt = _tokens(tlow)
    ct = _tokens(clow)
    if not tt or not ct:
        return False
    # Require every target token to prefix-match (or equal) some candidate token (min 4 chars for prefix).
    matched = 0
    for tok in tt:
        if any(tok == c or (len(tok) >= 4 and (c.startswith(tok) or tok.startswith(c))) for c in ct):
            matched += 1
    return matched == len(tt)


def _load_edge_coords_and_hand(
    snapshot_dir: Path,
    crs_epsg: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (mid_lon, mid_lat, hand_m, flags) for all edges in graph.npz."""
    with np.load(snapshot_dir / "graph.npz", allow_pickle=False) as z:
        indptr = np.asarray(z["indptr"], dtype=np.int32)
        indices = np.asarray(z["indices"], dtype=np.int32)
        edge_id_of_csr = np.asarray(z["edge_id_of_csr_pos"], dtype=np.int32)
        node_xy = np.asarray(z["node_xy"], dtype=np.float64)
        hand_m = np.asarray(z["hand_m"], dtype=np.float32)
        flags = np.asarray(z["flags"], dtype=np.uint32)

    n_edges = len(hand_m)
    counts = np.diff(indptr)
    rows = np.repeat(np.arange(len(indptr) - 1, dtype=np.int32), counts)
    u = np.full(n_edges, -1, dtype=np.int32)
    v = np.full(n_edges, -1, dtype=np.int32)
    u[edge_id_of_csr] = rows
    v[edge_id_of_csr] = indices

    valid = (u >= 0) & (v >= 0)
    mx = np.full(n_edges, np.nan, dtype=np.float64)
    my = np.full(n_edges, np.nan, dtype=np.float64)
    mx[valid] = 0.5 * (node_xy[u[valid], 0] + node_xy[v[valid], 0])
    my[valid] = 0.5 * (node_xy[u[valid], 1] + node_xy[v[valid], 1])

    tr = Transformer.from_crs(int(crs_epsg), "OGC:CRS84", always_xy=True)
    lon, lat = tr.transform(mx, my)
    return (
        np.asarray(lon, dtype=np.float64),
        np.asarray(lat, dtype=np.float64),
        hand_m,
        flags,
    )


def _nearest_hand_summary(
    lon: float,
    lat: float,
    edge_lon: np.ndarray,
    edge_lat: np.ndarray,
    edge_hand: np.ndarray,
    eligible_mask: np.ndarray,
    radius_m: float = 150.0,
) -> tuple[float | None, float | None, int, float | None]:
    """Return (min_hand_m, p25_hand_m, edges_sampled, nearest_edge_m) within radius_m."""
    cos_lat = math.cos(math.radians(lat))
    dx = (edge_lon - lon) * 111_320.0 * cos_lat
    dy = (edge_lat - lat) * 110_574.0
    dist_m = np.hypot(dx, dy)
    sel = eligible_mask & np.isfinite(edge_hand) & (edge_hand >= 0.0) & (dist_m <= radius_m)
    if not np.any(sel):
        return None, None, 0, None
    vals = edge_hand[sel]
    return float(np.min(vals)), float(np.percentile(vals, 25)), int(np.sum(sel)), float(np.min(dist_m[sel]))


def calibrate_snapshot(
    snapshot_dir: Path,
    profile: CityProfile,
    *,
    report_path: Path | None = None,
    update_manifest: bool = True,
    eval_discharge: float = 40000.0,
) -> dict[str, Any]:
    """Fit monotone discharge-to-stage curve using matched river-bridge asset thresholds.

    Falls back to nearest low-bank (min) HAND of flood_ladder rungs if fewer than 1
    asset threshold matches inside the snapshot bbox.
    """
    manifest_path = snapshot_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    crs_epsg = int(manifest.get("crs_epsg") or 4326)

    edge_lon, edge_lat, edge_hand, edge_flags = _load_edge_coords_and_hand(snapshot_dir, crs_epsg)
    eligible = (edge_flags & np.uint32(EdgeFlag.DRY_FLYOVER)) == 0

    # Group river bridges by osm_way_id to match API semantics
    br_df = pd.read_parquet(snapshot_dir / "bridges.parquet")
    rb_df = br_df[br_df["cls"] == "river_bridge"].copy()
    grouped_rb: dict[int, dict[str, Any]] = {}
    for row in rb_df.itertuples(index=False):
        wid = int(row.osm_way_id) if pd.notna(row.osm_way_id) else -int(row.edge_id)
        hand = float(row.hand_m) if pd.notna(row.hand_m) else float("nan")
        bname = str(getattr(row, "name", "") or "").strip()
        rec = grouped_rb.setdefault(wid, {"name": bname, "hands": []})
        if not rec["name"] and bname:
            rec["name"] = bname
        if math.isfinite(hand):
            rec["hands"].append(hand)

    # 1) Match asset_thresholds against named river bridges
    anchor_d: list[float] = [0.0]
    anchor_s: list[float] = [0.0]
    anchor_rows: list[dict[str, Any]] = []
    for thr in sorted(profile.asset_thresholds, key=lambda t: t.discharge_cusecs):
        matches = [rec for rec in grouped_rb.values() if _bridge_matches_name(thr.name, rec["name"])]
        hands = [h for m in matches for h in m["hands"]]
        min_h = min(hands) if hands else None
        matched_names = sorted({m["name"] for m in matches if m["name"]})
        if min_h is not None and min_h > 0.0:
            anchor_d.append(float(thr.discharge_cusecs))
            anchor_s.append(float(min_h))
        anchor_rows.append(
            {
                "name": thr.name,
                "matched_names": matched_names,
                "threshold_cusecs": int(thr.discharge_cusecs),
                "min_hand_m": None if min_h is None else round(min_h, 3),
                "source": thr.source,
            }
        )

    # 2) Sample flood_ladder for diagnostic comparison (or fallback if no bridge anchors)
    ladder_rows: list[dict[str, Any]] = []
    for rung in sorted(profile.flood_ladder, key=lambda r: r.discharge_cusecs):
        h_min, h_p25, n_edges, min_d = _nearest_hand_summary(
            rung.lon, rung.lat, edge_lon, edge_lat, edge_hand, eligible, radius_m=150.0
        )
        ladder_rows.append(
            {
                "discharge_cusecs": int(rung.discharge_cusecs),
                "locality": rung.locality,
                "lon": rung.lon,
                "lat": rung.lat,
                "source": rung.source,
                "sampled_hand_min_m": None if h_min is None else round(h_min, 3),
                "sampled_hand_p25_m": None if h_p25 is None else round(h_p25, 3),
                "edges_sampled": n_edges,
                "nearest_edge_m": None if min_d is None else round(min_d, 1),
            }
        )

    method = "asset_threshold_anchor_isotonic"
    if len(anchor_d) < 2:
        method = "ladder_min_hand_fallback_isotonic"
        for r in ladder_rows:
            if r["sampled_hand_min_m"] is not None:
                anchor_d.append(float(r["discharge_cusecs"]))
                anchor_s.append(max(0.0, float(r["sampled_hand_min_m"])))

    if len(anchor_d) < 2:
        raise ValueError("Insufficient anchor or ladder points inside snapshot bbox to fit calibration curve")

    curve_d, curve_s = fit_monotone_calibration_curve(anchor_d, anchor_s)
    uniq_d: list[float] = []
    uniq_s: list[float] = []
    for d_val, s_val in zip(curve_d.tolist(), curve_s.tolist()):
        if uniq_d and abs(d_val - uniq_d[-1]) < 1e-6:
            uniq_s[-1] = max(uniq_s[-1], s_val)
        else:
            uniq_d.append(d_val)
            uniq_s.append(s_val)

    # Extend monotone linear tail past the highest anchor up to max(60000, ladder_max)
    max_ladder = max((float(r.discharge_cusecs) for r in profile.flood_ladder), default=uniq_d[-1])
    if max_ladder > uniq_d[-1] and len(uniq_d) >= 2:
        d1, d2 = uniq_d[-2], uniq_d[-1]
        s1, s2 = uniq_s[-2], uniq_s[-1]
        slope = max(0.0, (s2 - s1) / max(1.0, d2 - d1))
        uniq_d.append(max_ladder)
        uniq_s.append(s2 + slope * (max_ladder - d2))

    d_arr = np.asarray(uniq_d, dtype=np.float64)
    s_arr = np.asarray(uniq_s, dtype=np.float64)

    for row in ladder_rows:
        row["calibrated_stage_m"] = round(discharge_to_stage_m(float(row["discharge_cusecs"]), d_arr, s_arr), 3)

    eval_stage_m = discharge_to_stage_m(eval_discharge, d_arr, s_arr)
    pred_flooded_count = sum(
        1 for rec in grouped_rb.values() if rec["hands"] and min(rec["hands"]) <= eval_stage_m
    )

    asset_checks: list[dict[str, Any]] = []
    tp = fp = fn = tn = 0
    for ar in anchor_rows:
        min_h = ar["min_hand_m"]
        expected = ar["threshold_cusecs"] <= eval_discharge
        if min_h is None:
            asset_checks.append({**ar, "expected_closed_at_eval": expected, "predicted_closed_at_eval": None, "outcome": "unmatched"})
            continue
        predicted = min_h <= eval_stage_m
        if expected and predicted:
            outcome = "TP"
            tp += 1
        elif not expected and predicted:
            outcome = "FP"
            fp += 1
        elif expected and not predicted:
            outcome = "FN"
            fn += 1
        else:
            outcome = "TN"
            tn += 1
        asset_checks.append({**ar, "expected_closed_at_eval": expected, "predicted_closed_at_eval": predicted, "outcome": outcome})

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None

    result: dict[str, Any] = {
        "city_id": profile.id,
        "scope": manifest.get("mode", "corridor"),
        "showcase_event": profile.showcase_event,
        "eval_discharge_cusecs": int(eval_discharge),
        "eval_stage_m": round(eval_stage_m, 3),
        "curve": {
            "discharges": [round(x, 1) for x in uniq_d],
            "stages_m": [round(x, 3) for x in uniq_s],
            "method": method,
            "source": f"{profile.id}.yaml asset_thresholds + Copernicus GLO-30 HAND",
        },
        "anchors": anchor_rows,
        "ladder_rows": ladder_rows,
        "river_bridges_total": len(grouped_rb),
        "river_bridges_predicted_flooded": pred_flooded_count,
        "asset_checks": asset_checks,
        "confusion_in_sample": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision_in_sample": None if precision is None else round(precision, 3),
        "recall_in_sample": None if recall is None else round(recall, 3),
    }

    if update_manifest:
        manifest["discharge_curve"] = result["curve"]
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# Flood Calibration & Historical Check — {profile.name} (`T14B`)",
            "",
            f"- **Scope:** `{result['scope']}` snapshot (NOT full city)",
            f"- **Reference event:** {profile.showcase_event}",
            f"- **Method:** `{method}` — anchored on matched named river-bridge approach HAND elevations (`dry_flyover` excluded), avoiding bias from inland/upland 30 m DEM pixels.",
            f"- **Caveat:** Descriptive validation report (NOT a pytest assertion). Confusion counts below are **in-sample** on the `{tp + fp + fn + tn}` matched anchor bridges and must NOT be presented as out-of-sample ML accuracy.",
            "",
            "## 1. Calibrated Anchor Knots",
            "",
            "| Discharge (cusecs) | Stage (m) |",
            "|---:|---:|",
        ]
        for dv, sv in zip(uniq_d, uniq_s):
            lines.append(f"| {dv:,.0f} | {sv:.3f} |")

        lines.extend(
            [
                "",
                f"Stored in `data/snapshots/{profile.id}/manifest.json` under `discharge_curve`.",
                "",
                f"## 2. Check at {int(eval_discharge):,} cusecs (calibrated stage `{eval_stage_m:.3f} m`)",
                "",
                f"- **River-bridge groups in snapshot:** `{len(grouped_rb)}`",
                f"- **Predicted flooded (`min approach HAND <= {eval_stage_m:.3f} m`):** `{pred_flooded_count}` / `{len(grouped_rb)}`",
                f"- **In-sample anchor check:** TP=`{tp}`, FP=`{fp}`, FN=`{fn}`, TN=`{tn}`"
                + (
                    f" (precision=`{precision:.2f}`, recall=`{recall:.2f}`)"
                    if precision is not None and recall is not None
                    else ""
                ),
                "",
                "| Profile Bridge | Matched OSM Name(s) | Threshold (cusecs) | Expected Closed | Min HAND (m) | Predicted Closed | Outcome |",
                "|---|---|---:|:---:|---:|:---:|:---:|",
            ]
        )
        for a in asset_checks:
            mh = "n/a" if a["min_hand_m"] is None else f"{a['min_hand_m']:.3f}"
            pred_s = "n/a" if a["predicted_closed_at_eval"] is None else ("Yes" if a["predicted_closed_at_eval"] else "No")
            mnames = ", ".join(a["matched_names"]) if a["matched_names"] else "—"
            lines.append(
                f"| {a['name']} | {mnames} | {a['threshold_cusecs']:,} | {'Yes' if a['expected_closed_at_eval'] else 'No'} | {mh} | {pred_s} | `{a['outcome']}` |"
            )

        lines.extend(
            [
                "",
                "## 3. Diagnostic Comparison Against `flood_ladder` (30 m DEM, 150 m radius)",
                "",
                "Why we do NOT fit directly to upland locality coordinates: several `flood_ladder` points lie on elevated terraces (`16–21 m` HAND) in the coarse 30 m Copernicus DEM even though riverbank inundation starts much lower.",
                "",
                "| Discharge (cusecs) | Locality | Min HAND 150 m (m) | p25 HAND 150 m (m) | Edges | Calibrated Stage (m) | Source |",
                "|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for r in ladder_rows:
            hmin = "n/a" if r["sampled_hand_min_m"] is None else f"{r['sampled_hand_min_m']:.3f}"
            hp25 = "n/a" if r["sampled_hand_p25_m"] is None else f"{r['sampled_hand_p25_m']:.3f}"
            lines.append(
                f"| {r['discharge_cusecs']:,} | {r['locality']} | {hmin} | {hp25} | {r['edges_sampled']} | {r['calibrated_stage_m']:.3f} | {r['source']} |"
            )

        lines.extend(
            [
                "",
                "## 4. Honest Limitations",
                "",
                "- Only the named river-bridge thresholds listed in the city profile YAML are anchored; add verified agency gauge ratings before operational use.",
                "- WorldPop 2020 demographic totals and OSM crossing classes are static; localized storm-drain/culvert flooding is separate from river stage.",
                "- Underpasses trigger independently at `underpass_stage_m = 0.25 m` per `anvexa.flood.scenarios.build_flood_closure_mask`.",
                "- `src/anvexa/api/loader.py` reuses `_bridge_matches_name()` when binding `asset_thresholds` to OSM bridge names.",
            ]
        )
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate monotone discharge->stage curve for a snapshot.")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--eval-discharge", type=float, default=40000.0)
    parser.add_argument("--no-update-manifest", action="store_true")
    args = parser.parse_args()

    profile = load_city_profile(args.profile)
    res = calibrate_snapshot(
        args.snapshot,
        profile,
        report_path=args.report,
        update_manifest=not args.no_update_manifest,
        eval_discharge=args.eval_discharge,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
