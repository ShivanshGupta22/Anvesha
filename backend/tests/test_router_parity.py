"""T39 / Change Order v2 M6 parity gate: JS Web Worker Dijkstra (`worker_router.js`) vs Python CSR router.

Exercises the real `export_phone_pack` output -> real `frontend/public/worker_router.js`
executed inside Node's `vm` module via its `self.onmessage` contract against Python's
`build_view_weights` + `route_reverse_multisource`.

M6 rules enforced:
- Python vs JS **times match within `1e-6 s`** (`timeS` unrounded float64).
- Path metrics (`lit`%, `steps`, `max_slope`, `slope_unknown_count`, `main_road_share`)
  are **recomputed in Python on the exact `nodePath` that JS returned** (zero flaky
  equal-cost heap tie failures).
- V12 bridge/tunnel slope policy: `BRIDGE` / `RIVER_BRIDGE` / `DRY_FLYOVER` / `UNDERPASS`
  edges export `slope_pct = null` unless numeric OSM `incline` is present, and `worker_router.js`
  treats `null`/`NaN` slope as `unknown` (NOT dropped unless explicit `STEPS` or steep known slope).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from anvexa.graph.csr_engine import build_view_weights, compile_csr_bundle
from anvexa.graph.multimodal import EdgeFlag, EdgeLayer, ModeView, TransitPattern, build_multimodal_graph
from anvexa.graph.router import route_reverse_multisource
from anvexa.phone_pack import (
    FLAG_BIT_DRY_FLYOVER,
    FLAG_BIT_LIT,
    FLAG_BIT_MAIN_ROAD,
    FLAG_BIT_RIVER_BRIDGE,
    FLAG_BIT_STEPS,
    FLAG_BIT_UNDERPASS,
    FLAG_BIT_UNLIT,
    export_phone_pack,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER_JS = REPO_ROOT / "frontend" / "public" / "worker_router.js"
PUNE_PACK_DIR = REPO_ROOT / "data" / "phone_packs" / "pune"
EXPECTED_PRIVACY_NOTE = "Location stays on device; nothing is logged"
TIME_TOL_S = 1e-6

NODE_HARNESS = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const zlib = require('zlib');

const workerPath = process.argv[1];
const packDir = process.argv[2];
const routeReq = JSON.parse(process.argv[3]);

const code = fs.readFileSync(workerPath, 'utf8');

const pending = new Map();
let nextId = 1;

const sandbox = {
  console,
  URL,
  TextDecoder,
  TextEncoder,
  Response,
  DecompressionStream: globalThis.DecompressionStream,
  crypto: require('crypto').webcrypto,
  Int32Array,
  Uint8Array,
  Float32Array,
  Float64Array,
  Set,
  Map,
  Math,
  Number,
  Boolean,
  Infinity,
  NaN,
  Promise,
  Error,
  JSON,
  fetch: async (url) => {
    const prefix = '/phone-pack/parity/';
    if (!url.startsWith(prefix)) {
      return { ok: false, status: 404, json: async () => ({}) };
    }
    const fname = url.slice(prefix.length);
    const full = path.join(packDir, fname);
    if (!fs.existsSync(full)) {
      return { ok: false, status: 404, json: async () => ({}) };
    }
    const raw = fs.readFileSync(full);
    const text = fname.endsWith('.gz') ? zlib.gunzipSync(raw).toString('utf8') : raw.toString('utf8');
    return {
      ok: true,
      status: 200,
      json: async () => JSON.parse(text),
      text: async () => text,
      arrayBuffer: async () => raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength),
    };
  },
  self: {
    onmessage: null,
    postMessage: (msg) => {
      const waiter = pending.get(msg.id);
      if (waiter) {
        pending.delete(msg.id);
        if (msg.ok) waiter.resolve(msg.result);
        else waiter.reject(new Error(msg.error || 'worker error'));
      }
    },
  },
};
sandbox.globalThis = sandbox;

vm.runInNewContext(code, sandbox, { filename: workerPath });

function callWorker(action, payload) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    sandbox.self.onmessage({ data: { id, action, payload } });
  });
}

(async () => {
  if (typeof sandbox.self.onmessage !== 'function') {
    throw new Error('worker_router.js did not register self.onmessage');
  }
  const loadInfo = await callWorker('load', { cityId: 'parity' });
  const routeRes = await callWorker('route', routeReq);
  process.stdout.write(JSON.stringify({ loadInfo, routeRes }));
})().catch((err) => {
  process.stderr.write(String(err && err.stack ? err.stack : err));
  process.exit(1);
});
"""


def _build_and_export(
    tmp_path: Path,
    coords: list[tuple[float, float]],
    street_edges: list[dict[str, Any]],
    facilities: list[dict[str, Any]],
    *,
    transit_patterns: list[TransitPattern] | None = None,
    include_slope_pct: bool = True,
    osm_incline_pct: np.ndarray | None = None,
    osm_incline_by_way: dict[int, float] | None = None,
    compress: bool = False,
):
    node_xy = np.asarray(coords, dtype=np.float64)
    edge_list = build_multimodal_graph(
        len(coords),
        street_edges,
        transit_patterns=transit_patterns,
        node_xy=node_xy,
    )
    bundle = compile_csr_bundle(edge_list)

    snap_dir = tmp_path / "snap"
    pack_dir = tmp_path / "pack"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "manifest.json").write_text(
        json.dumps(
            {
                "city_id": "parity",
                "mode": "corridor",
                "is_synthetic": True,
                "assumptions_hash": "paritytest",
                "data_year": 2020,
                "crs_epsg": 4326,
            }
        ),
        encoding="utf-8",
    )
    npz_kwargs: dict[str, Any] = {
        "indptr": bundle.indptr,
        "indices": bundle.indices,
        "edge_id_of_csr_pos": bundle.edge_id_of_csr_pos,
        "w_walk": bundle.w_walk,
        "w_vehicle": bundle.w_vehicle,
        "w_transit": bundle.w_transit,
        "layer": bundle.layer,
        "flags": bundle.flags,
        "hand_m": bundle.hand_m,
        "osm_way_id": bundle.osm_way_id,
        "route_pattern_id": bundle.route_pattern_id,
        "node_xy": bundle.node_xy,
        "seg_indptr": bundle.seg_indptr,
        "seg_road_edge_ids": bundle.seg_road_edge_ids,
    }
    if include_slope_pct:
        npz_kwargs["slope_pct"] = bundle.slope_pct
    if osm_incline_pct is not None:
        npz_kwargs["osm_incline_pct"] = np.asarray(osm_incline_pct, dtype=np.float32)
    np.savez(snap_dir / "graph.npz", **npz_kwargs)
    pd.DataFrame(facilities).to_parquet(snap_dir / "facilities.parquet", index=False)
    manifest = export_phone_pack(
        snap_dir,
        pack_dir,
        compress=compress,
        osm_incline_by_way=osm_incline_by_way,
    )
    return bundle, pack_dir, manifest


def _load_pack_edges(pack_dir: Path) -> tuple[dict[str, Any], list[list[Any]]]:
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    gz = bool(manifest.get("compressed", False))
    edges: list[list[Any]] = []
    for ec in manifest["files"]["edge_chunks"]:
        raw = (pack_dir / ec["file"]).read_bytes()
        data = json.loads(gzip.decompress(raw) if gz else raw)
        edges.extend(data["edges"])
    return manifest, edges


def _recompute_path_metrics_py(
    pack_dir: Path,
    node_path: list[int],
    *,
    travel_mode: str = "walk_transit",
    step_free: bool = False,
    well_lit_safe: bool = False,
    max_slope_pct: float = 8.0,
    closed_way_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Recompute path metrics in Python directly on the exact ``nodePath`` returned by JS."""
    manifest, edges = _load_pack_edges(pack_dir)
    gz = bool(manifest.get("compressed", False))
    way_ids: list[int] = []
    for mc in manifest["files"]["edge_map_chunks"]:
        raw = (pack_dir / mc["file"]).read_bytes()
        data = json.loads(gzip.decompress(raw) if gz else raw)
        way_ids.extend(int(pair[1]) for pair in data["ids"])

    si = {name: i for i, name in enumerate(manifest["edge_schema"])}
    closed = {int(w) for w in (closed_way_ids or []) if int(w) > 0}
    has_main_road = any((int(e[si["compact_flags"]]) & FLAG_BIT_MAIN_ROAD) != 0 for e in edges)

    adj: dict[tuple[int, int], list[tuple[float, list[Any]]]] = {}
    for e, wid in zip(edges, way_ids):
        if wid > 0 and wid in closed:
            continue
        u = int(e[si["u"]])
        v = int(e[si["v"]])
        ws = float(e[si["walk_s_or_neg1"]])
        ts = float(e[si["transit_s_or_neg1"]])
        vs = float(e[si["vehicle_s_or_neg1"]])
        lyr = int(e[si["layer"]])
        fl = int(e[si["compact_flags"]])
        sp = e[si["slope_pct"]]
        is_walk_like = lyr in (0, 6)

        if travel_mode == "vehicle":
            if lyr != 1 or vs < 0:
                continue
            w = max(vs, 0.001)
        else:
            if step_free and is_walk_like:
                if fl & FLAG_BIT_STEPS:
                    continue
                if sp is not None and abs(float(sp)) > max_slope_pct:
                    continue
            w = ws
            if w < 0 and ts >= 0:
                w = ts
            elif w >= 0 and ts >= 0 and ts < w:
                w = ts
            if w < 0:
                continue
            w = max(w, 0.001)
            if well_lit_safe and is_walk_like:
                if fl & FLAG_BIT_UNLIT:
                    w *= 3.5
                elif not (fl & FLAG_BIT_LIT):
                    w *= 1.6
        adj.setdefault((u, v), []).append((w, e))

    total_time_s = 0.0
    walk_like_count = 0
    lit_count = 0
    steps_count = 0
    slope_unknown_count = 0
    main_road_count = 0
    known_slopes: list[float] = []

    for u, v in zip(node_path[:-1], node_path[1:]):
        cands = adj.get((int(u), int(v)))
        assert cands, f"Edge ({u}, {v}) from JS nodePath is not open in Python pack"
        w, e = min(cands, key=lambda pair: pair[0])
        total_time_s += w
        lyr = int(e[si["layer"]])
        fl = int(e[si["compact_flags"]])
        sp = e[si["slope_pct"]]
        if lyr in (0, 6):
            walk_like_count += 1
            if fl & FLAG_BIT_LIT:
                lit_count += 1
            if fl & FLAG_BIT_STEPS:
                steps_count += 1
            if sp is None:
                slope_unknown_count += 1
            else:
                known_slopes.append(abs(float(sp)))
            if fl & FLAG_BIT_MAIN_ROAD:
                main_road_count += 1

    return {
        "time_s": total_time_s,
        "walk_like_edges": walk_like_count,
        "lit_pct": (100.0 * lit_count / walk_like_count) if walk_like_count else None,
        "steps": steps_count,
        "max_slope": max(known_slopes) if known_slopes else None,
        "slope_unknown_count": slope_unknown_count,
        "main_road_share": (round(main_road_count / walk_like_count, 4) if (has_main_road and walk_like_count) else None),
    }


def _run_js_router(pack_dir: Path, route_req: dict[str, Any]) -> dict[str, Any]:
    node = shutil.which("node")
    assert node is not None, "node runtime is required to execute worker_router.js parity tests"
    assert WORKER_JS.is_file(), f"Missing {WORKER_JS}"
    proc = subprocess.run(
        [node, "-e", NODE_HARNESS, str(WORKER_JS), str(pack_dir), json.dumps(route_req)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"node parity harness failed: {proc.stderr}"
    return json.loads(proc.stdout)["routeRes"]


def _run_py_router(
    bundle,
    origin_node: int,
    facility_nodes: list[int],
    *,
    mode_view: ModeView = ModeView.WALK_TRANSIT,
    closed_way_ids: list[int] | None = None,
    step_free: bool = False,
    well_lit_safe: bool = False,
    steps_multiplier: float = 1.0,
) -> float:
    disabled = None
    if closed_way_ids:
        disabled = np.isin(bundle.osm_way_id, np.asarray(closed_way_ids, dtype=np.int64))
    rev_w = build_view_weights(
        bundle,
        mode_view,
        disabled_edges=disabled,
        reverse=True,
        step_free=step_free,
        safety_mode=well_lit_safe,
        steps_multiplier=steps_multiplier,
    )
    res = route_reverse_multisource(bundle, facility_nodes, rev_w, limit_s=7200.0)
    return float(res.dist[origin_node])


def _assert_time_and_metrics_parity(
    pack_dir: Path,
    js_res: dict[str, Any],
    py_s: float,
    *,
    travel_mode: str = "walk_transit",
    step_free: bool = False,
    well_lit_safe: bool = False,
    closed_way_ids: list[int] | None = None,
) -> dict[str, Any]:
    assert js_res["found"] is True
    assert js_res["privacyNote"] == EXPECTED_PRIVACY_NOTE
    assert isinstance(js_res["nodePath"], list) and len(js_res["nodePath"]) >= 2
    assert len(js_res["nodePath"]) == len(js_res["path"])
    assert isinstance(js_res.get("legs"), list) and len(js_res["legs"]) >= 1
    legs_time_sum = sum(float(leg["timeS"]) for leg in js_res["legs"])
    assert math.isclose(legs_time_sum, js_res["timeS"], abs_tol=TIME_TOL_S), (
        f"legs time sum mismatch: sum={legs_time_sum} timeS={js_res['timeS']}"
    )
    assert sum(int(leg["edgeCount"]) for leg in js_res["legs"]) == len(js_res["nodePath"]) - 1
    assert sum(int(leg["slopeUnknownEdges"]) for leg in js_res["legs"]) == js_res["slopeUnknownEdges"]
    assert math.isclose(js_res["timeS"], py_s, abs_tol=TIME_TOL_S), (
        f"time mismatch: js={js_res['timeS']} py={py_s}"
    )
    metrics = _recompute_path_metrics_py(
        pack_dir,
        js_res["nodePath"],
        travel_mode=travel_mode,
        step_free=step_free,
        well_lit_safe=well_lit_safe,
        closed_way_ids=closed_way_ids,
    )
    assert math.isclose(metrics["time_s"], py_s, abs_tol=TIME_TOL_S)
    assert js_res["slopeUnknownEdges"] == metrics["slope_unknown_count"]
    assert js_res["mainRoadShare"] == metrics["main_road_share"]
    return metrics


def test_parity_open_walk_graph(tmp_path: Path) -> None:
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.520),  # 1 mid
        (73.852, 18.520),  # 2 hosp-near (300.75s)
        (73.853, 18.521),  # 3 hosp-alt (400.25s)
    ]
    edges = [
        {"u": 0, "v": 1, "walk_s": 120.25, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 1.5, "osm_way_id": 101},
        {"u": 1, "v": 2, "walk_s": 180.50, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 2.0, "osm_way_id": 102},
        {"u": 0, "v": 3, "walk_s": 400.25, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 0.5, "osm_way_id": 103},
    ]
    facs = [
        {"facility_id": "hosp-near", "name": "Near Hosp", "type": "hospital", "node_id": 2, "lon": 73.852, "lat": 18.520, "hand_m": 20.0},
        {"facility_id": "hosp-alt", "name": "Alt Hosp", "type": "hospital", "node_id": 3, "lon": 73.853, "lat": 18.521, "hand_m": 20.0},
    ]
    bundle, pack_dir, _ = _build_and_export(tmp_path, coords, edges, facs)

    py_s = _run_py_router(bundle, 0, [2, 3])
    js_res = _run_js_router(
        pack_dir,
        {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "closedWayIds": [], "stageM": 0, "wellLitSafe": False, "stepFree": False},
    )

    assert math.isclose(py_s, 300.75, abs_tol=TIME_TOL_S)
    metrics = _assert_time_and_metrics_parity(pack_dir, js_res, py_s)
    assert metrics["lit_pct"] == 100.0
    assert metrics["steps"] == 0
    assert metrics["max_slope"] == 2.0
    assert js_res["time_s"] == round(py_s)
    assert js_res["facility"]["id"] == "hosp-near"


def test_parity_blocked_osm_way_id(tmp_path: Path) -> None:
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.520),  # 1 mid
        (73.852, 18.520),  # 2 hosp-near
        (73.853, 18.521),  # 3 hosp-alt
    ]
    edges = [
        {"u": 0, "v": 1, "walk_s": 120.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 501},
        {"u": 1, "v": 2, "walk_s": 180.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 502},
        {"u": 0, "v": 3, "walk_s": 400.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 503},
    ]
    facs = [
        {"facility_id": "hosp-near", "name": "Near Hosp", "type": "hospital", "node_id": 2, "lon": 73.852, "lat": 18.520, "hand_m": 20.0},
        {"facility_id": "hosp-alt", "name": "Alt Hosp", "type": "hospital", "node_id": 3, "lon": 73.853, "lat": 18.521, "hand_m": 20.0},
    ]
    bundle, pack_dir, _ = _build_and_export(tmp_path, coords, edges, facs)

    py_s = _run_py_router(bundle, 0, [2, 3], closed_way_ids=[501])
    js_res = _run_js_router(
        pack_dir,
        {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "closedWayIds": [501], "stageM": 0, "wellLitSafe": False, "stepFree": False},
    )

    assert math.isclose(py_s, 400.0, abs_tol=TIME_TOL_S)
    _assert_time_and_metrics_parity(pack_dir, js_res, py_s, closed_way_ids=[501])
    assert js_res["facility"]["id"] == "hosp-alt"


def test_parity_step_free_skips_steps_and_counts_avoided(tmp_path: Path) -> None:
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.520),  # 1 steps mid (120s)
        (73.852, 18.520),  # 2 hosp
        (73.851, 18.522),  # 3 step-free detour (300s)
    ]
    edges = [
        {"u": 0, "v": 1, "walk_s": 60.0, "flags": int(EdgeFlag.STEPS | EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 0.0, "osm_way_id": 601},
        {"u": 1, "v": 2, "walk_s": 60.0, "flags": int(EdgeFlag.STEPS | EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 0.0, "osm_way_id": 602},
        {"u": 0, "v": 3, "walk_s": 150.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 3.5, "osm_way_id": 603},
        {"u": 3, "v": 2, "walk_s": 150.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 4.0, "osm_way_id": 604},
    ]
    facs = [
        {"facility_id": "hosp-target", "name": "Target Hosp", "type": "hospital", "node_id": 2, "lon": 73.852, "lat": 18.520, "hand_m": 20.0},
    ]
    bundle, pack_dir, _ = _build_and_export(tmp_path, coords, edges, facs)

    py_s = _run_py_router(bundle, 0, [2], step_free=True)
    js_res = _run_js_router(
        pack_dir,
        {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "profile": "step_free", "closedWayIds": [], "stageM": 0},
    )

    assert math.isclose(py_s, 300.0, abs_tol=TIME_TOL_S)
    metrics = _assert_time_and_metrics_parity(pack_dir, js_res, py_s, step_free=True)
    assert metrics["steps"] == 0
    assert metrics["max_slope"] == 4.0
    assert js_res["profile"] == "step_free"
    assert js_res["stepsAvoided"] == 2


def test_parity_v12_bridge_underpass_slope_unknown_not_dropped(tmp_path: Path) -> None:
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.520),  # 1 bridge mid (false 25% DSM slope -> exported as null!)
        (73.852, 18.520),  # 2 hosp
        (73.851, 18.522),  # 3 regular steep street (12% DSM slope -> MUST be dropped!)
        (73.851, 18.518),  # 4 underpass mid (false -18% DSM slope -> exported as null!)
    ]
    edges = [
        # Regular steep street (100s total): MUST be dropped in step_free
        {"u": 0, "v": 3, "walk_s": 50.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 12.0, "osm_way_id": 801},
        {"u": 3, "v": 2, "walk_s": 50.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 12.0, "osm_way_id": 802},
        # River bridge with false 25% DSM slope (180s total): slope MUST export as null and NOT be dropped
        {"u": 0, "v": 1, "walk_s": 90.0, "flags": int(EdgeFlag.BRIDGE | EdgeFlag.RIVER_BRIDGE | EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 25.0, "osm_way_id": 803},
        {"u": 1, "v": 2, "walk_s": 90.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 2.0, "osm_way_id": 804},
        # Underpass with false -18% DSM slope (260s total): slope MUST export as null
        {"u": 0, "v": 4, "walk_s": 130.0, "flags": int(EdgeFlag.UNDERPASS | EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": -18.0, "osm_way_id": 805},
        {"u": 4, "v": 2, "walk_s": 130.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 806},
    ]
    facs = [
        {"facility_id": "hosp-v12", "name": "Bridge Hosp", "type": "hospital", "node_id": 2, "lon": 73.852, "lat": 18.520, "hand_m": 20.0},
    ]
    _bundle, pack_dir, manifest = _build_and_export(tmp_path, coords, edges, facs)

    assert manifest["bridge_underpass_slope_nulled_count"] == 4  # 2 directed edges each for bridge + underpass
    _, exported_edges = _load_pack_edges(pack_dir)
    si = {name: i for i, name in enumerate(manifest["edge_schema"])}
    for e in exported_edges:
        fl = int(e[si["compact_flags"]])
        if fl & (FLAG_BIT_UNDERPASS | FLAG_BIT_RIVER_BRIDGE | FLAG_BIT_DRY_FLYOVER):
            assert e[si["slope_pct"]] is None

    # Step-free route uses the bridge (180s) instead of dropping it, and reports slopeUnknownEdges=1
    js_res = _run_js_router(
        pack_dir,
        {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "stepFree": True, "closedWayIds": [], "stageM": 0},
    )
    metrics = _assert_time_and_metrics_parity(pack_dir, js_res, 180.0, step_free=True)
    assert js_res["slopeUnknownEdges"] == 1
    assert metrics["slope_unknown_count"] == 1
    assert metrics["max_slope"] == 2.0

    # Block the bridge -> underpass (260s) is also kept as unknown slope
    js_res2 = _run_js_router(
        pack_dir,
        {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "stepFree": True, "closedWayIds": [803], "stageM": 0},
    )
    metrics2 = _assert_time_and_metrics_parity(pack_dir, js_res2, 260.0, step_free=True, closed_way_ids=[803])
    assert js_res2["slopeUnknownEdges"] == 1
    assert metrics2["slope_unknown_count"] == 1


def test_phone_pack_preserves_osm_incline_on_bridge(tmp_path: Path) -> None:
    coords = [
        (73.850, 18.520),  # 0
        (73.851, 18.520),  # 1
    ]
    edges = [
        {"u": 0, "v": 1, "walk_s": 100.0, "flags": int(EdgeFlag.BRIDGE | EdgeFlag.RIVER_BRIDGE), "hand_m": 20.0, "slope_pct": 28.0, "osm_way_id": 901},
        {"u": 0, "v": 1, "walk_s": 120.0, "flags": int(EdgeFlag.UNDERPASS), "hand_m": 20.0, "slope_pct": -19.0, "osm_way_id": 902},
    ]
    facs = [
        {"facility_id": "hosp-inc", "name": "Inc Hosp", "type": "hospital", "node_id": 1, "lon": 73.851, "lat": 18.520, "hand_m": 20.0},
    ]
    # Provide explicit numeric OSM incline for way 901 (bridge) only -> 901 keeps 4.5%, 902 becomes None
    _bundle, pack_dir, manifest = _build_and_export(
        tmp_path,
        coords,
        edges,
        facs,
        osm_incline_by_way={901: 4.5},
    )
    assert manifest["osm_incline_override_count"] == 2  # both directions of way 901
    assert manifest["bridge_underpass_slope_nulled_count"] == 2  # both directions of way 902
    _, exported_edges = _load_pack_edges(pack_dir)
    si = {name: i for i, name in enumerate(manifest["edge_schema"])}
    map_raw = json.loads((pack_dir / manifest["files"]["edge_map_chunks"][0]["file"]).read_text(encoding="utf-8"))
    for e, (_eid, wid) in zip(exported_edges, map_raw["ids"]):
        if wid == 901:
            assert e[si["slope_pct"]] == 4.5
        elif wid == 902:
            assert e[si["slope_pct"]] is None


def test_parity_well_lit_safe_penalizes_unlit(tmp_path: Path) -> None:
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.520),  # 1 unlit (100s -> 350s)
        (73.851, 18.521),  # 2 unknown (160s -> 256s)
        (73.852, 18.520),  # 3 hosp
        (73.851, 18.519),  # 4 lit (240s -> 240s)
    ]
    edges = [
        {"u": 0, "v": 1, "walk_s": 50.0, "flags": int(EdgeFlag.UNLIT), "hand_m": 20.0, "osm_way_id": 701},
        {"u": 1, "v": 3, "walk_s": 50.0, "flags": int(EdgeFlag.UNLIT), "hand_m": 20.0, "osm_way_id": 702},
        {"u": 0, "v": 2, "walk_s": 80.0, "flags": 0, "hand_m": 20.0, "osm_way_id": 703},
        {"u": 2, "v": 3, "walk_s": 80.0, "flags": 0, "hand_m": 20.0, "osm_way_id": 704},
        {"u": 0, "v": 4, "walk_s": 120.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 705},
        {"u": 4, "v": 3, "walk_s": 120.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 706},
    ]
    facs = [
        {"facility_id": "hosp-lit", "name": "Lit Hosp", "type": "hospital", "node_id": 3, "lon": 73.852, "lat": 18.520, "hand_m": 20.0},
    ]
    bundle, pack_dir, _ = _build_and_export(tmp_path, coords, edges, facs)

    # Lit wins (240 < 256 < 350)
    py_s = _run_py_router(bundle, 0, [3], well_lit_safe=True)
    js_res = _run_js_router(
        pack_dir,
        {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "profile": "safety_proxy", "closedWayIds": [], "stageM": 0},
    )
    assert math.isclose(py_s, 240.0, abs_tol=TIME_TOL_S)
    metrics = _assert_time_and_metrics_parity(pack_dir, js_res, py_s, well_lit_safe=True)
    assert metrics["lit_pct"] == 100.0
    assert js_res["profile"] == "safety_proxy"

    # Block lit path (705): unknown (160 * 1.6 = 256) must beat unlit (100 * 3.5 = 350)
    py_s2 = _run_py_router(bundle, 0, [3], closed_way_ids=[705], well_lit_safe=True)
    js_res2 = _run_js_router(
        pack_dir,
        {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "closedWayIds": [705], "stageM": 0, "wellLitSafe": True, "stepFree": False},
    )
    assert math.isclose(py_s2, 256.0, abs_tol=TIME_TOL_S)
    metrics2 = _assert_time_and_metrics_parity(pack_dir, js_res2, py_s2, well_lit_safe=True, closed_way_ids=[705])
    assert metrics2["lit_pct"] == 0.0


def test_parity_equal_cost_tie_recomputes_on_js_node_path(tmp_path: Path) -> None:
    """M6 proof: equal-cost diamond never fails on heap tie order; metrics are evaluated on JS nodePath."""
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.521),  # 1 lit branch (200s)
        (73.851, 18.519),  # 2 unlit branch (200s)
        (73.852, 18.520),  # 3 hosp
    ]
    edges = [
        {"u": 0, "v": 1, "walk_s": 100.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 1301},
        {"u": 1, "v": 3, "walk_s": 100.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 1302},
        {"u": 0, "v": 2, "walk_s": 100.0, "flags": int(EdgeFlag.UNLIT), "hand_m": 20.0, "osm_way_id": 1303},
        {"u": 2, "v": 3, "walk_s": 100.0, "flags": int(EdgeFlag.UNLIT), "hand_m": 20.0, "osm_way_id": 1304},
    ]
    facs = [
        {"facility_id": "hosp-tie", "name": "Tie Hosp", "type": "hospital", "node_id": 3, "lon": 73.852, "lat": 18.520, "hand_m": 20.0},
    ]
    bundle, pack_dir, _ = _build_and_export(tmp_path, coords, edges, facs)

    py_s = _run_py_router(bundle, 0, [3])
    js_res = _run_js_router(
        pack_dir,
        {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "closedWayIds": [], "stageM": 0, "wellLitSafe": False, "stepFree": False},
    )
    assert math.isclose(py_s, 200.0, abs_tol=TIME_TOL_S)
    metrics = _assert_time_and_metrics_parity(pack_dir, js_res, py_s)
    assert metrics["lit_pct"] in (0.0, 100.0)


def test_parity_main_road_share_via_bus_corridor(tmp_path: Path) -> None:
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.520),  # 1 mid (on bus corridor -> MAIN_ROAD)
        (73.852, 18.520),  # 2 hosp (off bus corridor)
    ]
    edges = [
        {"u": 0, "v": 1, "walk_s": 100.0, "vehicle_s": 30.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 1401},
        {"u": 1, "v": 2, "walk_s": 100.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 1402},
    ]
    # Road edge_id 0 is walk(0->1) with osm_way_id=1401 -> marks way 1401 as bus-corridor MAIN_ROAD
    bus_pat = TransitPattern(
        route_pattern_id=1,
        stop_nodes=[0, 1],
        ride_times_s=[500.0],
        headway_s=600.0,
        is_metro=False,
        seg_road_edges=[[0]],
    )
    facs = [
        {"facility_id": "hosp-mr", "name": "MR Hosp", "type": "hospital", "node_id": 2, "lon": 73.852, "lat": 18.520, "hand_m": 20.0},
    ]
    bundle, pack_dir, manifest = _build_and_export(tmp_path, coords, edges, facs, transit_patterns=[bus_pat])
    assert manifest["main_road_proxy"] == "bus_corridor_way_id"
    assert manifest["main_road_edges_count"] > 0

    py_s = _run_py_router(bundle, 0, [2])
    js_res = _run_js_router(
        pack_dir,
        {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "closedWayIds": [], "stageM": 0},
    )
    metrics = _assert_time_and_metrics_parity(pack_dir, js_res, py_s)
    assert metrics["main_road_share"] == 0.5
    assert js_res["mainRoadShare"] == 0.5


def test_parity_cut_off_origin_returns_not_found(tmp_path: Path) -> None:
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.520),  # 1 bridge
        (73.852, 18.520),  # 2 hosp
    ]
    edges = [
        {"u": 0, "v": 1, "walk_s": 100.0, "flags": int(EdgeFlag.RIVER_BRIDGE | EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 999},
        {"u": 1, "v": 2, "walk_s": 100.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 998},
    ]
    facs = [
        {"facility_id": "hosp-island", "name": "Island Hosp", "type": "hospital", "node_id": 2, "lon": 73.852, "lat": 18.520, "hand_m": 20.0},
    ]
    bundle, pack_dir, _ = _build_and_export(tmp_path, coords, edges, facs)

    py_s = _run_py_router(bundle, 0, [2], closed_way_ids=[999])
    js_res = _run_js_router(
        pack_dir,
        {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "closedWayIds": [999], "stageM": 0, "wellLitSafe": False, "stepFree": False},
    )

    assert math.isinf(py_s)
    assert js_res["found"] is False
    assert js_res["timeS"] is None
    assert js_res["nodePath"] == []
    assert js_res["privacyNote"] == EXPECTED_PRIVACY_NOTE
    assert isinstance(js_res.get("reason"), str) and len(js_res["reason"]) > 0


def test_parity_vehicle_mode_open(tmp_path: Path) -> None:
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.520),  # 1 vehicle mid
        (73.852, 18.520),  # 2 hosp
    ]
    edges = [
        {"u": 0, "v": 2, "walk_s": 50.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 1101},
        {"u": 0, "v": 1, "walk_s": 600.0, "vehicle_s": 120.25, "flags": int(EdgeFlag.UNLIT | EdgeFlag.STEPS), "hand_m": 20.0, "osm_way_id": 1102},
        {"u": 1, "v": 2, "walk_s": 600.0, "vehicle_s": 180.50, "flags": int(EdgeFlag.UNLIT), "hand_m": 20.0, "osm_way_id": 1103},
    ]
    facs = [
        {"facility_id": "hosp-veh", "name": "Vehicle Hosp", "type": "hospital", "node_id": 2, "lon": 73.852, "lat": 18.520, "hand_m": 20.0},
    ]
    bundle, pack_dir, _ = _build_and_export(tmp_path, coords, edges, facs)

    py_veh_s = _run_py_router(bundle, 0, [2], mode_view=ModeView.VEHICLE, well_lit_safe=True, step_free=True)
    js_veh_res = _run_js_router(
        pack_dir,
        {
            "originLon": 73.850,
            "originLat": 18.520,
            "facilityType": "hospital",
            "travelMode": "vehicle",
            "closedWayIds": [],
            "stageM": 0,
            "wellLitSafe": True,
            "stepFree": True,
        },
    )
    assert math.isclose(py_veh_s, 300.75, abs_tol=TIME_TOL_S)
    _assert_time_and_metrics_parity(pack_dir, js_veh_res, py_veh_s, travel_mode="vehicle")
    assert js_veh_res["travel_mode"] == "vehicle"
    assert js_veh_res["facility"]["id"] == "hosp-veh"

    py_walk_s = _run_py_router(bundle, 0, [2], mode_view=ModeView.WALK_TRANSIT)
    js_walk_res = _run_js_router(
        pack_dir,
        {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "closedWayIds": [], "stageM": 0, "wellLitSafe": False, "stepFree": False},
    )
    assert math.isclose(py_walk_s, 50.0, abs_tol=TIME_TOL_S)
    _assert_time_and_metrics_parity(pack_dir, js_walk_res, py_walk_s)
    assert js_walk_res["travel_mode"] == "walk_transit"


def test_parity_vehicle_mode_blocked_bridge(tmp_path: Path) -> None:
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.520),  # 1 bridge mid (150s vehicle)
        (73.852, 18.520),  # 2 hosp
        (73.851, 18.522),  # 3 detour mid (420s vehicle)
    ]
    edges = [
        {"u": 0, "v": 1, "walk_s": 400.0, "vehicle_s": 80.0, "flags": int(EdgeFlag.RIVER_BRIDGE | EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 1201},
        {"u": 1, "v": 2, "walk_s": 400.0, "vehicle_s": 70.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 1202},
        {"u": 0, "v": 3, "walk_s": 900.0, "vehicle_s": 200.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 1203},
        {"u": 3, "v": 2, "walk_s": 900.0, "vehicle_s": 220.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 1204},
        {"u": 0, "v": 2, "walk_s": 60.0, "flags": int(EdgeFlag.RIVER_BRIDGE | EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 1205},
    ]
    facs = [
        {"facility_id": "hosp-bridge", "name": "Bridge Hosp", "type": "hospital", "node_id": 2, "lon": 73.852, "lat": 18.520, "hand_m": 20.0},
    ]
    bundle, pack_dir, _ = _build_and_export(tmp_path, coords, edges, facs)

    py_detour_s = _run_py_router(bundle, 0, [2], mode_view=ModeView.VEHICLE, closed_way_ids=[1201])
    js_detour_res = _run_js_router(
        pack_dir,
        {
            "originLon": 73.850,
            "originLat": 18.520,
            "facilityType": "hospital",
            "travelMode": "vehicle",
            "closedWayIds": [1201],
            "stageM": 0,
            "wellLitSafe": False,
            "stepFree": False,
        },
    )
    assert math.isclose(py_detour_s, 420.0, abs_tol=TIME_TOL_S)
    _assert_time_and_metrics_parity(pack_dir, js_detour_res, py_detour_s, travel_mode="vehicle", closed_way_ids=[1201])
    assert js_detour_res["travel_mode"] == "vehicle"

    py_cut_s = _run_py_router(bundle, 0, [2], mode_view=ModeView.VEHICLE, closed_way_ids=[1201, 1203])
    js_cut_res = _run_js_router(
        pack_dir,
        {
            "originLon": 73.850,
            "originLat": 18.520,
            "facilityType": "hospital",
            "travelMode": "vehicle",
            "closedWayIds": [1201, 1203],
            "stageM": 0,
            "wellLitSafe": False,
            "stepFree": False,
        },
    )
    assert math.isinf(py_cut_s)
    assert js_cut_res["found"] is False
    assert js_cut_res["travel_mode"] == "vehicle"
    assert isinstance(js_cut_res.get("reason"), str) and len(js_cut_res["reason"]) > 0


@pytest.mark.skipif(not (PUNE_PACK_DIR / "manifest.json").is_file(), reason="Pune phone pack not exported")
def test_pune_phone_pack_manifest_chunks_and_v12_slope_invariant() -> None:
    manifest = json.loads((PUNE_PACK_DIR / "manifest.json").read_text(encoding="utf-8"))
    files = [
        manifest["files"]["nodes"],
        manifest["files"]["facilities"],
        *manifest["files"]["edge_chunks"],
        *manifest["files"]["edge_map_chunks"],
    ]
    if "bus_seg_map" in manifest["files"]:
        files.append(manifest["files"]["bus_seg_map"])
    assert "route_meta" in manifest["files"]
    files.append(manifest["files"]["route_meta"])

    for entry in files:
        fp = PUNE_PACK_DIR / entry["file"]
        raw = fp.read_bytes()
        assert len(raw) == entry["bytes"]
        assert len(raw) < 25 * 1024 * 1024
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]

    route_meta = json.loads(gzip.decompress((PUNE_PACK_DIR / manifest["files"]["route_meta"]["file"]).read_bytes()))
    assert len(route_meta) == 647
    for k, v in route_meta.items():
        assert k.isdigit()
        assert v["mode"] in ("bus", "metro")
        assert v["label_source"] in ("gtfs", "pattern_id")
        assert isinstance(v["label"], str) and len(v["label"]) > 0
    metro_entries = [v for v in route_meta.values() if v["mode"] == "metro"]
    assert len(metro_entries) == 6
    assert all(v["label_source"] == "gtfs" for v in metro_entries)

    si = {name: i for i, name in enumerate(manifest["edge_schema"])}
    assert "route_pattern_id" in si
    bu_mask = FLAG_BIT_UNDERPASS | FLAG_BIT_RIVER_BRIDGE | FLAG_BIT_DRY_FLYOVER
    bu_total = 0
    bu_nonnull = 0
    reg_nonnull = 0
    for ec in manifest["files"]["edge_chunks"]:
        data = json.loads(gzip.decompress((PUNE_PACK_DIR / ec["file"]).read_bytes()))
        for e in data["edges"]:
            if int(e[si["compact_flags"]]) & bu_mask:
                bu_total += 1
                if e[si["slope_pct"]] is not None:
                    bu_nonnull += 1
            elif e[si["slope_pct"]] is not None:
                reg_nonnull += 1

    assert bu_total > 0
    assert bu_nonnull == 0
    assert reg_nonnull > 0

    # Smoke-test worker_router.js end-to-end on real Pune pack (fastest + step_free + safety_proxy)
    origin = {"originLon": 73.8567, "originLat": 18.5204, "facilityType": "hospital", "closedWayIds": [], "stageM": 0}
    res_fast = _run_js_router(PUNE_PACK_DIR, {**origin, "profile": "fastest"})
    res_step = _run_js_router(PUNE_PACK_DIR, {**origin, "profile": "step_free"})
    res_safe = _run_js_router(PUNE_PACK_DIR, {**origin, "profile": "safety_proxy"})
    for r in (res_fast, res_step, res_safe):
        assert r["found"] is True
        assert r["privacyNote"] == EXPECTED_PRIVACY_NOTE
        assert len(r["nodePath"]) >= 2
        assert isinstance(r["legs"], list) and len(r["legs"]) >= 1
        assert math.isclose(sum(float(l["timeS"]) for l in r["legs"]), r["timeS"], abs_tol=TIME_TOL_S)
        assert sum(int(l["edgeCount"]) for l in r["legs"]) == len(r["nodePath"]) - 1
        assert r["mainRoadShare"] is None or (0.0 <= r["mainRoadShare"] <= 1.0)
    assert res_step["timeS"] >= res_fast["timeS"] - TIME_TOL_S
    assert res_safe["timeS"] >= res_fast["timeS"] - TIME_TOL_S


def test_parity_legs_collapse_walk_bus_transfer_metro_walk() -> None:
    """Verify exact leg collapsing: walk -> bus -> transfer -> metro -> walk and distinct bus IDs."""
    node = shutil.which("node")
    assert node is not None
    script = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[1], 'utf8');
const sandbox = {
  Int32Array, Uint8Array, Float32Array, Float64Array,
  Set, Map, Math, Number, Boolean, Infinity, NaN, Error, JSON,
  module: { exports: {} },
};
sandbox.globalThis = sandbox;
vm.runInNewContext(code, sandbox, { filename: process.argv[1] });
const router = sandbox.AnvexaWorkerRouter;
const edgeSchema = [
  'u', 'v', 'walk_s_or_neg1', 'transit_s_or_neg1', 'vehicle_s_or_neg1',
  'layer', 'compact_flags', 'hand_m', 'slope_pct', 'route_pattern_id'
];
// Nodes: 0 -> 1 -> 2 (walk, walk) -> 3 -> 4 (bus #10 x2) -> 5 (transfer) -> 6 (metro #641) -> 7 (walk)
const edges = [
  [0, 1, 30.25, -1, -1, 0, 1, 20.0, 2.0, -1],     // walk with STEPS
  [1, 2, 45.50, -1, -1, 0, 16, 20.0, null, -1],   // walk with unknown bridge slope
  [2, 3, -1, 120.25, -1, 2, 0, 20.0, null, 10],   // bus #10
  [3, 4, -1, 90.50, -1, 2, 0, 20.0, null, 10],    // bus #10 (collapses with prev!)
  [4, 5, 60.00, -1, -1, 6, 0, 20.0, null, -1],    // transfer (unknown slope)
  [5, 6, -1, 180.75, -1, 3, 0, 20.0, null, 641],  // metro #641
  [6, 7, 50.00, -1, -1, 0, 2, 20.0, 1.5, -1],     // walk
];
const manifest = { version: 'test', edges_count: edges.length, edge_schema: edgeSchema, total_mb: 0.01 };
const nodes = { n: 8, lon: [0,1,2,3,4,5,6,7].map(i => 73.85 + i * 0.001), lat: Array(8).fill(18.52) };
const facilities = [{ id: 'hosp-leg', name: 'Leg Hosp', type: 'hospital', n: 7, lon: 73.857, lat: 18.52, hand_m: 20.0 }];
const routeMeta = {
  '10': { label: 'Bus 101', mode: 'bus', label_source: 'gtfs' },
  '641': { label: 'Metro Aqua Line', mode: 'metro', label_source: 'gtfs' },
};
const gWithMeta = router.buildGraphFromParsed({
  cityId: 't', manifest, nodes, facilities,
  edgeChunks: [{ edges }], mapChunks: [{ ids: edges.map((_, i) => [i, 100 + i]) }],
  busSegMap: null, routeMeta,
});
const resWithMeta = router.routeGraph(gWithMeta, { startNode: 0, facilityType: 'hospital' });

const gNoMeta = router.buildGraphFromParsed({
  cityId: 't', manifest, nodes, facilities,
  edgeChunks: [{ edges }], mapChunks: [{ ids: edges.map((_, i) => [i, 100 + i]) }],
  busSegMap: null, routeMeta: null,
});
const resNoMeta = router.routeGraph(gNoMeta, { startNode: 0, facilityType: 'hospital' });

// Also verify two consecutive BUS_RIDE edges with DIFFERENT route_pattern_id do NOT merge.
const edges2 = [
  [0, 1, -1, 60.0, -1, 2, 0, 20.0, null, 10],
  [1, 2, -1, 70.0, -1, 2, 0, 20.0, null, 11],
];
const gSplit = router.buildGraphFromParsed({
  cityId: 't',
  manifest: { version: 't2', edges_count: 2, edge_schema: edgeSchema, total_mb: 0.01 },
  nodes: { n: 3, lon: [73.85, 73.851, 73.852], lat: [18.52, 18.52, 18.52] },
  facilities: [{ id: 'hosp-s', name: 'S', type: 'hospital', n: 2, lon: 73.852, lat: 18.52, hand_m: 20.0 }],
  edgeChunks: [{ edges: edges2 }], mapChunks: [{ ids: [[0, 1], [1, 2]] }],
  busSegMap: null, routeMeta: null,
});
const resSplit = router.routeGraph(gSplit, { startNode: 0, facilityType: 'hospital' });

process.stdout.write(JSON.stringify({ resWithMeta, resNoMeta, resSplit }));
"""
    proc = subprocess.run([node, "-e", script, str(WORKER_JS)], capture_output=True, text=True, check=False, timeout=15)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)

    res = out["resWithMeta"]
    assert res["found"] is True
    legs = res["legs"]
    assert [l["mode"] for l in legs] == ["walk", "bus", "transfer", "metro", "walk"]
    assert [l["edgeCount"] for l in legs] == [2, 2, 1, 1, 1]
    assert [l["routePatternId"] for l in legs] == [None, 10, None, 641, None]
    assert [l["routeLabel"] for l in legs] == [None, "Bus 101", None, "Metro Aqua Line", None]
    assert [l["slopeUnknownEdges"] for l in legs] == [1, 0, 1, 0, 0]
    assert [l["stepsCount"] for l in legs] == [1, 0, 0, 0, 0]
    expected_times = [75.75, 210.75, 60.0, 180.75, 50.0]
    for l, exp in zip(legs, expected_times):
        assert math.isclose(l["timeS"], exp, abs_tol=TIME_TOL_S)
    assert math.isclose(sum(l["timeS"] for l in legs), res["timeS"], abs_tol=TIME_TOL_S)
    assert math.isclose(res["timeS"], sum(expected_times), abs_tol=TIME_TOL_S)

    res_fb = out["resNoMeta"]
    assert [l["routeLabel"] for l in res_fb["legs"]] == [None, "Bus #10", None, "Metro #641", None]
    assert math.isclose(sum(l["timeS"] for l in res_fb["legs"]), res_fb["timeS"], abs_tol=TIME_TOL_S)

    res_split = out["resSplit"]
    assert [l["mode"] for l in res_split["legs"]] == ["bus", "bus"]
    assert [l["routePatternId"] for l in res_split["legs"]] == [10, 11]
    assert [l["routeLabel"] for l in res_split["legs"]] == ["Bus #10", "Bus #11"]


def test_parity_multimodal_route_meta_and_missing_file_fallback(tmp_path: Path) -> None:
    """End-to-end multimodal pack export + worker fallback when route_meta.json.gz is absent."""
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.520),  # 1 bus board
        (73.852, 18.520),  # 2 bus alight / metro board
        (73.853, 18.520),  # 3 metro alight
        (73.854, 18.520),  # 4 hospital
    ]
    edges = [
        {"u": 0, "v": 1, "walk_s": 40.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 2001},
        {"u": 1, "v": 2, "walk_s": 900.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 2002},
        {"u": 2, "v": 3, "walk_s": 900.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 2003},
        {"u": 3, "v": 4, "walk_s": 35.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 2004},
    ]
    bus_pat = TransitPattern(
        route_pattern_id=7,
        stop_nodes=[1, 2],
        ride_times_s=[120.0],
        headway_s=120.0,
        is_metro=False,
    )
    metro_pat = TransitPattern(
        route_pattern_id=42,
        stop_nodes=[2, 3],
        ride_times_s=[100.0],
        headway_s=60.0,
        is_metro=True,
    )
    facs = [
        {"facility_id": "hosp-mm", "name": "MM Hosp", "type": "hospital", "node_id": 4, "lon": 73.854, "lat": 18.520, "hand_m": 20.0},
    ]
    bundle, pack_dir, manifest = _build_and_export(
        tmp_path, coords, edges, facs, transit_patterns=[bus_pat, metro_pat]
    )
    assert "route_meta" in manifest["files"]
    rm_path = pack_dir / manifest["files"]["route_meta"]["file"]
    rm = json.loads(rm_path.read_text(encoding="utf-8"))
    assert rm["7"] == {"label": "Bus #7", "mode": "bus", "label_source": "pattern_id"}
    assert rm["42"] == {"label": "Metro #42", "mode": "metro", "label_source": "pattern_id"}

    py_s = _run_py_router(bundle, 0, [4])
    req = {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "closedWayIds": [], "stageM": 0}
    js_res = _run_js_router(pack_dir, req)
    _assert_time_and_metrics_parity(pack_dir, js_res, py_s)
    assert [l["mode"] for l in js_res["legs"]] == ["walk", "bus", "metro", "walk"]
    assert [l["routeLabel"] for l in js_res["legs"]] == [None, "Bus #7", "Metro #42", None]

    # Simulate an older phone pack without route_meta.json.gz -> must load & fall back cleanly
    rm_path.unlink()
    manifest_old = dict(manifest)
    manifest_old["files"] = {k: v for k, v in manifest["files"].items() if k != "route_meta"}
    (pack_dir / "manifest.json").write_text(json.dumps(manifest_old), encoding="utf-8")

    js_old = _run_js_router(pack_dir, req)
    _assert_time_and_metrics_parity(pack_dir, js_old, py_s)
    assert [l["mode"] for l in js_old["legs"]] == ["walk", "bus", "metro", "walk"]
    assert [l["routeLabel"] for l in js_old["legs"]] == [None, "Bus #7", "Metro #42", None]


def test_rider_profiles_offline_woman_senior_pregnant_child_wheelchair(tmp_path: Path) -> None:
    """All 6 rider icons route offline over one pack with honest slope/stairs/main-road rules."""
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.520),  # 1 stairs path -> hospital (fastest, 100s)
        (73.851, 18.521),  # 2 7% slope path -> hospital (200s, ok for fastest/child-no-6% wait: >6%!)
        (73.851, 18.522),  # 3 5.5% slope path -> hospital (300s, ok for child<=6%, blocked for senior/wheelchair<=5%!)
        (73.851, 18.523),  # 4 4.5% slope path -> hospital (400s, ok for senior/wheelchair<=5%, blocked for pregnant<=4%!)
        (73.851, 18.524),  # 5 2% slope, unlit non-main -> hospital (500s, ok for pregnant<=4%)
        (73.851, 18.525),  # 6 2% slope, main road + lit -> hospital (600s, preferred by woman!)
        (73.852, 18.520),  # 7 hospital
    ]
    edges = [
        # Stairs (fastest = 100s)
        {"u": 0, "v": 1, "walk_s": 50.0, "flags": int(EdgeFlag.STEPS | EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 3001},
        {"u": 1, "v": 7, "walk_s": 50.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 3002},
        # 7.0% slope (no stairs, 200s)
        {"u": 0, "v": 2, "walk_s": 100.0, "flags": int(EdgeFlag.UNLIT), "hand_m": 20.0, "slope_pct": 7.0, "osm_way_id": 3003},
        {"u": 2, "v": 7, "walk_s": 100.0, "flags": int(EdgeFlag.UNLIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 3004},
        # 5.5% slope (300s) — ok for child (<=6%), blocked for senior/wheelchair (<=5%)
        {"u": 0, "v": 3, "walk_s": 150.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 5.5, "osm_way_id": 3005},
        {"u": 3, "v": 7, "walk_s": 150.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 3006},
        # 4.5% slope (400s) — ok for senior/wheelchair (<=5%), blocked for pregnant (<=4%)
        {"u": 0, "v": 4, "walk_s": 200.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 4.5, "osm_way_id": 3007},
        {"u": 4, "v": 7, "walk_s": 200.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 3008},
        # 2.0% slope, unlit alley (500s) — ok for pregnant (<=4%), expensive for woman
        {"u": 0, "v": 5, "walk_s": 250.0, "flags": int(EdgeFlag.UNLIT), "hand_m": 20.0, "slope_pct": 2.0, "osm_way_id": 3009},
        {"u": 5, "v": 7, "walk_s": 250.0, "flags": int(EdgeFlag.UNLIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 3010},
        # 2.0% slope, lit main road (550s, bus-served way -> MAIN_ROAD bit? Use bus corridor or check woman vs unlit)
        {"u": 0, "v": 6, "walk_s": 275.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 2.0, "osm_way_id": 3011},
        {"u": 6, "v": 7, "walk_s": 275.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 3012},
    ]
    # Add an unlit short-cut from 0->7 (walk_s=180) so woman profile must avoid it in favor of lit 6
    edges.append({"u": 0, "v": 7, "walk_s": 180.0, "flags": int(EdgeFlag.UNLIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 3013})
    facs = [{"facility_id": "hosp-rp", "name": "RP Hosp", "type": "hospital", "node_id": 7, "lon": 73.852, "lat": 18.520, "hand_m": 20.0}]
    # Check slope/stairs hierarchy cleanly first (0->7 unlit shortcut tested separately below)
    edges_slope = [e for e in edges]
    edges_slope[-1] = {"u": 0, "v": 7, "walk_s": 520.0, "flags": int(EdgeFlag.UNLIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 3013}
    # Give node 1 an explicit unlit tag? Keep 0->1->7 as stairs+lit (100s) for fastest check.
    _, pack_dir, _ = _build_and_export(tmp_path / "slope", coords, edges_slope, facs)

    base = {"originLon": 73.850, "originLat": 18.520, "facilityType": "hospital", "closedWayIds": [], "stageM": 0}
    r_fast = _run_js_router(pack_dir, {**base, "profile": "fastest"})
    r_child = _run_js_router(pack_dir, {**base, "profile": "child"})
    r_senior = _run_js_router(pack_dir, {**base, "profile": "senior"})
    r_wheel = _run_js_router(pack_dir, {**base, "profile": "wheelchair"})
    r_preg = _run_js_router(pack_dir, {**base, "profile": "pregnant"})

    assert r_fast["nodePath"] == [0, 1, 7]
    assert r_child["nodePath"] == [0, 3, 7]
    assert r_senior["nodePath"] == [0, 4, 7]
    assert r_wheel["nodePath"] == [0, 4, 7]
    assert r_preg["nodePath"] == [0, 5, 7]  # strictly avoided stairs, 7%, 5.5%, and 4.5%
    assert r_senior["profile"] == "senior"
    assert r_preg["profile"] == "pregnant"
    assert r_child["profile"] == "child"
    assert r_wheel["profile"] == "wheelchair"

    # Dedicated woman-safety test: avoids shorter unlit alley (180s) in favor of lit path (550s < 180*4=720s)
    w_coords = [(73.850, 18.520), (73.851, 18.521), (73.852, 18.520)]
    w_edges = [
        {"u": 0, "v": 2, "walk_s": 180.0, "flags": int(EdgeFlag.UNLIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 3101},
        {"u": 0, "v": 1, "walk_s": 275.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 3102},
        {"u": 1, "v": 2, "walk_s": 275.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "slope_pct": 1.0, "osm_way_id": 3103},
    ]
    w_facs = [{"facility_id": "hosp-w", "name": "W Hosp", "type": "hospital", "node_id": 2, "lon": 73.852, "lat": 18.520, "hand_m": 20.0}]
    _, w_pack_dir, _ = _build_and_export(tmp_path / "woman", w_coords, w_edges, w_facs)
    r_w_fast = _run_js_router(w_pack_dir, {**base, "profile": "fastest"})
    r_woman = _run_js_router(w_pack_dir, {**base, "profile": "woman"})
    assert r_w_fast["nodePath"] == [0, 2]
    assert r_woman["nodePath"] == [0, 1, 2]
    assert r_woman["profile"] == "woman"


def test_offline_crowding_and_local_reports_reroute(tmp_path: Path) -> None:
    """crowdingByPattern reroutes pregnant/child off red-crowded bus; localDarkWayIds reroutes woman."""
    coords = [
        (73.850, 18.520),  # 0 origin
        (73.851, 18.520),  # 1 hub
        (73.852, 18.520),  # 2 hospital
    ]
    edges = [
        {"u": 0, "v": 1, "walk_s": 20.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 4001},
        {"u": 1, "v": 2, "walk_s": 900.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 4002},
    ]
    bus_packed = TransitPattern(route_pattern_id=10, stop_nodes=[1, 2], ride_times_s=[100.0], headway_s=60.0, is_metro=False)
    bus_calm = TransitPattern(route_pattern_id=20, stop_nodes=[1, 2], ride_times_s=[180.0], headway_s=60.0, is_metro=False)
    facs = [{"facility_id": "hosp-cr", "name": "CR Hosp", "type": "hospital", "node_id": 2, "lon": 73.852, "lat": 18.520, "hand_m": 20.0}]
    _, pack_dir, _ = _build_and_export(tmp_path, coords, edges, facs, transit_patterns=[bus_packed, bus_calm])

    base = {
        "originLon": 73.850,
        "originLat": 18.520,
        "facilityType": "hospital",
        "closedWayIds": [],
        "stageM": 0,
        "crowdingByPattern": {"10": "red", "20": "green"},
    }
    r_fast = _run_js_router(pack_dir, {**base, "profile": "fastest"})
    r_preg = _run_js_router(pack_dir, {**base, "profile": "pregnant"})
    r_child = _run_js_router(pack_dir, {**base, "profile": "child"})

    assert [l["routePatternId"] for l in r_fast["legs"] if l["mode"] == "bus"] == [10]
    assert [l["crowding"] for l in r_fast["legs"] if l["mode"] == "bus"] == ["red"]
    assert [l["routePatternId"] for l in r_preg["legs"] if l["mode"] == "bus"] == [20]
    assert [l["crowding"] for l in r_preg["legs"] if l["mode"] == "bus"] == ["green"]
    assert [l["routePatternId"] for l in r_child["legs"] if l["mode"] == "bus"] == [20]

    # Verify per-leg coords continuity matches overall path
    for leg in r_fast["legs"]:
        assert isinstance(leg.get("coords"), list) and len(leg["coords"]) >= 2
    assert r_fast["legs"][0]["coords"][0] == r_fast["path"][0]
    assert r_fast["legs"][-1]["coords"][-1] == r_fast["path"][-1]

    # Verify localDarkWayIds reroutes woman off flagged road onto walk+bus alternative
    r_dark = _run_js_router(
        pack_dir,
        {**base, "profile": "woman", "localDarkWayIds": [4001]},
    )
    assert r_dark["found"] is True
    assert r_dark["timeS"] > r_fast["timeS"]


def test_build_legs_includes_coords_and_crowding(tmp_path: Path) -> None:
    """Every leg returns contiguous coords and optional crowding level for map leg styling."""
    coords = [
        (73.850, 18.520),
        (73.851, 18.520),
        (73.852, 18.520),
        (73.853, 18.520),
    ]
    edges = [
        {"u": 0, "v": 1, "walk_s": 30.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 5001},
        {"u": 1, "v": 2, "walk_s": 900.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 5002},
        {"u": 2, "v": 3, "walk_s": 25.0, "flags": int(EdgeFlag.LIT), "hand_m": 20.0, "osm_way_id": 5003},
    ]
    metro = TransitPattern(route_pattern_id=99, stop_nodes=[1, 2], ride_times_s=[80.0], headway_s=60.0, is_metro=True)
    facs = [{"facility_id": "hosp-lg", "name": "LG Hosp", "type": "hospital", "node_id": 3, "lon": 73.853, "lat": 18.520, "hand_m": 20.0}]
    _, pack_dir, _ = _build_and_export(tmp_path, coords, edges, facs, transit_patterns=[metro])

    res = _run_js_router(
        pack_dir,
        {
            "originLon": 73.850,
            "originLat": 18.520,
            "facilityType": "hospital",
            "closedWayIds": [],
            "stageM": 0,
            "profile": "fastest",
            "crowdingByPattern": {"99": "amber"},
        },
    )
    legs = res["legs"]
    assert [l["mode"] for l in legs] == ["walk", "metro", "walk"]
    assert legs[1]["crowding"] == "amber"
    for i in range(len(legs) - 1):
        assert legs[i]["coords"][-1] == legs[i + 1]["coords"][0]
    assert legs[0]["coords"][0] == res["path"][0]
    assert legs[-1]["coords"][-1] == res["path"][-1]


