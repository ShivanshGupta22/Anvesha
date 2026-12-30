"""W0-4 Baseline Profiling Script for Anvexa (/evaluate and /recover on full Pune).

Runs in-process using FastAPI TestClient AND direct loader.evaluate_live /
loader.recover_live calls so we capture:
  1. Uninstrumented warm latency stats (median, p95, min, max, mean) across >=10 reps.
  2. Exact HTTP JSON response payload sizes (bytes, gzip bytes, per-key breakdown,
     and /base GeoJSON polygon breakdown).
  3. Exact time split inside /evaluate (mask_ms, passes_ms by mode view, kpi_ms,
     serialize_ms, plus propagate_bus_closures sub-breakdown) and inside /recover.
  4. Top 15 hotspots by cumulative time from stdlib cProfile (or pyinstrument if installed).

Read-only: does NOT modify src/, config/, frontend/, or data/presets/.
"""

from __future__ import annotations

import argparse
import cProfile
import gzip
import importlib.util
import io
import json
import math
import pstats
import statistics
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "backend" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import anyio
import numpy as np
import scipy.sparse.csgraph as csgraph

try:
    from fastapi.testclient import TestClient as _FastAPITestClient  # type: ignore[import-not-found]
except RuntimeError:
    _FastAPITestClient = None


class _ASGIResponse:
    def __init__(self, status_code: int, headers: dict[str, str], content: bytes) -> None:
        self.status_code = status_code
        self.headers = headers
        self.content = content

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


class _InProcessASGIClient:
    """In-process FastAPI ASGI driver (same pattern as tests/test_api_live.py).

    Used when starlette.testclient cannot import optional httpx2 offline.
    Exercises full FastAPI routing, request validation, response_model validation,
    and JSONResponse UTF-8 serialization without socket overhead.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    def _request(self, method: str, url: str, json_body: Any = None, headers: dict[str, str] | None = None) -> _ASGIResponse:
        parsed = urlsplit(url)
        hdrs = {k.lower(): v for k, v in (headers or {}).items()}
        body = b""
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            hdrs.setdefault("content-type", "application/json")
            hdrs.setdefault("content-length", str(len(body)))
        raw_headers = [(k.encode("latin-1"), v.encode("latin-1")) for k, v in hdrs.items()]
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": parsed.path,
            "raw_path": parsed.path.encode("latin-1"),
            "query_string": parsed.query.encode("latin-1"),
            "headers": raw_headers,
            "client": ("127.0.0.1", 0),
            "server": ("testserver", 80),
        }
        status_holder = {"status": 500}
        resp_headers: dict[str, str] = {}
        chunks: list[bytes] = []
        sent = {"done": False}

        async def receive() -> dict[str, Any]:
            if not sent["done"]:
                sent["done"] = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                status_holder["status"] = int(msg["status"])
                for k, v in msg.get("headers", ()):
                    resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
            elif msg["type"] == "http.response.body":
                part = msg.get("body", b"")
                if part:
                    chunks.append(part)

        async def run() -> None:
            await self.app(scope, receive, send)

        anyio.run(run)
        return _ASGIResponse(status_holder["status"], resp_headers, b"".join(chunks))

    def get(self, url: str, headers: dict[str, str] | None = None) -> _ASGIResponse:
        return self._request("GET", url, headers=headers)

    def post(self, url: str, json: Any = None, headers: dict[str, str] | None = None) -> _ASGIResponse:
        return self._request("POST", url, json_body=json, headers=headers)

import anvexa.api.loader as loader
import anvexa.api.main as api_main
import anvexa.api.schemas as schemas
import anvexa.graph.csr_engine as csr_engine
import anvexa.graph.router as router
from anvexa.config import load_assumptions, load_city_profile
from anvexa.graph.multimodal import ModeView


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "min_ms": round(min(values), 3),
        "median_ms": round(statistics.median(values), 3),
        "mean_ms": round(statistics.fmean(values), 3),
        "p95_ms": round(_percentile(values, 95.0), 3),
        "max_ms": round(max(values), 3),
    }


def _json_bytes(obj: Any) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _payload_breakdown(raw_bytes: bytes, parsed: dict[str, Any]) -> dict[str, Any]:
    key_sizes: list[dict[str, Any]] = []
    total = len(raw_bytes)
    for k, v in parsed.items():
        kb = _json_bytes({k: v}) - 2  # approximate contribution excluding outer braces
        extra: dict[str, Any] = {}
        if isinstance(v, list):
            extra["count"] = len(v)
        key_sizes.append(
            {
                "key": k,
                "bytes": kb,
                "pct": round(kb / max(1, total) * 100.0, 2),
                **extra,
            }
        )
    key_sizes.sort(key=lambda r: -r["bytes"])
    return {
        "total_bytes": total,
        "gzip_bytes": len(gzip.compress(raw_bytes, compresslevel=6)),
        "keys": key_sizes,
    }


def _top_cprofile_rows(prof: cProfile.Profile, top_n: int = 15, sort_key: pstats.SortKey = pstats.SortKey.CUMULATIVE) -> list[dict[str, Any]]:
    ps = pstats.Stats(prof)
    ps.sort_stats(sort_key)
    # Use private dict ordered via fcn_list after sort_stats
    rows: list[dict[str, Any]] = []
    for func in ps.fcn_list[:top_n]:
        cc, nc, tt, ct, _callers = ps.stats[func]
        filename, lineno, name = func
        try:
            rel = str(Path(filename).resolve().relative_to(REPO_ROOT)).replace("\\", "/")
        except Exception:
            rel = filename.replace("\\", "/")
        rows.append(
            {
                "ncalls": f"{nc}" if cc == nc else f"{nc}/{cc}",
                "tottime_ms": round(tt * 1000.0, 3),
                "cumtime_ms": round(ct * 1000.0, 3),
                "percall_cum_ms": round((ct / nc) * 1000.0, 3) if nc else 0.0,
                "location": f"{rel}:{lineno}({name})",
            }
        )
    return rows


def _format_pstats_text(prof: cProfile.Profile, top_n: int = 15, sort_key: pstats.SortKey = pstats.SortKey.CUMULATIVE) -> str:
    buf = io.StringIO()
    ps = pstats.Stats(prof, stream=buf)
    ps.strip_dirs().sort_stats(sort_key).print_stats(top_n)
    return buf.getvalue()


@contextmanager
def _instrument_evaluate(timings: dict[str, float]):
    """Non-invasively time sub-phases of evaluate_live via temporary monkey-patches."""
    orig_resolve = loader._resolve_manual_edges
    orig_mask = loader.build_flood_closure_mask
    orig_metro = loader._disable_closed_underground_metro_edges
    orig_build_vw = loader.build_view_weights
    orig_route = loader.route_reverse_multisource
    orig_kpis = loader.compute_kpis
    orig_iso = loader._count_isolated_neighbourhoods
    orig_wt_only = loader._route_walk_transit_only
    orig_prop_loader = loader.propagate_bus_closures
    orig_prop_csr = csr_engine.propagate_bus_closures

    state = {"in_extra_wt": False, "last_view": "UNKNOWN"}

    def wrap_resolve(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_resolve(*args, **kwargs)
        timings["mask_resolve_manual_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    def wrap_mask(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_mask(*args, **kwargs)
        timings["mask_flood_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    def wrap_metro(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_metro(*args, **kwargs)
        timings["mask_metro_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    def wrap_prop(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_prop_csr(*args, **kwargs)
        dt = (time.perf_counter() - t0) * 1000.0
        timings["propagate_bus_closures_ms"] += dt
        if state["in_extra_wt"]:
            timings["propagate_extra_wt_ms"] += dt
        else:
            timings[f"propagate_{state['last_view']}_ms"] += dt
        return out

    def wrap_build_vw(*args: Any, **kwargs: Any) -> Any:
        view = args[1] if len(args) > 1 else kwargs.get("view")
        vname = ModeView(view).name if view is not None else "UNKNOWN"
        state["last_view"] = vname
        t0 = time.perf_counter()
        out = orig_build_vw(*args, **kwargs)
        dt = (time.perf_counter() - t0) * 1000.0
        if state["in_extra_wt"]:
            timings["pass_EXTRA_WALK_TRANSIT_build_ms"] += dt
        else:
            timings[f"pass_{vname}_build_ms"] += dt
        return out

    def wrap_route(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_route(*args, **kwargs)
        dt = (time.perf_counter() - t0) * 1000.0
        if state["in_extra_wt"]:
            timings["pass_EXTRA_WALK_TRANSIT_dijkstra_ms"] += dt
        else:
            timings[f"pass_{state['last_view']}_dijkstra_ms"] += dt
        return out

    def wrap_wt_only(*args: Any, **kwargs: Any) -> Any:
        prev = state["in_extra_wt"]
        state["in_extra_wt"] = True
        try:
            return orig_wt_only(*args, **kwargs)
        finally:
            state["in_extra_wt"] = prev

    def wrap_kpis(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_kpis(*args, **kwargs)
        dt = (time.perf_counter() - t0) * 1000.0
        if state["in_extra_wt"]:
            timings["kpi_extra_wt_ms"] += dt
        else:
            timings["kpi_core_ms"] += dt
        return out

    def wrap_iso(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_iso(*args, **kwargs)
        timings["kpi_isolated_components_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    loader._resolve_manual_edges = wrap_resolve
    loader.build_flood_closure_mask = wrap_mask
    loader._disable_closed_underground_metro_edges = wrap_metro
    loader.build_view_weights = wrap_build_vw
    loader.route_reverse_multisource = wrap_route
    loader.compute_kpis = wrap_kpis
    loader._count_isolated_neighbourhoods = wrap_iso
    loader._route_walk_transit_only = wrap_wt_only
    loader.propagate_bus_closures = wrap_prop
    csr_engine.propagate_bus_closures = wrap_prop
    try:
        yield
    finally:
        loader._resolve_manual_edges = orig_resolve
        loader.build_flood_closure_mask = orig_mask
        loader._disable_closed_underground_metro_edges = orig_metro
        loader.build_view_weights = orig_build_vw
        loader.route_reverse_multisource = orig_route
        loader.compute_kpis = orig_kpis
        loader._count_isolated_neighbourhoods = orig_iso
        loader._route_walk_transit_only = orig_wt_only
        loader.propagate_bus_closures = orig_prop_loader
        csr_engine.propagate_bus_closures = orig_prop_csr


@contextmanager
def _instrument_recover(timings: dict[str, float]):
    """Non-invasively time sub-phases of recover_live via temporary monkey-patches."""
    orig_eval_arrays = loader._evaluate_arrays
    orig_build_vw = loader.build_view_weights
    orig_route = loader.route_reverse_multisource
    orig_prop_loader = loader.propagate_bus_closures
    orig_prop_csr = csr_engine.propagate_bus_closures
    orig_short_turns = loader.compute_bus_short_turn_extensions
    orig_dijkstra = csgraph.dijkstra
    orig_cov = loader.build_coverage_matrix
    orig_plan_b = loader.plan_b_heuristic
    orig_plan_c = loader.plan_c_celf
    orig_shuttles = loader._shuttles_from_plan

    state = {"phase": "init", "route_calls": 0}

    def wrap_eval_arrays(*args: Any, **kwargs: Any) -> Any:
        state["phase"] = "evaluate_arrays"
        t0 = time.perf_counter()
        out = orig_eval_arrays(*args, **kwargs)
        timings["evaluate_arrays_ms"] += (time.perf_counter() - t0) * 1000.0
        state["phase"] = "post_eval"
        return out

    def wrap_build_vw(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_build_vw(*args, **kwargs)
        dt = (time.perf_counter() - t0) * 1000.0
        if state["phase"] == "evaluate_arrays":
            return out
        view = args[1] if len(args) > 1 else kwargs.get("view")
        rev = kwargs.get("reverse", True)
        vname = ModeView(view).name if view is not None else "UNKNOWN"
        if vname == "VEHICLE" and rev:
            timings["open_veh_build_ms"] += dt
        elif vname == "VEHICLE" and not rev:
            timings["short_turn_veh_fwd_build_ms"] += dt
        elif vname == "WALK" and not rev:
            timings["hub_walk_fwd_build_ms"] += dt
        elif vname == "WALK" and rev:
            timings["cand_walk_rev_build_ms"] += dt
        else:
            timings["other_build_vw_ms"] += dt
        return out

    def wrap_route(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_route(*args, **kwargs)
        dt = (time.perf_counter() - t0) * 1000.0
        if state["phase"] == "evaluate_arrays":
            return out
        state["route_calls"] += 1
        if state["phase"] == "post_eval":
            timings["open_veh_dijkstra_ms"] += dt
            state["phase"] = "after_open_veh"
        else:
            timings["cand_walk_loop_dijkstra_ms"] += dt
            timings["cand_walk_loop_calls"] += 1
        return out

    def wrap_prop(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_prop_csr(*args, **kwargs)
        dt = (time.perf_counter() - t0) * 1000.0
        if state["phase"] != "evaluate_arrays":
            timings["propagate_bus_closures_post_eval_ms"] += dt
            timings["propagate_calls_post_eval"] += 1
        return out

    def wrap_short_turns(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_short_turns(*args, **kwargs)
        timings["short_turn_extensions_ms"] += (time.perf_counter() - t0) * 1000.0
        state["phase"] = "hub_select"
        return out

    def wrap_dijkstra(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_dijkstra(*args, **kwargs)
        dt = (time.perf_counter() - t0) * 1000.0
        if state["phase"] == "hub_select":
            timings["hub_walk_fwd_dijkstra_ms"] += dt
            state["phase"] = "cand_loop"
        return out

    def wrap_cov(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_cov(*args, **kwargs)
        timings["coverage_matrix_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    def wrap_plan_b(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_plan_b(*args, **kwargs)
        timings["plan_b_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    def wrap_plan_c(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_plan_c(*args, **kwargs)
        timings["plan_c_celf_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    def wrap_shuttles(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_shuttles(*args, **kwargs)
        timings["shuttles_from_plan_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    loader._evaluate_arrays = wrap_eval_arrays
    loader.build_view_weights = wrap_build_vw
    loader.route_reverse_multisource = wrap_route
    loader.propagate_bus_closures = wrap_prop
    csr_engine.propagate_bus_closures = wrap_prop
    loader.compute_bus_short_turn_extensions = wrap_short_turns
    csgraph.dijkstra = wrap_dijkstra
    loader.build_coverage_matrix = wrap_cov
    loader.plan_b_heuristic = wrap_plan_b
    loader.plan_c_celf = wrap_plan_c
    loader._shuttles_from_plan = wrap_shuttles
    try:
        yield
    finally:
        loader._evaluate_arrays = orig_eval_arrays
        loader.build_view_weights = orig_build_vw
        loader.route_reverse_multisource = orig_route
        loader.propagate_bus_closures = orig_prop_loader
        csr_engine.propagate_bus_closures = orig_prop_csr
        loader.compute_bus_short_turn_extensions = orig_short_turns
        csgraph.dijkstra = orig_dijkstra
        loader.build_coverage_matrix = orig_cov
        loader.plan_b_heuristic = orig_plan_b
        loader.plan_c_celf = orig_plan_c
        loader._shuttles_from_plan = orig_shuttles


def main() -> int:
    parser = argparse.ArgumentParser(description="W0-4 Baseline Profiler for Anvexa Pune live API")
    parser.add_argument("--city", default="pune")
    parser.add_argument("--discharge", type=int, default=40000)
    parser.add_argument("--facility-type", default="hospital")
    parser.add_argument("--shuttle-k", type=int, default=3)
    parser.add_argument("--limit-s", type=int, default=3600)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to dump raw JSON stats")
    args = parser.parse_args()

    has_pyinstrument = importlib.util.find_spec("pyinstrument") is not None
    profiler_note = (
        "pyinstrument available"
        if has_pyinstrument
        else "pyinstrument unavailable (offline/not installed); profiled with stdlib cProfile"
    )

    print(f"[W0-4] Python: {sys.version.splitlines()[0]}")
    print(f"[W0-4] Profiler: {profiler_note}")
    print(f"[W0-4] Scenario: city={args.city}, Q={args.discharge:,}, facility_type={args.facility_type}, k={args.shuttle_k}, limit_s={args.limit_s}, warm_reps={args.reps}")

    # Load FastAPI app + standalone LiveCityBundle for direct loader calls
    t_app0 = time.perf_counter()
    app = api_main.create_app()
    if _FastAPITestClient is not None:
        client: Any = _FastAPITestClient(app)
        http_driver_note = "fastapi.testclient.TestClient"
    else:
        client = _InProcessASGIClient(app)
        http_driver_note = "in-process ASGI client (anyio; starlette.testclient unavailable because httpx2 is not installed)"
    app_load_ms = (time.perf_counter() - t_app0) * 1000.0
    print(f"[W0-4] HTTP driver: {http_driver_note}")

    assumptions = load_assumptions(api_main.DEFAULT_ASSUMPTIONS_PATH)
    profile = load_city_profile(api_main.CITIES_DIR / f"{args.city}.yaml")
    snap_dir = api_main.SNAPSHOTS_DIR / args.city
    t_snap0 = time.perf_counter()
    live = loader.load_live_snapshot(snap_dir, assumptions, profile=profile)
    snap_load_ms = (time.perf_counter() - t_snap0) * 1000.0

    ah = live.assumptions_hash
    discharge, stage_m = loader.resolve_live_discharge_stage(live, args.discharge, None)

    eval_payload = {
        "discharge_cusecs": args.discharge,
        "facility_type": args.facility_type,
        "limit_s": args.limit_s,
        "mode": "live",
    }
    rec_payload = {
        "discharge_cusecs": args.discharge,
        "facility_type": args.facility_type,
        "shuttle_k": args.shuttle_k,
        "mode": "live",
    }

    graph_stats = {
        "n_nodes": int(live.graph.n_nodes),
        "n_edges": int(live.graph.n_edges),
        "seg_road_edge_ids_len": int(len(live.graph.seg_road_edge_ids)),
        "seg_indptr_len": int(len(live.graph.seg_indptr)),
        "n_hexes": int(len(live.hex_ids)),
        "n_facilities": int(len(live.facilities)),
        "n_bridges": int(len(live.bridges)),
        "n_metro_stations": int(len(live.metro_stations)),
        "discharge_cusecs": int(discharge),
        "stage_m": float(stage_m),
        "assumptions_hash": ah,
        "app_startup_ms": round(app_load_ms, 2),
        "snapshot_load_ms": round(snap_load_ms, 2),
    }

    # --- Cold warmup (populates baseline_cache and transit_baseline_cache) ---
    t0 = time.perf_counter()
    r_eval_cold = client.post(f"/api/city/{args.city}/evaluate", json=eval_payload)
    http_eval_cold_ms = (time.perf_counter() - t0) * 1000.0
    assert r_eval_cold.status_code == 200, r_eval_cold.text

    t0 = time.perf_counter()
    r_rec_cold = client.post(f"/api/city/{args.city}/recover", json=rec_payload)
    http_rec_cold_ms = (time.perf_counter() - t0) * 1000.0
    assert r_rec_cold.status_code == 200, r_rec_cold.text

    t0 = time.perf_counter()
    _ = loader.evaluate_live(live, assumptions, ah, stage_m, [], [], False, False, args.facility_type, args.limit_s)
    direct_eval_cold_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = loader.recover_live(live, assumptions, ah, stage_m, [], [], args.facility_type, args.shuttle_k, limit_s=args.limit_s)
    direct_rec_cold_ms = (time.perf_counter() - t0) * 1000.0

    # --- Payload size analysis ---
    r_base = client.get(f"/api/city/{args.city}/base")
    assert r_base.status_code == 200
    base_raw = r_base.content
    base_json = r_base.json()
    eval_raw = r_eval_cold.content
    eval_json = r_eval_cold.json()
    rec_raw = r_rec_cold.content
    rec_json = r_rec_cold.json()

    eval_payload_info = _payload_breakdown(eval_raw, eval_json)
    rec_payload_info = _payload_breakdown(rec_raw, rec_json)
    base_payload_info = _payload_breakdown(base_raw, base_json)

    # Extra polygon breakdown inside /base and route_coords inside /recover
    base_hex_polys = [h.get("polygon", []) for h in base_json.get("hexes", [])]
    base_hex_poly_bytes = _json_bytes(base_hex_polys)
    base_hex_no_poly = [{k: v for k, v in h.items() if k != "polygon"} for h in base_json.get("hexes", [])]
    base_hex_no_poly_bytes = _json_bytes(base_hex_no_poly)
    base_rivers_bytes = _json_bytes(base_json.get("rivers_geojson"))

    rec_route_coords = [
        s.get("route_coords", [])
        for p in rec_json.get("plans", [])
        for s in p.get("shuttles", [])
    ]
    rec_covered_hexes = [
        s.get("covered_hex_ids", [])
        for p in rec_json.get("plans", [])
        for s in p.get("shuttles", [])
    ]

    # --- Uninstrumented warm reps (end-to-end TestClient + direct loader) ---
    http_eval_ms: list[float] = []
    http_eval_server_ms: list[float] = []
    http_rec_ms: list[float] = []
    http_rec_server_ms: list[float] = []
    direct_eval_ms: list[float] = []
    direct_rec_ms: list[float] = []

    for _ in range(args.reps):
        t0 = time.perf_counter()
        re = client.post(f"/api/city/{args.city}/evaluate", json=eval_payload)
        http_eval_ms.append((time.perf_counter() - t0) * 1000.0)
        assert re.status_code == 200
        http_eval_server_ms.append(float(re.json()["timing_ms"]))

    for _ in range(args.reps):
        t0 = time.perf_counter()
        rr = client.post(f"/api/city/{args.city}/recover", json=rec_payload)
        http_rec_ms.append((time.perf_counter() - t0) * 1000.0)
        assert rr.status_code == 200
        http_rec_server_ms.append(float(rr.json()["timing_ms"]))

    for _ in range(args.reps):
        t0 = time.perf_counter()
        eval_out = loader.evaluate_live(
            live, assumptions, ah, stage_m, [], [], False, False, args.facility_type, args.limit_s
        )
        direct_eval_ms.append((time.perf_counter() - t0) * 1000.0)

    for _ in range(args.reps):
        t0 = time.perf_counter()
        rec_out = loader.recover_live(
            live, assumptions, ah, stage_m, [], [], args.facility_type, args.shuttle_k, limit_s=args.limit_s
        )
        direct_rec_ms.append((time.perf_counter() - t0) * 1000.0)

    # --- Instrumented /evaluate sub-phase split across >=10 warm reps ---
    eval_split_samples: dict[str, list[float]] = defaultdict(list)
    closed_ug = loader.closed_underground_metro_stations(live, stage_m)
    for _ in range(args.reps):
        tmap: dict[str, float] = defaultdict(float)
        with _instrument_evaluate(tmap):
            t0 = time.perf_counter()
            kpis, cut_off_hexes, all_hexes, unreachable, sweep, closed_list = loader.evaluate_live(
                live, assumptions, ah, stage_m, [], [], False, False, args.facility_type, args.limit_s
            )
            eval_total_ms = (time.perf_counter() - t0) * 1000.0

        t_pyd0 = time.perf_counter()
        resp_obj = schemas.EvaluateResponse(
            city_id=args.city,
            data_mode="live",
            is_synthetic=live.is_synthetic,
            timing_ms=round(eval_total_ms, 2),
            assumptions_hash=ah,
            data_year=live.data_year,
            scenario_label=f"[live] {discharge:,} cusecs / {stage_m:.2f} m ({len(closed_list)} closed)",
            discharge_cusecs=discharge,
            stage_m=stage_m,
            blocked_bridge_ids=closed_list,
            blocked_edge_ids=[],
            kpis=kpis,
            cut_off_hexes=cut_off_hexes,
            all_hexes=all_hexes,
            unreachable_facilities=unreachable,
            sensitivity_sweep=sweep,
            underground_metro_closed=closed_ug,
        )
        pydantic_ms = (time.perf_counter() - t_pyd0) * 1000.0

        t_json0 = time.perf_counter()
        _json_str = resp_obj.model_dump_json()
        json_dump_ms = (time.perf_counter() - t_json0) * 1000.0

        mask_ms = tmap["mask_resolve_manual_ms"] + tmap["mask_flood_ms"] + tmap["mask_metro_ms"]
        passes_main_ms = (
            tmap["pass_VEHICLE_build_ms"]
            + tmap["pass_VEHICLE_dijkstra_ms"]
            + tmap["pass_WALK_TRANSIT_build_ms"]
            + tmap["pass_WALK_TRANSIT_dijkstra_ms"]
            + tmap["pass_WALK_build_ms"]
            + tmap["pass_WALK_dijkstra_ms"]
        )
        passes_extra_wt_ms = (
            tmap["pass_EXTRA_WALK_TRANSIT_build_ms"] + tmap["pass_EXTRA_WALK_TRANSIT_dijkstra_ms"]
        )
        passes_ms = passes_main_ms + passes_extra_wt_ms
        kpi_core_plus_iso_ms = tmap["kpi_core_ms"] + tmap["kpi_extra_wt_ms"] + tmap["kpi_isolated_components_ms"]
        other_py_ms = max(0.0, eval_total_ms - (mask_ms + passes_ms + kpi_core_plus_iso_ms))
        serialize_ms = pydantic_ms + json_dump_ms

        for k, v in tmap.items():
            eval_split_samples[k].append(v)
        eval_split_samples["mask_ms"].append(mask_ms)
        eval_split_samples["passes_main_3views_ms"].append(passes_main_ms)
        eval_split_samples["passes_extra_wt_ms"].append(passes_extra_wt_ms)
        eval_split_samples["passes_ms"].append(passes_ms)
        eval_split_samples["kpi_core_plus_iso_ms"].append(kpi_core_plus_iso_ms)
        eval_split_samples["other_eval_py_ms"].append(other_py_ms)
        eval_split_samples["kpi_plus_other_ms"].append(kpi_core_plus_iso_ms + other_py_ms)
        eval_split_samples["eval_live_total_ms"].append(eval_total_ms)
        eval_split_samples["pydantic_construct_ms"].append(pydantic_ms)
        eval_split_samples["json_dump_ms"].append(json_dump_ms)
        eval_split_samples["serialize_ms"].append(serialize_ms)
        eval_split_samples["total_with_serialize_ms"].append(eval_total_ms + serialize_ms)

    # --- Instrumented /recover sub-phase split across >=10 warm reps ---
    rec_split_samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(args.reps):
        tmap = defaultdict(float)
        with _instrument_recover(tmap):
            t0 = time.perf_counter()
            plans, c_shuttles, c_flags = loader.recover_live(
                live, assumptions, ah, stage_m, [], [], args.facility_type, args.shuttle_k, limit_s=args.limit_s
            )
            rec_total_ms = (time.perf_counter() - t0) * 1000.0

        t_ser0 = time.perf_counter()
        rr_obj = schemas.RecoverResponse(
            city_id=args.city,
            data_mode="live",
            is_synthetic=live.is_synthetic,
            timing_ms=round(rec_total_ms, 2),
            assumptions_hash=ah,
            data_year=live.data_year,
            shuttle_k=args.shuttle_k,
            plans=plans,
            selected_shuttles=c_shuttles,
            crowding_flags=c_flags,
        )
        _ = rr_obj.model_dump_json()
        rec_ser_ms = (time.perf_counter() - t_ser0) * 1000.0

        for k, v in tmap.items():
            rec_split_samples[k].append(v)
        rec_split_samples["recover_live_total_ms"].append(rec_total_ms)
        rec_split_samples["serialize_ms"].append(rec_ser_ms)
        known = (
            tmap["evaluate_arrays_ms"]
            + tmap["open_veh_build_ms"]
            + tmap["open_veh_dijkstra_ms"]
            + tmap["propagate_bus_closures_post_eval_ms"]
            + tmap["short_turn_veh_fwd_build_ms"]
            + tmap["short_turn_extensions_ms"]
            + tmap["hub_walk_fwd_build_ms"]
            + tmap["hub_walk_fwd_dijkstra_ms"]
            + tmap["cand_walk_rev_build_ms"]
            + tmap["cand_walk_loop_dijkstra_ms"]
            + tmap["coverage_matrix_ms"]
            + tmap["plan_b_ms"]
            + tmap["plan_c_celf_ms"]
            + tmap["shuttles_from_plan_ms"]
        )
        rec_split_samples["other_py_ms"].append(max(0.0, rec_total_ms - known))

    # --- cProfile runs (1 warm rep each, direct loader on main thread so sync worker
    # threads do not mask hotspots behind anyio GetQueuedCompletionStatus, plus HTTP) ---
    prof_eval_direct = cProfile.Profile()
    prof_eval_direct.enable()
    _ev_cp = loader.evaluate_live(live, assumptions, ah, stage_m, [], [], False, False, args.facility_type, args.limit_s)
    _ev_cp_resp = schemas.EvaluateResponse(
        city_id=args.city,
        data_mode="live",
        is_synthetic=live.is_synthetic,
        timing_ms=0.0,
        assumptions_hash=ah,
        data_year=live.data_year,
        scenario_label="",
        discharge_cusecs=discharge,
        stage_m=stage_m,
        blocked_bridge_ids=_ev_cp[5],
        blocked_edge_ids=[],
        kpis=_ev_cp[0],
        cut_off_hexes=_ev_cp[1],
        all_hexes=_ev_cp[2],
        unreachable_facilities=_ev_cp[3],
        sensitivity_sweep=_ev_cp[4],
        underground_metro_closed=closed_ug,
    )
    _ = _ev_cp_resp.model_dump_json()
    prof_eval_direct.disable()

    prof_rec_direct = cProfile.Profile()
    prof_rec_direct.enable()
    _rc_cp = loader.recover_live(live, assumptions, ah, stage_m, [], [], args.facility_type, args.shuttle_k, limit_s=args.limit_s)
    _rc_cp_resp = schemas.RecoverResponse(
        city_id=args.city,
        data_mode="live",
        is_synthetic=live.is_synthetic,
        timing_ms=0.0,
        assumptions_hash=ah,
        data_year=live.data_year,
        shuttle_k=args.shuttle_k,
        plans=_rc_cp[0],
        selected_shuttles=_rc_cp[1],
        crowding_flags=_rc_cp[2],
    )
    _ = _rc_cp_resp.model_dump_json()
    prof_rec_direct.disable()

    # Summarize sanity metrics from response
    k = eval_json["kpis"]
    plan_summary = [
        {
            "plan_id": p["plan_id"],
            "pct_cut_off": p["pct_cut_off"],
            "people_restored": p["people_restored"],
            "needs_rescue_hex_count": p["needs_rescue_hex_count"],
            "short_turn_extensions_count": p["short_turn_extensions_count"],
            "shuttle_count": p["shuttle_count"],
        }
        for p in rec_json["plans"]
    ]

    eval_split_summary = {k: _stats(v) for k, v in sorted(eval_split_samples.items())}
    rec_split_summary = {k: _stats(v) for k, v in sorted(rec_split_samples.items())}

    results = {
        "profiler_note": profiler_note,
        "http_driver_note": http_driver_note,
        "graph_stats": graph_stats,
        "sanity": {
            "eval_data_mode": eval_json["data_mode"],
            "pct_cut_off": k["pct_cut_off"],
            "cut_off_people": k["cut_off_people"],
            "total_people": k["total_people"],
            "transit_only_cut_off_pct": k.get("transit_only_cut_off_pct"),
            "all_hexes_count": len(eval_json["all_hexes"]),
            "cut_off_hexes_count": len(eval_json["cut_off_hexes"]),
            "closed_bridges_count": len(eval_json["blocked_bridge_ids"]),
            "unreachable_facilities_count": len(eval_json["unreachable_facilities"]),
            "underground_metro_closed": eval_json["underground_metro_closed"],
            "plans": plan_summary,
        },
        "cold_ms": {
            "http_evaluate_cold_ms": round(http_eval_cold_ms, 3),
            "http_recover_cold_ms": round(http_rec_cold_ms, 3),
            "direct_evaluate_cold_ms": round(direct_eval_cold_ms, 3),
            "direct_recover_cold_ms": round(direct_rec_cold_ms, 3),
        },
        "warm_uninstrumented": {
            "http_evaluate_ms": _stats(http_eval_ms),
            "http_evaluate_server_timing_ms": _stats(http_eval_server_ms),
            "http_recover_ms": _stats(http_rec_ms),
            "http_recover_server_timing_ms": _stats(http_rec_server_ms),
            "direct_evaluate_ms": _stats(direct_eval_ms),
            "direct_recover_ms": _stats(direct_rec_ms),
        },
        "payloads": {
            "evaluate": eval_payload_info,
            "recover": {
                **rec_payload_info,
                "route_coords_bytes": _json_bytes(rec_route_coords),
                "covered_hex_ids_bytes": _json_bytes(rec_covered_hexes),
            },
            "base": {
                **base_payload_info,
                "hexes_polygon_only_bytes": base_hex_poly_bytes,
                "hexes_non_polygon_bytes": base_hex_no_poly_bytes,
                "rivers_geojson_bytes": base_rivers_bytes,
            },
        },
        "evaluate_split_ms": eval_split_summary,
        "recover_split_ms": rec_split_summary,
        "cprofile_top15_cum": {
            "evaluate_direct": _top_cprofile_rows(prof_eval_direct, 15, pstats.SortKey.CUMULATIVE),
            "recover_direct": _top_cprofile_rows(prof_rec_direct, 15, pstats.SortKey.CUMULATIVE),
        },
        "cprofile_top10_tot": {
            "evaluate_direct": _top_cprofile_rows(prof_eval_direct, 10, pstats.SortKey.TIME),
            "recover_direct": _top_cprofile_rows(prof_rec_direct, 10, pstats.SortKey.TIME),
        },
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Pretty console summary
    print("\n=== GRAPH STATS ===")
    print(json.dumps(graph_stats, indent=2))
    print("\n=== SANITY ===")
    print(json.dumps(results["sanity"], indent=2))
    print("\n=== COLD MS ===")
    print(json.dumps(results["cold_ms"], indent=2))
    print("\n=== WARM UNINSTRUMENTED LATENCY (ms) ===")
    for name, st in results["warm_uninstrumented"].items():
        print(f"  {name:34s}: median={st['median_ms']:8.2f}  p95={st['p95_ms']:8.2f}  min={st['min_ms']:8.2f}  max={st['max_ms']:8.2f}  mean={st['mean_ms']:8.2f}")

    print("\n=== PAYLOAD SIZES (bytes) ===")
    for ep in ("evaluate", "recover", "base"):
        info = results["payloads"][ep]
        print(f"  {ep:10s}: total={info['total_bytes']:,} B  gzip={info['gzip_bytes']:,} B")
        for kr in info["keys"][:8]:
            cnt = f" (n={kr['count']})" if "count" in kr else ""
            print(f"    - {kr['key']:28s}: {kr['bytes']:9,} B ({kr['pct']:5.2f}%){cnt}")
    print(f"    [base] hexes polygon coords only : {base_hex_poly_bytes:,} B")
    print(f"    [base] hexes non-polygon fields  : {base_hex_no_poly_bytes:,} B")
    print(f"    [base] rivers_geojson            : {base_rivers_bytes:,} B")
    print(f"    [recover] route_coords total     : {results['payloads']['recover']['route_coords_bytes']:,} B")
    print(f"    [recover] covered_hex_ids total  : {results['payloads']['recover']['covered_hex_ids_bytes']:,} B")

    print("\n=== /evaluate TIME SPLIT (median ms across warm reps) ===")
    for kname in (
        "mask_ms",
        "mask_resolve_manual_ms",
        "mask_flood_ms",
        "mask_metro_ms",
        "passes_ms",
        "passes_main_3views_ms",
        "pass_VEHICLE_build_ms",
        "pass_VEHICLE_dijkstra_ms",
        "pass_WALK_TRANSIT_build_ms",
        "pass_WALK_TRANSIT_dijkstra_ms",
        "pass_WALK_build_ms",
        "pass_WALK_dijkstra_ms",
        "passes_extra_wt_ms",
        "pass_EXTRA_WALK_TRANSIT_build_ms",
        "pass_EXTRA_WALK_TRANSIT_dijkstra_ms",
        "propagate_bus_closures_ms",
        "propagate_VEHICLE_ms",
        "propagate_WALK_TRANSIT_ms",
        "propagate_WALK_ms",
        "propagate_extra_wt_ms",
        "kpi_plus_other_ms",
        "kpi_core_ms",
        "kpi_extra_wt_ms",
        "kpi_isolated_components_ms",
        "other_eval_py_ms",
        "eval_live_total_ms",
        "serialize_ms",
        "pydantic_construct_ms",
        "json_dump_ms",
        "total_with_serialize_ms",
    ):
        if kname in eval_split_summary:
            st = eval_split_summary[kname]
            print(f"  {kname:36s}: median={st['median_ms']:8.2f}  p95={st['p95_ms']:8.2f}  min={st['min_ms']:8.2f}  max={st['max_ms']:8.2f}")

    print("\n=== /recover TIME SPLIT (median ms across warm reps) ===")
    for kname in (
        "evaluate_arrays_ms",
        "open_veh_build_ms",
        "open_veh_dijkstra_ms",
        "propagate_bus_closures_post_eval_ms",
        "short_turn_veh_fwd_build_ms",
        "short_turn_extensions_ms",
        "hub_walk_fwd_build_ms",
        "hub_walk_fwd_dijkstra_ms",
        "cand_walk_rev_build_ms",
        "cand_walk_loop_dijkstra_ms",
        "cand_walk_loop_calls",
        "coverage_matrix_ms",
        "plan_b_ms",
        "plan_c_celf_ms",
        "shuttles_from_plan_ms",
        "other_py_ms",
        "recover_live_total_ms",
        "serialize_ms",
    ):
        if kname in rec_split_summary:
            st = rec_split_summary[kname]
            print(f"  {kname:36s}: median={st['median_ms']:8.2f}  p95={st['p95_ms']:8.2f}  min={st['min_ms']:8.2f}  max={st['max_ms']:8.2f}")

    print("\n=== cProfile TOP 15 CUMULATIVE (evaluate_live + serialize) ===")
    print(_format_pstats_text(prof_eval_direct, 15, pstats.SortKey.CUMULATIVE))
    print("=== cProfile TOP 15 CUMULATIVE (recover_live + serialize) ===")
    print(_format_pstats_text(prof_rec_direct, 15, pstats.SortKey.CUMULATIVE))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
