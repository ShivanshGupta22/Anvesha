"""T18B: End-to-end live snapshot loader & FastAPI ASGI tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import anyio
import h3
import numpy as np
import pandas as pd
import pytest

from anvexa.api import main as api_main
from anvexa.config import AssetThreshold, CityProfile, save_city_profile
from anvexa.graph.csr_engine import compile_csr_bundle
from anvexa.graph.multimodal import EdgeFlag, TransitPattern, build_multimodal_graph


class _Response:
    def __init__(self, status_code: int, headers: dict[str, str], body: bytes) -> None:
        self.status_code = status_code
        self.headers = headers
        self.content = body

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


class _ASGIClient:
    def __init__(self, app: Any) -> None:
        self.app = app

    def request(
        self,
        method: str,
        url: str,
        json_body: Any = None,
        headers: dict[str, str] | None = None,
    ) -> _Response:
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
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }
        status_code = 500
        resp_headers: dict[str, str] = {}
        chunks: list[bytes] = []
        sent = False
        done = anyio.Event()

        async def receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                for k, v in message.get("headers", []):
                    resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    done.set()

        anyio.run(lambda: self.app(scope, receive, send))
        return _Response(status_code, resp_headers, b"".join(chunks))

    def get(self, url: str, headers: dict[str, str] | None = None) -> _Response:
        return self.request("GET", url, headers=headers)

    def post(self, url: str, json: Any = None, headers: dict[str, str] | None = None) -> _Response:
        return self.request("POST", url, json_body=json, headers=headers)


def _write_live_snapshot(tmp_path: Path) -> tuple[Path, Path, str]:
    """Build a minimal valid compiled snapshot matching the hand-checked Toy City math."""
    city_id = "democity"
    cities_dir = tmp_path / "cities"
    snaps_dir = tmp_path / "snapshots"
    snap_dir = snaps_dir / city_id
    snap_dir.mkdir(parents=True)

    profile = CityProfile(
        id=city_id,
        name="Demo City",
        bbox_full=(0.0, 0.0, 0.1, 0.1),
        bbox_corridor=(0.0, 0.0, 0.06, 0.06),
        population_source="SyntheticTest",
        population_year=2024,
        showcase_event="Test flood event",
    )
    save_city_profile(profile, cities_dir / f"{city_id}.yaml")

    # Hand-checked topology:
    # 0-1 (600), 1-2 (600), 2-5 (600, Bridge X way 1001, hand 1.8m),
    # 1-3 (900), 3-4 (900), 4-5 (900, Bridge Y way 1002, hand 4.5m).
    node_xy = np.array(
        [
            [0.0, 1000.0],
            [1000.0, 1000.0],
            [2000.0, 1000.0],
            [1000.0, 0.0],
            [2000.0, 0.0],
            [3000.0, 500.0],
        ],
        dtype=np.float64,
    )
    street_edges = [
        {"u": 0, "v": 1, "walk_s": 600.0, "vehicle_s": 600.0, "len_m": 600.0, "osm_way_id": 100, "hand_m": 12.0},
        {"u": 1, "v": 2, "walk_s": 600.0, "vehicle_s": 600.0, "len_m": 600.0, "osm_way_id": 101, "hand_m": 12.0},
        {
            "u": 2,
            "v": 5,
            "walk_s": 600.0,
            "vehicle_s": 600.0,
            "len_m": 600.0,
            "osm_way_id": 1001,
            "hand_m": 1.8,
            "flags": int(EdgeFlag.BRIDGE | EdgeFlag.RIVER_BRIDGE),
        },
        {"u": 1, "v": 3, "walk_s": 900.0, "vehicle_s": 900.0, "len_m": 900.0, "osm_way_id": 102, "hand_m": 12.0},
        {"u": 3, "v": 4, "walk_s": 900.0, "vehicle_s": 900.0, "len_m": 900.0, "osm_way_id": 103, "hand_m": 12.0},
        {
            "u": 4,
            "v": 5,
            "walk_s": 900.0,
            "vehicle_s": 900.0,
            "len_m": 900.0,
            "osm_way_id": 1002,
            "hand_m": 4.5,
            "flags": int(EdgeFlag.BRIDGE | EdgeFlag.RIVER_BRIDGE),
        },
    ]
    bundle = compile_csr_bundle(build_multimodal_graph(6, street_edges, node_xy=node_xy))

    np.savez_compressed(
        snap_dir / "graph.npz",
        indptr=bundle.indptr,
        indices=bundle.indices,
        edge_id_of_csr_pos=bundle.edge_id_of_csr_pos,
        rev_indptr=bundle.rev_indptr,
        rev_indices=bundle.rev_indices,
        rev_pos_to_edge_id=bundle.rev_pos_to_edge_id,
        w_walk=bundle.w_walk,
        w_vehicle=bundle.w_vehicle,
        w_transit=bundle.w_transit,
        layer=bundle.layer,
        flags=bundle.flags,
        len_m=bundle.len_m,
        hand_m=bundle.hand_m,
        slope_pct=bundle.slope_pct,
        osm_way_id=bundle.osm_way_id,
        route_pattern_id=bundle.route_pattern_id,
        seg_indptr=bundle.seg_indptr,
        seg_road_edge_ids=bundle.seg_road_edge_ids,
        node_xy=bundle.node_xy,
        node_kind=bundle.node_kind,
    )

    hex_specs = [
        (0, 0.01, 0.03, 300.0, 0, "w1", "Ward North"),
        (1, 0.03, 0.03, 100.0, 2, "w1", "Ward North"),
        (2, 0.02, 0.01, 50.0, 3, "w2", "Ward South"),
        (3, 0.04, 0.01, 50.0, 4, "w2", "Ward South"),
    ]
    hex_df = pd.DataFrame(
        [
            {
                "hex_idx": idx,
                "hex_id": h3.latlng_to_cell(lat, lon, 8),
                "lon": lon,
                "lat": lat,
                "pop": pop,
                "snap_node_id": nid,
                "ward_id": wid,
                "ward_name": wname,
            }
            for idx, lon, lat, pop, nid, wid, wname in hex_specs
        ]
    )
    hex_df.to_parquet(snap_dir / "hexes.parquet", index=False)

    fac_df = pd.DataFrame(
        [
            {
                "facility_id": "hospital:1",
                "type": "hospital",
                "name": "Central Hospital",
                "lon": 0.05,
                "lat": 0.02,
                "node_id": 5,
                "hand_m": 10.0,
            }
        ]
    )
    fac_df.to_parquet(snap_dir / "facilities.parquet", index=False)

    eid_x = int(np.flatnonzero(bundle.osm_way_id == 1001)[0])
    eid_y = int(np.flatnonzero(bundle.osm_way_id == 1002)[0])
    br_df = pd.DataFrame(
        [
            {
                "edge_id": eid_x,
                "osm_way_id": 1001,
                "name": "Bridge X",
                "cls": "river_bridge",
                "lon": 0.04,
                "lat": 0.025,
                "hand_m": 1.8,
            },
            {
                "edge_id": eid_y,
                "osm_way_id": 1002,
                "name": "Bridge Y",
                "cls": "river_bridge",
                "lon": 0.045,
                "lat": 0.015,
                "hand_m": 4.5,
            },
        ]
    )
    br_df.to_parquet(snap_dir / "bridges.parquet", index=False)

    (snap_dir / "wards.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8"
    )
    (snap_dir / "tag_coverage.json").write_text(
        json.dumps({"highway_ways": 6, "tag_fraction": {}}), encoding="utf-8"
    )
    manifest_hash = "0123456789abcdef"
    manifest = {
        "city_id": city_id,
        "city_name": "Demo City",
        "mode": "corridor",
        "is_synthetic": False,
        "assumptions_hash": manifest_hash,
        "data_year": 2024,
        "counts": {"nodes": bundle.n_nodes, "edges": bundle.n_edges, "hexes": 4, "facilities": 1, "bridges": 2},
        "rss_mb": {"peak_mb": 42.0},
        "ingest_time_s": 0.1,
        "crs_epsg": 32631,
    }
    (snap_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return cities_dir, snaps_dir, manifest_hash


def test_live_snapshot_switches_mode_and_matches_oracle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cities_dir, snaps_dir, manifest_hash = _write_live_snapshot(tmp_path)
    monkeypatch.setattr(api_main, "CITIES_DIR", cities_dir)
    monkeypatch.setattr(api_main, "SNAPSHOTS_DIR", snaps_dir)
    monkeypatch.setattr(api_main, "PUBLISHED_DIR", tmp_path / "published")

    client = _ASGIClient(api_main.create_app())
    expected_hash = api_main.load_assumptions(api_main.DEFAULT_ASSUMPTIONS_PATH).config_hash()

    cities = client.get("/api/cities").json()
    assert len(cities) == 1
    assert cities[0]["data_mode"] == "live"
    assert cities[0]["is_synthetic"] is False

    base = client.get("/api/city/democity/base").json()
    assert base["data_mode"] == "live"
    assert base["is_synthetic"] is False
    assert base["assumptions_hash"] == expected_hash
    assert base["data_year"] == 2024
    assert len(base["bridges"]) == 2
    assert len(base["facilities"]) == 1
    assert len(base["hexes"]) == 4

    # Baseline (0 cusecs, no blocks)
    r0 = client.post("/api/city/democity/evaluate", json={"discharge_cusecs": 0, "facility_type": "hospital"})
    assert r0.status_code == 200
    d0 = r0.json()
    assert d0["data_mode"] == "live"
    assert d0["is_synthetic"] is False
    assert d0["assumptions_hash"] == expected_hash
    assert d0["data_year"] == 2024
    assert d0["kpis"]["pct_cut_off"] == 0.0
    assert d0["kpis"]["baseline_mean_s"] == 1470.0
    assert [p["threshold_min"] for p in d0["sensitivity_sweep"]] == [15, 30, 45, 60]

    # Manual block Bridge X -> exact hand-checked oracle under Track 0.3 two-limit routing
    # (connect_limit_s=1800, search_limit_s=7200 removes the old 1800s survivorship truncation):
    #   Hex 0 (pop 300): 1800s -> 3300s (delta +1500s, cut off > 1800s)
    #   Hex 1 (pop 100):  600s -> 3300s (delta +2700s, cut off > 1800s)
    #   Hex 2 (pop  50): 1800s -> 1800s (delta    +0s, reachable)
    #   Hex 3 (pop  50):  900s ->  900s (delta    +0s, reachable)
    # cut_off = 400 / 500 = 80.0%; reachable_only_mean = (50*1800 + 50*900)/100 = 1350.0s;
    # fixed_cohort_delta = (300*1500 + 100*2700 + 50*0 + 50*0) / 500 = 720000 / 500 = 1440.0s.
    rx = client.post(
        "/api/city/democity/evaluate",
        json={"blocked_bridge_ids": ["way:1001"], "facility_type": "hospital"},
    )
    assert rx.status_code == 200
    dx = rx.json()
    assert dx["blocked_bridge_ids"] == ["way:1001"]
    assert dx["kpis"]["pct_cut_off"] == 80.0
    assert dx["kpis"]["cut_off_people"] == 400.0
    assert dx["kpis"]["reachable_only_mean_s"] == 1350.0
    assert dx["kpis"]["fixed_cohort_delta_s"] == 1440.0
    assert dx["kpis"]["worst_ward_name"] == "Ward North"
    assert dx["kpis"]["worst_ward_cut_off_pct"] == 100.0
    sweep_pcts = [p["pct_cut_off"] for p in dx["sensitivity_sweep"]]
    assert sweep_pcts == sorted(sweep_pcts, reverse=True)

    # Blocking both bridges is monotonically worse
    rxy = client.post(
        "/api/city/democity/evaluate",
        json={"blocked_bridge_ids": ["way:1001", "way:1002"], "facility_type": "hospital"},
    )
    assert rxy.status_code == 200
    dxy = rxy.json()
    assert dxy["kpis"]["pct_cut_off"] == 100.0
    assert dxy["kpis"]["pct_cut_off"] >= dx["kpis"]["pct_cut_off"]

    # Discharge monotonicity via HAND stage (Bridge X hand=1.8m, Bridge Y hand=4.5m)
    rd_mid = client.post("/api/city/democity/evaluate", json={"discharge_cusecs": 20000})
    rd_hi = client.post("/api/city/democity/evaluate", json={"discharge_cusecs": 50000})
    assert rd_mid.json()["kpis"]["pct_cut_off"] == 80.0
    assert rd_hi.json()["kpis"]["pct_cut_off"] == 100.0

    # Recovery plans A/B/C + CELF + crowding
    rec = client.post(
        "/api/city/democity/recover",
        json={"blocked_bridge_ids": ["way:1001"], "shuttle_k": 2},
    )
    assert rec.status_code == 200
    rec_d = rec.json()
    assert rec_d["data_mode"] == "live"
    assert [p["plan_id"] for p in rec_d["plans"]] == ["A", "B", "C"]
    assert rec_d["plans"][2]["pct_cut_off"] <= rec_d["plans"][0]["pct_cut_off"]

    # Criticality ranks Bridge X #1 with 80% cut-off
    crit = client.get("/api/city/democity/criticality")
    assert crit.status_code == 200
    crit_d = crit.json()
    assert crit_d["data_mode"] == "live"
    assert crit_d["bridges"][0]["bridge_id"] == "way:1001"
    assert crit_d["bridges"][0]["cut_off_pct_if_closed"] == 80.0

    # Citizen isolation + ANVEXA_ADMIN_TOKEN protection
    c0 = client.get("/api/city/democity/citizen/closures")
    assert c0.status_code == 200
    assert c0.json()["data_mode"] == "live"
    assert c0.json()["is_synthetic"] is False
    assert c0.json()["has_published_alert"] is False
    assert c0.json()["closed_bridge_ids"] == []

    monkeypatch.setenv("ANVEXA_ADMIN_TOKEN", "live-secret")
    assert client.post("/api/city/democity/publish", json={"blocked_bridge_ids": ["way:1001"]}).status_code == 401
    pub = client.post(
        "/api/city/democity/publish",
        json={"discharge_cusecs": 20000, "stage_m": 2.3, "blocked_bridge_ids": ["way:1001"]},
        headers={"X-Admin-Token": "live-secret"},
    )
    assert pub.status_code == 200
    assert pub.json()["closure_count"] == 1
    c1 = client.get("/api/city/democity/citizen/closures").json()
    assert c1["has_published_alert"] is True
    assert c1["closed_bridge_ids"] == ["way:1001"]

    # Assumptions update requires admin token when set and changes hash away from baseline hash
    cur = client.get("/api/city/democity/assumptions").json()
    assert cur["assumptions_hash"] == expected_hash
    walk = cur["assumptions"]["walk_speed_mps"]
    assert client.post(
        "/api/city/democity/assumptions",
        json={"assumptions": {"walk_speed_mps": {**walk, "value": 1.4}}},
    ).status_code == 401
    upd = client.post(
        "/api/city/democity/assumptions",
        json={"assumptions": {"walk_speed_mps": {**walk, "value": 1.4}}},
        headers={"X-Admin-Token": "live-secret"},
    ).json()
    assert upd["assumptions_hash"] != expected_hash


def test_absent_snapshot_keeps_toy_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cities_dir = tmp_path / "cities"
    snaps_dir = tmp_path / "empty_snapshots"
    snaps_dir.mkdir(parents=True)
    profile = CityProfile(
        id="fallbackcity",
        name="Fallback City",
        bbox_full=(0.0, 0.0, 0.1, 0.1),
        bbox_corridor=(0.0, 0.0, 0.05, 0.05),
        population_year=2022,
    )
    save_city_profile(profile, cities_dir / "fallbackcity.yaml")
    monkeypatch.setattr(api_main, "CITIES_DIR", cities_dir)
    monkeypatch.setattr(api_main, "SNAPSHOTS_DIR", snaps_dir)
    monkeypatch.setattr(api_main, "PUBLISHED_DIR", tmp_path / "published")

    client = _ASGIClient(api_main.create_app())
    base = client.get("/api/city/fallbackcity/base").json()
    assert base["data_mode"] == "toy"
    assert base["is_synthetic"] is True


def test_checker_s2_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover BLOCKER 1/2 + key WARNs from @checker-s2 (#23/#24)."""
    city_id = "regcity"
    cities_dir = tmp_path / "cities"
    snaps_dir = tmp_path / "snapshots"
    snap_dir = snaps_dir / city_id
    snap_dir.mkdir(parents=True)

    profile = CityProfile(
        id=city_id,
        name="Regression City",
        bbox_full=(0.0, 0.0, 0.1, 0.1),
        bbox_corridor=(0.0, 0.0, 0.06, 0.06),
        asset_thresholds=[AssetThreshold(name="Alpha Bridge", discharge_cusecs=18000, source="test")],
        population_year=2025,
    )
    save_city_profile(profile, cities_dir / f"{city_id}.yaml")

    # Nodes:
    # 0 -> 1: walk-only with STEPS (1000s unpenalized, inf when step_free=True)
    # 0 -> 2: bus-only transit pattern riding road edge (2, 1) -> closing Grand Alpha Bridge
    #         (osm_way_id 999999, sorts AFTER 45 dummy unnamed river_bridges way:1001..1045)
    #         cascades via propagate_bus_closures to disable the bus edge!
    # 2 -> 3: dry_flyover (hand_m=0.5m) -> must stay DRY under flood stage_m=6.0m!
    # 3 -> 4: hospital at node 4 (hand_m=2.0m -> flooded when stage_m=6.0m)
    # Also hospital:2 at node 1 (hand_m=20.0m -> stays open at stage_m=6.0m)
    street_edges: list[dict[str, Any]] = [
        # Road way 999999 (Grand Alpha Bridge, river_bridge, vehicle-only one-way): index 0
        {
            "u": 0,
            "v": 1,
            "walk_s": float("inf"),
            "vehicle_s": 500.0,
            "len_m": 500.0,
            "osm_way_id": 999999,
            "hand_m": 1.5,
            "oneway": True,
            "flags": int(EdgeFlag.BRIDGE | EdgeFlag.RIVER_BRIDGE),
        },
        # Step walkway connecting node 2 -> 1 (1000s * 1.5 steps_multiplier = 1500s <= 1800s baseline; inf when step_free=True)
        {
            "u": 2,
            "v": 1,
            "walk_s": 1000.0,
            "vehicle_s": float("inf"),
            "len_m": 500.0,
            "osm_way_id": 200,
            "hand_m": 15.0,
            "flags": int(EdgeFlag.STEPS),
        },
        # Dry flyover 3 -> 1 (low DEM hand_m=0.5m, must NOT flood at stage_m=6.0m)
        {
            "u": 3,
            "v": 1,
            "walk_s": 300.0,
            "vehicle_s": 300.0,
            "len_m": 300.0,
            "osm_way_id": 300,
            "hand_m": 0.5,
            "flags": int(EdgeFlag.BRIDGE | EdgeFlag.DRY_FLYOVER),
        },
        # Connector 4 -> 3 (for low-elevation facility)
        {
            "u": 4,
            "v": 3,
            "walk_s": 100.0,
            "vehicle_s": 100.0,
            "len_m": 100.0,
            "osm_way_id": 400,
            "hand_m": 15.0,
        },
    ]
    # Add 45 dummy unnamed river_bridges with lower way IDs (way:1001..1045) disconnected from pop
    for i in range(45):
        street_edges.append(
            {
                "u": 5 + i * 2,
                "v": 6 + i * 2,
                "walk_s": 200.0,
                "vehicle_s": 200.0,
                "len_m": 200.0,
                "osm_way_id": 1001 + i,
                "hand_m": 12.0,
                "flags": int(EdgeFlag.BRIDGE | EdgeFlag.RIVER_BRIDGE),
            }
        )
    n_nodes = 5 + 90
    node_xy = np.zeros((n_nodes, 2), dtype=np.float64)
    # Bus pattern using road edge 0 (way 999999) from node 0 -> node 1
    bus_pat = TransitPattern(
        route_pattern_id=1,
        stop_nodes=[0, 1],
        ride_times_s=[120.0],
        headway_s=60.0,
        is_metro=False,
        seg_road_edges=[[0]],
    )
    bundle = compile_csr_bundle(
        build_multimodal_graph(n_nodes, street_edges, transit_patterns=[bus_pat], node_xy=node_xy)
    )
    np.savez_compressed(
        snap_dir / "graph.npz",
        indptr=bundle.indptr,
        indices=bundle.indices,
        edge_id_of_csr_pos=bundle.edge_id_of_csr_pos,
        rev_indptr=bundle.rev_indptr,
        rev_indices=bundle.rev_indices,
        rev_pos_to_edge_id=bundle.rev_pos_to_edge_id,
        w_walk=bundle.w_walk,
        w_vehicle=bundle.w_vehicle,
        w_transit=bundle.w_transit,
        layer=bundle.layer,
        flags=bundle.flags,
        len_m=bundle.len_m,
        hand_m=bundle.hand_m,
        slope_pct=bundle.slope_pct,
        osm_way_id=bundle.osm_way_id,
        route_pattern_id=bundle.route_pattern_id,
        seg_indptr=bundle.seg_indptr,
        seg_road_edge_ids=bundle.seg_road_edge_ids,
        node_xy=bundle.node_xy,
        node_kind=bundle.node_kind,
    )

    hex_df = pd.DataFrame(
        [
            {"hex_idx": 0, "hex_id": h3.latlng_to_cell(0.01, 0.01, 8), "lon": 0.01, "lat": 0.01, "pop": 600.0, "snap_node_id": 0, "ward_id": "1", "ward_name": "Alpha Ward"},
            {"hex_idx": 1, "hex_id": h3.latlng_to_cell(0.02, 0.02, 8), "lon": 0.02, "lat": 0.02, "pop": 400.0, "snap_node_id": 2, "ward_id": "2", "ward_name": "Zulu Ward"},
        ]
    )
    hex_df.to_parquet(snap_dir / "hexes.parquet", index=False)

    fac_df = pd.DataFrame(
        [
            {"facility_id": "hospital:hi", "type": "hospital", "name": "High Hospital", "lon": 0.03, "lat": 0.03, "node_id": 1, "hand_m": 20.0},
            {"facility_id": "hospital:lo", "type": "hospital", "name": "Low Hospital", "lon": 0.04, "lat": 0.04, "node_id": 4, "hand_m": 2.0},
        ]
    )
    fac_df.to_parquet(snap_dir / "facilities.parquet", index=False)

    br_rows: list[dict[str, Any]] = [
        {"edge_id": int(np.flatnonzero(bundle.osm_way_id == 999999)[0]), "osm_way_id": 999999, "name": "Grand Alpha Bridge", "cls": "river_bridge", "lon": 0.02, "lat": 0.02, "hand_m": 1.5},
        {"edge_id": int(np.flatnonzero(bundle.osm_way_id == 300)[0]), "osm_way_id": 300, "name": "Elevated Flyover", "cls": "dry_flyover", "lon": 0.03, "lat": 0.02, "hand_m": 0.5},
    ]
    for i in range(45):
        wid = 1001 + i
        br_rows.append(
            {"edge_id": int(np.flatnonzero(bundle.osm_way_id == wid)[0]), "osm_way_id": wid, "name": "", "cls": "river_bridge", "lon": 0.01, "lat": 0.01, "hand_m": 12.0}
        )
    pd.DataFrame(br_rows).to_parquet(snap_dir / "bridges.parquet", index=False)
    (snap_dir / "wards.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")
    (snap_dir / "tag_coverage.json").write_text(json.dumps({"highway_ways": 49}), encoding="utf-8")
    manifest_hash = "fedcba9876543210"
    (snap_dir / "manifest.json").write_text(
        json.dumps(
            {
                "city_id": city_id,
                "city_name": "Regression City",
                "mode": "corridor",
                "is_synthetic": False,
                "assumptions_hash": manifest_hash,
                "data_year": 2025,
                "counts": {"nodes": n_nodes, "edges": bundle.n_edges},
                "crs_epsg": 32631,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(api_main, "CITIES_DIR", cities_dir)
    monkeypatch.setattr(api_main, "SNAPSHOTS_DIR", snaps_dir)
    monkeypatch.setattr(api_main, "PUBLISHED_DIR", tmp_path / "published")
    client = _ASGIClient(api_main.create_app())

    # Substring asset threshold match ("Alpha Bridge" -> "Grand Alpha Bridge" = 18000)
    base = client.get(f"/api/city/{city_id}/base").json()
    alpha_br = next(b for b in base["bridges"] if b["id"] == "way:999999")
    assert alpha_br["discharge_threshold"] == 18000
    fly_br = next(b for b in base["bridges"] if b["id"] == "way:300")
    assert fly_br["discharge_threshold"] == 99999

    # Baseline: worst_ward is empty at 0% cut-off AND req.mode="prebaked" is NOT echoed
    r0 = client.post(
        f"/api/city/{city_id}/evaluate",
        json={"discharge_cusecs": 0, "mode": "prebaked", "facility_type": "hospital"},
    ).json()
    assert r0["data_mode"] == "live"
    assert r0["is_synthetic"] is False
    assert "[corridor]" in r0["scenario_label"]
    assert r0["kpis"]["pct_cut_off"] == 0.0
    assert r0["kpis"]["worst_ward_name"] == ""

    # BLOCKER 2: step_free=True compares against UNPENALIZED baseline (cuts off node 2 = 400 / 1000 = 40%)
    rs = client.post(
        f"/api/city/{city_id}/evaluate",
        json={"step_free": True, "facility_type": "hospital"},
    ).json()
    assert rs["kpis"]["pct_cut_off"] == 40.0
    assert rs["kpis"]["cut_off_people"] == 400.0
    assert rs["kpis"]["worst_ward_name"] == "Zulu Ward"

    # dry_flyover stays DRY at stage_m=6.0m; river_bridge way:999999 floods; hospital:lo floods
    rf = client.post(
        f"/api/city/{city_id}/evaluate",
        json={"stage_m": 6.0, "facility_type": "hospital"},
    ).json()
    assert "way:999999" in rf["blocked_bridge_ids"]
    assert "way:300" not in rf["blocked_bridge_ids"]
    assert any(u["facility_id"] == "hospital:lo" for u in rf["unreachable_facilities"])

    # Empty facility pool does NOT silently fall back to hospitals
    rm = client.post(
        f"/api/city/{city_id}/evaluate",
        json={"discharge_cusecs": 0, "facility_type": "market"},
    ).json()
    assert rm["kpis"]["baseline_mean_s"] == 0.0
    assert all(h["nearest_facility_id"] is None for h in rm["all_hexes"])

    # BLOCKER 1: Grand Alpha Bridge (way:999999, >40th lexicographically) IS ranked #1
    # and blocking it cascades to bus pattern -> cuts off 600 / 1000 = 60%!
    crit = client.get(f"/api/city/{city_id}/criticality").json()
    assert crit["bridges"][0]["bridge_id"] == "way:999999"
    assert crit["bridges"][0]["cut_off_pct_if_closed"] == 60.0
    assert crit["bridges"][0]["people_affected"] == 600.0

    # Auth on POST /assumptions + unpublished assumption edit does NOT leak to /citizen/closures
    monkeypatch.setenv("ANVEXA_ADMIN_TOKEN", "sec-tok")
    cur_assump = client.get(f"/api/city/{city_id}/assumptions").json()
    expected_hash = api_main.load_assumptions(api_main.DEFAULT_ASSUMPTIONS_PATH).config_hash()
    walk = cur_assump["assumptions"]["walk_speed_mps"]
    assert client.post(
        f"/api/city/{city_id}/assumptions",
        json={"assumptions": {"walk_speed_mps": {**walk, "value": 1.5}}},
    ).status_code == 401
    upd = client.post(
        f"/api/city/{city_id}/assumptions",
        json={"assumptions": {"walk_speed_mps": {**walk, "value": 1.5}}},
        headers={"X-Admin-Token": "sec-tok"},
    ).json()
    assert upd["assumptions_hash"] != expected_hash
    c_unpub = client.get(f"/api/city/{city_id}/citizen/closures").json()
    assert c_unpub["assumptions_hash"] == expected_hash

    # After publish with stage_m=6.0, flooded hospital:lo is excluded from open_facilities
    pub = client.post(
        f"/api/city/{city_id}/publish",
        json={"stage_m": 6.0, "blocked_bridge_ids": ["way:999999"]},
        headers={"X-Admin-Token": "sec-tok"},
    )
    assert pub.status_code == 200
    c_pub = client.get(f"/api/city/{city_id}/citizen/closures").json()
    assert c_pub["assumptions_hash"] == upd["assumptions_hash"]
    open_ids = {f["id"] for f in c_pub["open_facilities"]}
    assert "hospital:hi" in open_ids
    assert "hospital:lo" not in open_ids
