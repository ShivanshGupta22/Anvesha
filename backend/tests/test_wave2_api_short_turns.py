"""Wave 2: Verify T21 bus short-turn extensions are wired into live recovery API."""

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
from anvexa.api.schemas import PlanComparison
from anvexa.config import CityProfile, save_city_profile
from anvexa.graph.csr_engine import compile_csr_bundle
from anvexa.graph.multimodal import EdgeFlag, EdgeLayer, TransitPattern, build_multimodal_graph


class _Response:
    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        self.content = body

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


class _ASGIClient:
    def __init__(self, app: Any) -> None:
        self.app = app

    def post(self, url: str, json_body: Any = None) -> _Response:
        parsed = urlsplit(url)
        body = json.dumps(json_body or {}).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("latin-1")),
        ]
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": parsed.path,
            "raw_path": parsed.path.encode("latin-1"),
            "query_string": parsed.query.encode("latin-1"),
            "headers": headers,
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }
        status_code = 500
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
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    done.set()

        anyio.run(lambda: self.app(scope, receive, send))
        return _Response(status_code, b"".join(chunks))


def _write_short_turn_snapshot(tmp_path: Path) -> tuple[Path, Path, int]:
    """Create a mini live snapshot with a BUS_RIDE segment over way:1001 and a parallel open road detour."""
    city_id = "shortturncity"
    cities_dir = tmp_path / "cities"
    snaps_dir = tmp_path / "snapshots"
    snap_dir = snaps_dir / city_id
    snap_dir.mkdir(parents=True)

    profile = CityProfile(
        id=city_id,
        name="Short Turn City",
        bbox_full=(0.0, 0.0, 0.1, 0.1),
        bbox_corridor=(0.0, 0.0, 0.06, 0.06),
        population_source="SyntheticTest",
        population_year=2025,
        showcase_event="Test bus short-turn detour",
    )
    save_city_profile(profile, cities_dir / f"{city_id}.yaml")

    # Nodes:
    # 0 -> 1: direct bridge way 1001 (300 m, vehicle + walk, hand 1.5 m), carried by bus pattern 1
    # 0 -> 2 -> 1: open road detour way 2001 + 2002 (400 m + 400 m = 800 m <= 1500 m default max_detour_m)
    node_xy = np.array(
        [
            [0.0, 0.0],
            [300.0, 0.0],
            [150.0, 300.0],
        ],
        dtype=np.float64,
    )
    street_edges = [
        {
            "u": 0,
            "v": 1,
            "walk_s": 250.0,
            "vehicle_s": 100.0,
            "len_m": 300.0,
            "osm_way_id": 1001,
            "hand_m": 1.5,
            "oneway": True,
            "flags": int(EdgeFlag.BRIDGE | EdgeFlag.RIVER_BRIDGE),
        },
        {
            "u": 0,
            "v": 2,
            "walk_s": 350.0,
            "vehicle_s": 140.0,
            "len_m": 400.0,
            "osm_way_id": 2001,
            "hand_m": 12.0,
            "oneway": True,
        },
        {
            "u": 2,
            "v": 1,
            "walk_s": 350.0,
            "vehicle_s": 140.0,
            "len_m": 400.0,
            "osm_way_id": 2002,
            "hand_m": 12.0,
            "oneway": True,
        },
    ]
    # Road edge 0 is the direct 0 -> 1 bridge (way 1001).
    bus_pat = TransitPattern(
        route_pattern_id=1,
        stop_nodes=[0, 1],
        ride_times_s=[90.0],
        headway_s=60.0,
        is_metro=False,
        seg_road_edges=[[0]],
    )
    bundle = compile_csr_bundle(
        build_multimodal_graph(3, street_edges, transit_patterns=[bus_pat], node_xy=node_xy)
    )
    bus_eid = int(np.flatnonzero(bundle.layer == int(EdgeLayer.BUS_RIDE))[0])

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
            {
                "hex_idx": 0,
                "hex_id": h3.latlng_to_cell(0.01, 0.01, 8),
                "lon": 0.01,
                "lat": 0.01,
                "pop": 500.0,
                "snap_node_id": 0,
                "ward_id": "w1",
                "ward_name": "Ward One",
            }
        ]
    )
    hex_df.to_parquet(snap_dir / "hexes.parquet", index=False)

    fac_df = pd.DataFrame(
        [
            {
                "facility_id": "hospital:1",
                "type": "hospital",
                "name": "Central Hospital",
                "lon": 0.02,
                "lat": 0.01,
                "node_id": 1,
                "hand_m": 15.0,
            }
        ]
    )
    fac_df.to_parquet(snap_dir / "facilities.parquet", index=False)

    eid_br = int(np.flatnonzero(bundle.osm_way_id == 1001)[0])
    br_df = pd.DataFrame(
        [
            {
                "edge_id": eid_br,
                "osm_way_id": 1001,
                "name": "Direct Bridge",
                "cls": "river_bridge",
                "lon": 0.015,
                "lat": 0.01,
                "hand_m": 1.5,
            }
        ]
    )
    br_df.to_parquet(snap_dir / "bridges.parquet", index=False)
    (snap_dir / "wards.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8"
    )
    (snap_dir / "tag_coverage.json").write_text(
        json.dumps({"highway_ways": 3}), encoding="utf-8"
    )
    (snap_dir / "manifest.json").write_text(
        json.dumps(
            {
                "city_id": city_id,
                "city_name": "Short Turn City",
                "mode": "corridor",
                "is_synthetic": False,
                "assumptions_hash": "abcdef0123456789",
                "data_year": 2025,
                "counts": {"nodes": bundle.n_nodes, "edges": bundle.n_edges},
                "crs_epsg": 32631,
            }
        ),
        encoding="utf-8",
    )
    return cities_dir, snaps_dir, bus_eid


def test_plan_comparison_short_turn_defaults_to_zero() -> None:
    plan = PlanComparison(
        plan_id="C",
        name="Plan C",
        description="Default compatibility check",
        pct_cut_off=10.0,
        people_restored=100.0,
        mean_time_s=600.0,
        crowding_max_ratio=0.5,
        crowding_flag="green",
        shuttle_count=1,
        shuttles=[],
    )
    assert plan.short_turn_extensions_count == 0


def test_recover_live_populates_short_turn_extensions_on_plan_c_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cities_dir, snaps_dir, bus_eid = _write_short_turn_snapshot(tmp_path)
    monkeypatch.setattr(api_main, "CITIES_DIR", cities_dir)
    monkeypatch.setattr(api_main, "SNAPSHOTS_DIR", snaps_dir)
    monkeypatch.setattr(api_main, "PUBLISHED_DIR", tmp_path / "published")

    client = _ASGIClient(api_main.create_app())

    # 1. Unblocked baseline: no blocked BUS_RIDE -> all plans report 0.
    r_base = client.post(
        "/api/city/shortturncity/recover",
        json_body={"discharge_cusecs": 0, "shuttle_k": 2},
    )
    assert r_base.status_code == 200
    plans_base = {p["plan_id"]: p for p in r_base.json()["plans"]}
    assert plans_base["A"]["short_turn_extensions_count"] == 0
    assert plans_base["B"]["short_turn_extensions_count"] == 0
    assert plans_base["C"]["short_turn_extensions_count"] == 0

    # 2. Direct BUS_RIDE block with open road detour (0 -> 2 -> 1): Plan C >= 1, A & B == 0.
    r_bus = client.post(
        "/api/city/shortturncity/recover",
        json_body={"blocked_edge_ids": [str(bus_eid)], "shuttle_k": 2},
    )
    assert r_bus.status_code == 200
    plans_bus = {p["plan_id"]: p for p in r_bus.json()["plans"]}
    assert plans_bus["A"]["short_turn_extensions_count"] == 0
    assert plans_bus["B"]["short_turn_extensions_count"] == 0
    assert plans_bus["C"]["short_turn_extensions_count"] >= 1

    # 3. Road bridge way:1001 block (cascades to BUS_RIDE) with open detour: Plan C >= 1, A & B == 0.
    r_br = client.post(
        "/api/city/shortturncity/recover",
        json_body={"blocked_bridge_ids": ["way:1001"], "shuttle_k": 2},
    )
    assert r_br.status_code == 200
    plans_br = {p["plan_id"]: p for p in r_br.json()["plans"]}
    assert plans_br["A"]["short_turn_extensions_count"] == 0
    assert plans_br["B"]["short_turn_extensions_count"] == 0
    assert plans_br["C"]["short_turn_extensions_count"] >= 1

    # 4. Bridge AND detour road blocked: open scenario vehicle graph has no detour -> Plan C == 0.
    r_none = client.post(
        "/api/city/shortturncity/recover",
        json_body={"blocked_bridge_ids": ["way:1001", "way:2001"], "shuttle_k": 2},
    )
    assert r_none.status_code == 200
    plans_none = {p["plan_id"]: p for p in r_none.json()["plans"]}
    assert plans_none["A"]["short_turn_extensions_count"] == 0
    assert plans_none["B"]["short_turn_extensions_count"] == 0
    assert plans_none["C"]["short_turn_extensions_count"] == 0
