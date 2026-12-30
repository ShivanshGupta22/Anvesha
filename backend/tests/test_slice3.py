"""Tests for Slice 3: T14B calibration, T24B arterial/transit criticality, T29 presets, T38 phone pack."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from anvexa.api.main import PRESETS_DIR, create_app
from tests.test_api import _ASGIClient
from anvexa.config import CityProfile, load_city_profile
from anvexa.flood.calibrate import calibrate_snapshot
from anvexa.flood.scenarios import fit_monotone_calibration_curve
from anvexa.graph.csr_engine import build_view_weights, compile_csr_bundle
from anvexa.graph.multimodal import EdgeFlag, ModeView, TransitPattern, build_multimodal_graph
from anvexa.metrics.criticality import rank_arterial_and_transit_criticality
from anvexa.phone_pack import export_phone_pack

REPO_ROOT = Path(__file__).resolve().parents[2]
PUNE_SNAP = REPO_ROOT / "data" / "snapshots" / "pune"
PUNE_PROFILE = REPO_ROOT / "backend" / "config" / "cities" / "pune.yaml"


def test_monotone_calibration_curve_no_decrease() -> None:
    d, s = fit_monotone_calibration_curve([18000, 40000, 30000, 60000], [2.1, 3.8, 4.9, 6.2])
    assert np.all(np.diff(d) >= 0)
    assert np.all(np.diff(s) >= 0)
    assert s[1] == pytest.approx(4.9)
    assert s[2] == pytest.approx(4.9)


def test_t24b_arterial_and_transit_criticality() -> None:
    # Simple 4-node corridor with one bridge way (excluded), one arterial way, one bus pattern.
    street_edges = [
        {"u": 0, "v": 1, "len_m": 200.0, "walk_s": 160.0, "vehicle_s": 30.0, "osm_way_id": 101},
        {
            "u": 1,
            "v": 2,
            "len_m": 150.0,
            "walk_s": 120.0,
            "vehicle_s": 25.0,
            "osm_way_id": 202,
            "flags": int(EdgeFlag.RIVER_BRIDGE),
        },
        {"u": 2, "v": 3, "len_m": 300.0, "walk_s": 240.0, "vehicle_s": 40.0, "osm_way_id": 303},
    ]
    pat = TransitPattern(
        route_pattern_id=7,
        stop_nodes=[0, 2, 3],
        ride_times_s=[60.0, 50.0],
        headway_s=600.0,
        is_metro=False,
    )
    el = build_multimodal_graph(4, street_edges, transit_patterns=[pat])
    bundle = compile_csr_bundle(el)
    base_w = build_view_weights(bundle, ModeView.WALK_TRANSIT, reverse=False)
    res = rank_arterial_and_transit_criticality(
        bundle,
        facility_nodes=[3],
        hex_nodes=np.array([0], dtype=np.int32),
        hex_pop=np.array([1000.0], dtype=np.float64),
        base_edge_weights=base_w,
        limit_s=1800.0,
    )
    art_ids = {r.group_id for r in res["arterials"]}
    assert "way:202" not in art_ids  # river bridge excluded from arterial list
    assert {"way:101", "way:303"} == art_ids
    assert any(r.group_id == "pattern:7" for r in res["transit_patterns"])


@pytest.mark.skipif(not (PUNE_SNAP / "graph.npz").is_file(), reason="Real Pune corridor snapshot not compiled")
def test_t14b_calibrate_real_corridor_without_mutating_manifest() -> None:
    profile: CityProfile = load_city_profile(PUNE_PROFILE)
    res = calibrate_snapshot(PUNE_SNAP, profile, update_manifest=False)
    stages = res["curve"]["stages_m"]
    discharges = res["curve"]["discharges"]
    assert len(discharges) >= 2
    assert all(b >= a for a, b in zip(stages, stages[1:]))
    assert res["river_bridges_total"] > 0


@pytest.mark.skipif(not (PUNE_SNAP / "graph.npz").is_file(), reason="Real Pune corridor snapshot not compiled")
def test_t38_phone_pack_chunk_limit_and_edge_map_roundtrip(tmp_path: Path) -> None:
    # Force multiple chunks with a tight 300 KB cap to verify chunking & edge-ID mapping
    cap = 300 * 1024
    manifest = export_phone_pack(PUNE_SNAP, tmp_path / "pack", max_chunk_bytes=cap, compress=True)
    assert manifest["nodes_count"] > 0
    assert manifest["edges_count"] > 0
    assert manifest["facilities_count"] > 0
    assert manifest["total_bytes"] > 0
    assert len(manifest["files"]["edge_chunks"]) == len(manifest["files"]["edge_map_chunks"])

    total_edges_seen = 0
    total_map_seen = 0
    for ec, mc in zip(manifest["files"]["edge_chunks"], manifest["files"]["edge_map_chunks"]):
        assert ec["bytes"] <= cap
        assert mc["bytes"] <= cap
        e_data = json.loads(gzip.decompress((tmp_path / "pack" / ec["file"]).read_bytes()).decode("utf-8"))
        m_data = json.loads(gzip.decompress((tmp_path / "pack" / mc["file"]).read_bytes()).decode("utf-8"))
        assert e_data["offset"] == m_data["offset"]
        assert len(e_data["edges"]) == len(m_data["ids"])
        total_edges_seen += len(e_data["edges"])
        total_map_seen += len(m_data["ids"])
    assert total_edges_seen == manifest["edges_count"]
    assert total_map_seen == manifest["edges_count"]


@pytest.mark.skipif(not (PRESETS_DIR / "pune" / "index.json").is_file(), reason="Pune presets not pre-baked")
def test_t29_api_serves_prebaked_and_falls_back_live() -> None:
    app = create_app()
    client = _ASGIClient(app)

    # Matching preset serves data_mode="prebaked"
    pb = client.post(
        "/api/city/pune/evaluate",
        json={"discharge_cusecs": 40000, "facility_type": "hospital", "mode": "prebaked"},
    )
    assert pb.status_code == 200
    assert pb.json()["data_mode"] == "prebaked"
    assert pb.json()["is_synthetic"] is False

    # Non-preset discharge with mode="prebaked" honestly computes live CSR
    lv = client.post(
        "/api/city/pune/evaluate",
        json={"discharge_cusecs": 41234, "facility_type": "hospital", "mode": "prebaked"},
    )
    assert lv.status_code == 200
    assert lv.json()["data_mode"] == "live"

    # Pre-baked criticality serves data_mode="prebaked"
    cr = client.get("/api/city/pune/criticality?mode=prebaked")
    assert cr.status_code == 200
    assert cr.json()["data_mode"] == "prebaked"
    assert len(cr.json()["bridges"]) > 0
