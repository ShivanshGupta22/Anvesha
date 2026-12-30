"""Integration tests for /api/city/{city_id}/places/search and /api/city/{city_id}/citizen/route."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any
from urllib.parse import quote

from anvexa.api import main as api_main
from anvexa.api.place_search import NominatimProxy
from tests.test_api_live import _ASGIClient

ADMIN_TOKEN = "route-api-test-admin-secret"
ORIGIN_LAT, ORIGIN_LON = 18.507506, 73.805834  # Sahyadri Hospital (Pune)
DEST_LAT, DEST_LON = 18.521259, 73.855677  # Surya Sahyadri Hospital (Pune)


def _make_isolated_client(tmp_path: Path, monkeypatch: Any) -> _ASGIClient:
    reports_dir = tmp_path / "reports"
    pub_dir = tmp_path / "published"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pub_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(api_main, "REPORTS_DIR", reports_dir, raising=False)
    monkeypatch.setattr(api_main, "PUBLISHED_DIR", pub_dir, raising=False)
    monkeypatch.setenv("ANVEXA_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.delenv("ANVEXA_ALLOW_INSECURE_LOCAL_ADMIN", raising=False)
    monkeypatch.delenv("ANVEXA_RATE_LIMIT_SEARCH_PER_MIN", raising=False)
    monkeypatch.delenv("ANVEXA_RATE_LIMIT_COMPUTE_PER_MIN", raising=False)
    monkeypatch.setenv("ANVEXA_ENABLE_EXTERNAL_GEOCODE", "0")
    api_main.app.state.rate_limiter._buckets.clear()
    return _ASGIClient(api_main.app)


def _reset_published(monkeypatch: Any, city_id: str = "pune") -> None:
    store = api_main.app.state.stores[city_id]
    monkeypatch.setattr(store, "published", api_main.PublishedState())


def test_places_search_validation_rejects_bad_queries(tmp_path: Path, monkeypatch: Any) -> None:
    client = _make_isolated_client(tmp_path, monkeypatch)

    # Missing q
    assert client.request("GET", "/api/city/pune/places/search").status_code == 422

    # Empty, whitespace-only, 1-char, padded 1-char, and >120-char queries
    bad_queries = ["", "   ", "a", " a ", "x" * 121]
    for q in bad_queries:
        resp = client.request("GET", f"/api/city/pune/places/search?q={quote(q, safe='')}")
        assert resp.status_code == 422, f"Expected 422 for q={q!r}, got {resp.status_code}"

    # Out-of-range limit
    assert client.request("GET", "/api/city/pune/places/search?q=Sahyadri&limit=0").status_code == 422
    assert client.request("GET", "/api/city/pune/places/search?q=Sahyadri&limit=16").status_code == 422

    # Unknown city
    assert client.request("GET", "/api/city/unknown_city/places/search?q=Sahyadri").status_code == 404


def test_places_search_local_pune_matches_have_status_booleans(tmp_path: Path, monkeypatch: Any) -> None:
    client = _make_isolated_client(tmp_path, monkeypatch)
    _reset_published(monkeypatch, "pune")

    for term in ("Sahyadri", "Swargate", "Shivaji"):
        resp = client.request("GET", f"/api/city/pune/places/search?q={quote(term)}&limit=8")
        assert resp.status_code == 200, f"Failed for term={term!r}: {resp.content!r}"
        body = resp.json()
        assert body["city_id"] == "pune"
        assert body["external_status"] == "skipped"
        assert len(body["results"]) >= 1, f"Expected local matches for {term!r}"
        for item in body["results"]:
            assert item["source"] == "local"
            assert isinstance(item["in_red_zone"], bool)
            assert isinstance(item["is_closed_or_flooded"], bool)
            assert "lat" in item and "lon" in item


def test_places_search_nominatim_fallback_and_lock_released(tmp_path: Path, monkeypatch: Any) -> None:
    client = _make_isolated_client(tmp_path, monkeypatch)
    _reset_published(monkeypatch, "pune")
    store = api_main.app.state.stores["pune"]
    monkeypatch.setenv("ANVEXA_ENABLE_EXTERNAL_GEOCODE", "1")

    calls: list[str] = []
    lock_free_from_other_thread: list[bool] = []

    def fake_fetch(url: str, _timeout: float, _headers: dict[str, str]) -> bytes:
        calls.append(url)
        # Verify store.lock is NOT held during outbound Nominatim HTTP fetch
        def probe() -> None:
            acquired = store.lock.acquire(blocking=False)
            if acquired:
                store.lock.release()
            lock_free_from_other_thread.append(acquired)

        t = threading.Thread(target=probe)
        t.start()
        t.join(timeout=2.0)

        payload = [
            {
                "place_id": 9001,
                "name": "ZzzMockLandmark99",
                "display_name": "ZzzMockLandmark99, Deccan, Pune, India",
                "lat": "18.5165",
                "lon": "73.8415",
            },
            {
                "place_id": 9002,
                "name": "Outside City Point",
                "display_name": "Outside City Point, Delhi, India",
                "lat": "28.6139",
                "lon": "77.2090",
            },
        ]
        return json.dumps(payload).encode("utf-8")

    mock_proxy = NominatimProxy(fetch_fn=fake_fetch, min_interval_s=0.0)
    orig_proxy = api_main.app.state.nominatim_proxy
    api_main.app.state.nominatim_proxy = mock_proxy
    try:
        resp = client.request("GET", "/api/city/pune/places/search?q=ZzzMockLandmark99&limit=5")
        assert resp.status_code == 200
        body = resp.json()
        assert body["external_status"] == "ok"
        assert len(calls) == 1
        assert lock_free_from_other_thread == [True]
        assert len(body["results"]) == 1
        assert body["results"][0]["source"] == "osm"
        assert body["results"][0]["name"] == "ZzzMockLandmark99"
        assert isinstance(body["results"][0]["in_red_zone"], bool)
        assert isinstance(body["results"][0]["is_closed_or_flooded"], bool)

        # Disabling external geocode via env var skips Nominatim fallback completely
        monkeypatch.setenv("ANVEXA_ENABLE_EXTERNAL_GEOCODE", "0")
        resp_off = client.request("GET", "/api/city/pune/places/search?q=AnotherUnknownXYZ&limit=5")
        assert resp_off.status_code == 200
        assert resp_off.json()["external_status"] == "skipped"
        assert resp_off.json()["results"] == []
        assert len(calls) == 1
    finally:
        api_main.app.state.nominatim_proxy = orig_proxy


def test_citizen_route_rejects_out_of_city_coordinates(tmp_path: Path, monkeypatch: Any) -> None:
    client = _make_isolated_client(tmp_path, monkeypatch)

    bad_origin = client.request(
        "POST",
        "/api/city/pune/citizen/route",
        json_body={
            "origin_lat": 28.6,
            "origin_lon": 77.2,
            "dest_lat": DEST_LAT,
            "dest_lon": DEST_LON,
        },
    )
    assert bad_origin.status_code == 400

    bad_dest = client.request(
        "POST",
        "/api/city/pune/citizen/route",
        json_body={
            "origin_lat": ORIGIN_LAT,
            "origin_lon": ORIGIN_LON,
            "dest_lat": 28.6,
            "dest_lon": 77.2,
        },
    )
    assert bad_dest.status_code == 400

    unknown_city = client.request(
        "POST",
        "/api/city/no_such_city/citizen/route",
        json_body={
            "origin_lat": ORIGIN_LAT,
            "origin_lon": ORIGIN_LON,
            "dest_lat": DEST_LAT,
            "dest_lon": DEST_LON,
        },
    )
    assert unknown_city.status_code == 404


def test_citizen_route_returns_503_when_live_bundle_missing(tmp_path: Path, monkeypatch: Any) -> None:
    client = _make_isolated_client(tmp_path, monkeypatch)
    store = api_main.app.state.stores["pune"]
    monkeypatch.setattr(store, "live_bundle", None)

    resp = client.request(
        "POST",
        "/api/city/pune/citizen/route",
        json_body={
            "origin_lat": ORIGIN_LAT,
            "origin_lon": ORIGIN_LON,
            "dest_lat": DEST_LAT,
            "dest_lon": DEST_LON,
        },
    )
    assert resp.status_code == 503


def test_citizen_route_valid_pune_walk_transit_and_vehicle(tmp_path: Path, monkeypatch: Any) -> None:
    client = _make_isolated_client(tmp_path, monkeypatch)
    _reset_published(monkeypatch, "pune")

    for mode in ("walk_transit", "vehicle"):
        resp = client.request(
            "POST",
            "/api/city/pune/citizen/route",
            json_body={
                "origin_lat": ORIGIN_LAT,
                "origin_lon": ORIGIN_LON,
                "dest_lat": DEST_LAT,
                "dest_lon": DEST_LON,
                "travel_mode": mode,
                "profile": "fastest",
            },
        )
        assert resp.status_code == 200, f"mode={mode} failed: {resp.content!r}"
        body = resp.json()
        assert body["status"] == "ok"
        assert body["found"] is True
        assert body["reached_destination"] is True
        assert body["travel_mode"] == mode
        assert len(body["path"]) >= 2
        assert len(body["legs"]) >= 1
        assert all(isinstance(leg["coords"], list) for leg in body["legs"])
        assert body["privacy_note"] == "Coordinates are not stored or logged."


def test_citizen_route_respects_published_red_zones_and_override_open_bridges(
    tmp_path: Path, monkeypatch: Any
) -> None:
    client = _make_isolated_client(tmp_path, monkeypatch)
    store = api_main.app.state.stores["pune"]

    # Pick a real Pune hex zone whose center is inside Pune's bbox_full
    dest_hex = store.hexes[len(store.hexes) // 2]
    hx_lon, hx_lat = dest_hex.center

    # Pick two real bridge IDs: one kept closed, one overridden open
    b_closed = store.bridges[0].id
    b_override = store.bridges[1].id

    pub = client.request(
        "POST",
        "/api/city/pune/publish",
        headers={"X-Admin-Token": ADMIN_TOKEN},
        json_body={
            "discharge_cusecs": 0,
            "stage_m": 0.0,
            "blocked_bridge_ids": [b_closed],
            "override_open_bridge_ids": [b_override],
            "cut_off_hex_ids": [dest_hex.hex_id],
            "cut_off_wards": [dest_hex.ward],
            "approved_shuttles": [],
            "advisory_note": "Red-zone API test advisory",
        },
    )
    assert pub.status_code == 200

    blocked = client.request(
        "POST",
        "/api/city/pune/citizen/route",
        json_body={
            "origin_lat": ORIGIN_LAT,
            "origin_lon": ORIGIN_LON,
            "dest_lat": hx_lat,
            "dest_lon": hx_lon,
            "allow_red_zone": False,
        },
    )
    assert blocked.status_code == 200
    b_body = blocked.json()
    assert b_body["status"] == "confirm_red_zone"
    assert b_body["requires_confirmation"] is True
    assert b_body["dest_in_red_zone"] is True
    assert b_body["red_zone_context"] is not None
    assert b_body["closed_bridge_count"] == 1
    assert b_body["override_open_count"] == 1

    allowed = client.request(
        "POST",
        "/api/city/pune/citizen/route",
        json_body={
            "origin_lat": ORIGIN_LAT,
            "origin_lon": ORIGIN_LON,
            "dest_lat": hx_lat,
            "dest_lon": hx_lon,
            "allow_red_zone": True,
        },
    )
    assert allowed.status_code == 200
    a_body = allowed.json()
    assert a_body["status"] in ("ok", "partial")
    assert a_body["requires_confirmation"] is False
    assert a_body["dest_in_red_zone"] is True
    assert a_body["closed_bridge_count"] == 1
    assert a_body["override_open_count"] == 1

    # Also reset published state cleanly
    _reset_published(monkeypatch, "pune")


def test_rate_limiter_enforces_429_on_search_and_citizen_route(tmp_path: Path, monkeypatch: Any) -> None:
    client = _make_isolated_client(tmp_path, monkeypatch)
    _reset_published(monkeypatch, "pune")

    try:
        monkeypatch.setenv("ANVEXA_RATE_LIMIT_SEARCH_PER_MIN", "2")
        api_main.app.state.rate_limiter._buckets.clear()
        for _ in range(2):
            ok = client.request("GET", "/api/city/pune/places/search?q=Sahyadri")
            assert ok.status_code == 200
        limited = client.request("GET", "/api/city/pune/places/search?q=Sahyadri")
        assert limited.status_code == 429
        assert limited.headers.get("retry-after") is not None
        assert limited.headers.get("x-request-id") is not None

        monkeypatch.setenv("ANVEXA_RATE_LIMIT_COMPUTE_PER_MIN", "1")
        api_main.app.state.rate_limiter._buckets.clear()
        r_ok = client.request(
            "POST",
            "/api/city/pune/citizen/route",
            json_body={
                "origin_lat": ORIGIN_LAT,
                "origin_lon": ORIGIN_LON,
                "dest_lat": DEST_LAT,
                "dest_lon": DEST_LON,
            },
        )
        assert r_ok.status_code == 200
        r_limited = client.request(
            "POST",
            "/api/city/pune/citizen/route",
            json_body={
                "origin_lat": ORIGIN_LAT,
                "origin_lon": ORIGIN_LON,
                "dest_lat": DEST_LAT,
                "dest_lon": DEST_LON,
            },
        )
        assert r_limited.status_code == 429
        assert r_limited.headers.get("retry-after") is not None
    finally:
        api_main.app.state.rate_limiter._buckets.clear()


def test_request_logs_omit_raw_query_and_coordinates(tmp_path: Path, monkeypatch: Any, caplog: Any) -> None:
    client = _make_isolated_client(tmp_path, monkeypatch)
    _reset_published(monkeypatch, "pune")

    secret_query = "UniqueSecretPlaceXYZ"
    with caplog.at_level(logging.INFO, logger="anvexa.api.main"):
        s_resp = client.request("GET", f"/api/city/pune/places/search?q={secret_query}&limit=5")
        assert s_resp.status_code == 200
        r_resp = client.request(
            "POST",
            "/api/city/pune/citizen/route",
            json_body={
                "origin_lat": ORIGIN_LAT,
                "origin_lon": ORIGIN_LON,
                "dest_lat": DEST_LAT,
                "dest_lon": DEST_LON,
            },
        )
        assert r_resp.status_code == 200

    log_text = caplog.text
    assert "http_request" in log_text
    assert "/api/city/pune/places/search" in log_text
    assert "/api/city/pune/citizen/route" in log_text
    assert secret_query not in log_text
    for coord in (str(ORIGIN_LAT), str(ORIGIN_LON), str(DEST_LAT), str(DEST_LON)):
        assert coord not in log_text
