"""Tests for local-first place search and cached Nominatim proxy."""

from __future__ import annotations

import io
import json
import logging
import math
import urllib.error
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import h3
import numpy as np
import pytest

from anvexa.api.place_search import (
    LocalPlaceEntry,
    LocalPlaceIndex,
    NominatimProxy,
    build_local_place_index,
    search_city_places,
)
from anvexa.api.schemas import BridgeItem, FacilityItem, HexZone, PlaceSearchResponse

BBOX_FULL: tuple[float, float, float, float] = (73.75, 18.45, 73.95, 18.60)


def _make_hex_polygon(lon: float, lat: float, delta: float = 0.004) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for k in range(6):
        ang = math.radians(60 * k + 30)
        pts.append((lon + delta * math.cos(ang), lat + delta * math.sin(ang)))
    pts.append(pts[0])
    return pts


def _make_live_bundle(
    *,
    facilities: list[FacilityItem] | None = None,
    bridges: list[BridgeItem] | None = None,
    metro_stations: list[dict] | None = None,
    wards_geojson: dict | None = None,
    hex_ids: list[str] | None = None,
    hex_wards: list[str] | None = None,
    hex_zones: list[HexZone] | None = None,
    flood_hand_m: np.ndarray | None = None,
    bridge_edge_ids: dict[str, list[int]] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        facilities=facilities or [],
        bridges=bridges or [],
        metro_stations=metro_stations or [],
        wards_geojson=wards_geojson or {},
        hex_ids=hex_ids or [],
        hex_wards=hex_wards or [],
        hex_zones=hex_zones or [],
        flood_hand_m=flood_hand_m if flood_hand_m is not None else np.empty(0, dtype=np.float32),
        bridge_edge_ids=bridge_edge_ids or {},
    )


def test_local_ranking_prefix_beats_word_start_beats_substring() -> None:
    facilities = [
        FacilityItem(id="f3", name="Decentralized Clinic", type="hospital", lon=73.84, lat=18.52),
        FacilityItem(id="f2", name="City Central Market", type="market", lon=73.85, lat=18.53),
        FacilityItem(id="f1", name="Central Hospital", type="hospital", lon=73.86, lat=18.54),
        FacilityItem(id="f4", name="Unrelated Shelter", type="shelter", lon=73.87, lat=18.55),
    ]
    index = build_local_place_index(None, fallback_facilities=facilities)

    resp = search_city_places(
        "testcity",
        "  CENTRAL ",
        limit=8,
        bbox_full=BBOX_FULL,
        index=index,
        cut_off_hex_ids=set(),
        open_facility_ids=None,
        closed_station_ids=set(),
        closed_ug_metro_names=set(),
        stage_m=0.0,
        live=None,
        nominatim=None,
        enable_external=False,
    )

    assert isinstance(resp, PlaceSearchResponse)
    assert [r.name for r in resp.results] == [
        "Central Hospital",
        "City Central Market",
        "Decentralized Clinic",
    ]
    assert all(r.source == "local" for r in resp.results)


def test_empty_query_returns_empty_and_skips_external() -> None:
    calls: list[str] = []
    proxy = NominatimProxy(fetch_fn=lambda url, *_: calls.append(url) or "[]")
    index = build_local_place_index(
        None,
        fallback_facilities=[FacilityItem(id="f1", name="Alpha Hospital", type="hospital", lon=73.85, lat=18.52)],
    )

    resp = search_city_places(
        "testcity",
        "   ",
        limit=8,
        bbox_full=BBOX_FULL,
        index=index,
        cut_off_hex_ids=set(),
        open_facility_ids=None,
        closed_station_ids=set(),
        closed_ug_metro_names=set(),
        stage_m=0.0,
        live=None,
        nominatim=proxy,
        enable_external=True,
    )

    assert resp.results == []
    assert resp.external_status == "skipped"
    assert calls == []


def test_bridge_deduplication_within_150m_keeps_farther_same_name() -> None:
    bridges = [
        BridgeItem(
            id="way:101",
            name="River Crossing",
            kind="river_bridge",
            lon=73.8500,
            lat=18.5200,
            discharge_threshold=20000,
            baseline_cut_off_pct=1.0,
        ),
        # ~35 m north of way:101 -> should be deduplicated
        BridgeItem(
            id="way:102",
            name="  river   crossing ",
            kind="river_bridge",
            lon=73.8500,
            lat=18.5203,
            discharge_threshold=20000,
            baseline_cut_off_pct=1.0,
        ),
        # ~550 m north of way:101 -> should remain distinct
        BridgeItem(
            id="way:103",
            name="River Crossing",
            kind="river_bridge",
            lon=73.8500,
            lat=18.5250,
            discharge_threshold=20000,
            baseline_cut_off_pct=1.0,
        ),
    ]
    index = build_local_place_index(None, fallback_bridges=bridges)
    resp = search_city_places(
        "testcity",
        "river crossing",
        limit=8,
        bbox_full=BBOX_FULL,
        index=index,
        cut_off_hex_ids=set(),
        open_facility_ids=None,
        closed_station_ids=set(),
        closed_ug_metro_names=set(),
        stage_m=0.0,
        live=None,
        nominatim=None,
        enable_external=False,
    )

    assert len(resp.results) == 2
    assert all(r.kind == "bridge" for r in resp.results)


def test_wards_geojson_indexing_polygon_and_multipolygon() -> None:
    wards_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"Name2": "Kasba Ward", "Name1": "12"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[73.84, 18.51], [73.86, 18.51], [73.86, 18.53], [73.84, 18.53], [73.84, 18.51]]],
                },
            },
            {
                "type": "Feature",
                "properties": {"Name1": "Sangam Ward"},
                "geometry": {
                    "type": "MultiPolygon",
                    "coordinates": [
                        [[[73.88, 18.54], [73.89, 18.54], [73.89, 18.55], [73.88, 18.55], [73.88, 18.54]]],
                    ],
                },
            },
        ],
    }
    live = _make_live_bundle(wards_geojson=wards_geojson)
    index = build_local_place_index(live)

    resp = search_city_places(
        "testcity",
        "ward",
        limit=8,
        bbox_full=BBOX_FULL,
        index=index,
        cut_off_hex_ids=set(),
        open_facility_ids=None,
        closed_station_ids=set(),
        closed_ug_metro_names=set(),
        stage_m=0.0,
        live=live,
        nominatim=None,
        enable_external=False,
    )

    assert len(resp.results) == 2
    by_name = {r.name: r for r in resp.results}
    assert by_name["Kasba Ward"].kind == "ward"
    assert by_name["Kasba Ward"].subtitle == "Ward"
    assert by_name["Kasba Ward"].lon == pytest.approx(73.85, abs=1e-4)
    assert by_name["Kasba Ward"].lat == pytest.approx(18.52, abs=1e-4)
    assert by_name["Sangam Ward"].lon == pytest.approx(73.885, abs=1e-4)
    assert by_name["Sangam Ward"].lat == pytest.approx(18.545, abs=1e-4)


def test_facility_red_zone_h3_and_synthetic_polygon_and_open_status() -> None:
    real_h3 = h3.latlng_to_cell(18.5204, 73.8567, 8)
    other_h3 = h3.latlng_to_cell(18.5800, 73.9200, 8)
    syn_hex_id = "syn_hex_01"
    syn_poly = _make_hex_polygon(73.8100, 18.4900, delta=0.005)

    fac_in_h3_red = FacilityItem(id="fac_h3", name="Alpha Hospital", type="hospital", lon=73.8567, lat=18.5204)
    fac_in_syn_red = FacilityItem(id="fac_syn", name="Alpha Clinic", type="hospital", lon=73.8100, lat=18.4900)
    fac_outside = FacilityItem(id="fac_ok", name="Alpha Market", type="market", lon=73.9200, lat=18.5800)

    live = _make_live_bundle(
        facilities=[fac_in_h3_red, fac_in_syn_red, fac_outside],
        hex_ids=[real_h3, other_h3, syn_hex_id],
        hex_wards=["North Ward", "East Ward", "South Synthetic Ward"],
        hex_zones=[
            HexZone(
                hex_id=syn_hex_id,
                ward="South Synthetic Ward",
                population=500.0,
                center=(73.8100, 18.4900),
                polygon=syn_poly,
                side="south",
                elevation_rank=0,
            ),
        ],
    )
    index = build_local_place_index(live)

    resp = search_city_places(
        "testcity",
        "alpha",
        limit=8,
        bbox_full=BBOX_FULL,
        index=index,
        cut_off_hex_ids={real_h3, syn_hex_id},
        open_facility_ids={"fac_h3", "fac_ok"},  # fac_syn is closed/flooded
        closed_station_ids=set(),
        closed_ug_metro_names=set(),
        stage_m=2.0,
        live=live,
        nominatim=None,
        enable_external=False,
    )

    by_id = {r.id: r for r in resp.results}
    assert by_id["fac_h3"].in_red_zone is True
    assert by_id["fac_h3"].ward == "North Ward"
    assert by_id["fac_h3"].is_closed_or_flooded is False

    assert by_id["fac_syn"].in_red_zone is True
    assert by_id["fac_syn"].ward == "South Synthetic Ward"
    assert by_id["fac_syn"].is_closed_or_flooded is True
    assert by_id["fac_syn"].status_reason == "Closed / flooded"

    assert by_id["fac_ok"].in_red_zone is False
    assert by_id["fac_ok"].is_closed_or_flooded is False


def test_metro_station_closure_matching_by_id_name_stop_name_and_ug_names() -> None:
    metro_stations = [
        {"station_name": "Civil Court Station", "stop_id": "M_CC", "lon": 73.853, "lat": 18.530, "is_underground": True},
        {"stop_name": "Mandai Portal Station", "stop_id": "M_MP", "lon": 73.855, "lat": 18.512, "is_underground": True},
        {"station_name": "Vanaz Station", "stop_id": "M_VZ", "lon": 73.805, "lat": 18.510, "is_underground": False},
        {"station_name": "Garware Station", "stop_id": "M_GW", "lon": 73.839, "lat": 18.511, "is_underground": False},
    ]
    live = _make_live_bundle(metro_stations=metro_stations)
    index = build_local_place_index(live)

    # Match Civil Court Station via closed_ug_metro_names, Mandai Portal Station via stop_name in closed_station_ids,
    # Vanaz Station via stop_id in closed_station_ids, Garware Station remains open.
    resp = search_city_places(
        "testcity",
        "station",
        limit=10,
        bbox_full=BBOX_FULL,
        index=index,
        cut_off_hex_ids=set(),
        open_facility_ids=None,
        closed_station_ids={"M_VZ", "mandai portal station"},
        closed_ug_metro_names={"Civil Court Station"},
        stage_m=3.0,
        live=live,
        nominatim=None,
        enable_external=False,
    )

    by_name = {r.name: r for r in resp.results}
    assert by_name["Civil Court Station"].kind == "metro"
    assert by_name["Civil Court Station"].subtitle == "Metro station"
    assert by_name["Civil Court Station"].is_closed_or_flooded is True
    assert by_name["Civil Court Station"].status_reason is not None
    assert "metro" in by_name["Civil Court Station"].status_reason.lower()

    assert by_name["Mandai Portal Station"].is_closed_or_flooded is True
    assert "metro" in (by_name["Mandai Portal Station"].status_reason or "").lower()

    assert by_name["Vanaz Station"].is_closed_or_flooded is True
    assert "metro" in (by_name["Vanaz Station"].status_reason or "").lower()

    assert by_name["Garware Station"].is_closed_or_flooded is False


def test_bridge_flooded_status_depends_on_stage_m_and_flood_hand_m() -> None:
    bridges = [
        BridgeItem(
            id="way:10",
            name="Low River Bridge",
            kind="river_bridge",
            lon=73.85,
            lat=18.52,
            discharge_threshold=15000,
            baseline_cut_off_pct=2.0,
        ),
        BridgeItem(
            id="way:20",
            name="High Flyover Bridge",
            kind="dry_flyover",
            lon=73.86,
            lat=18.53,
            discharge_threshold=99999,
            baseline_cut_off_pct=0.0,
        ),
    ]
    live = _make_live_bundle(
        bridges=bridges,
        flood_hand_m=np.array([1.2, 5.0, np.nan], dtype=np.float32),
        bridge_edge_ids={"way:10": [0, 1], "way:20": [2]},
    )
    index = build_local_place_index(live)

    dry_resp = search_city_places(
        "testcity",
        "bridge",
        limit=8,
        bbox_full=BBOX_FULL,
        index=index,
        cut_off_hex_ids=set(),
        open_facility_ids=None,
        closed_station_ids=set(),
        closed_ug_metro_names=set(),
        stage_m=0.0,
        live=live,
        nominatim=None,
        enable_external=False,
    )
    assert all(not r.is_closed_or_flooded for r in dry_resp.results)

    flood_resp = search_city_places(
        "testcity",
        "bridge",
        limit=8,
        bbox_full=BBOX_FULL,
        index=index,
        cut_off_hex_ids=set(),
        open_facility_ids=None,
        closed_station_ids=set(),
        closed_ug_metro_names=set(),
        stage_m=1.5,
        live=live,
        nominatim=None,
        enable_external=False,
    )
    by_id = {r.id: r for r in flood_resp.results}
    assert by_id["way:10"].is_closed_or_flooded is True
    assert by_id["way:20"].is_closed_or_flooded is False


def test_nominatim_skipped_when_local_meets_limit_or_disabled() -> None:
    calls: list[str] = []
    proxy = NominatimProxy(fetch_fn=lambda url, *_: calls.append(url) or "[]")
    facilities = [
        FacilityItem(id=f"f{i}", name=f"Alpha Center {i}", type="hospital", lon=73.85 + i * 0.001, lat=18.52)
        for i in range(3)
    ]
    index = build_local_place_index(None, fallback_facilities=facilities)

    resp_full = search_city_places(
        "testcity",
        "alpha",
        limit=2,
        bbox_full=BBOX_FULL,
        index=index,
        cut_off_hex_ids=set(),
        open_facility_ids=None,
        closed_station_ids=set(),
        closed_ug_metro_names=set(),
        stage_m=0.0,
        live=None,
        nominatim=proxy,
        enable_external=True,
    )
    assert len(resp_full.results) == 2
    assert resp_full.external_status == "skipped"
    assert calls == []

    resp_disabled = search_city_places(
        "testcity",
        "alpha",
        limit=8,
        bbox_full=BBOX_FULL,
        index=index,
        cut_off_hex_ids=set(),
        open_facility_ids=None,
        closed_station_ids=set(),
        closed_ug_metro_names=set(),
        stage_m=0.0,
        live=None,
        nominatim=proxy,
        enable_external=False,
    )
    assert len(resp_disabled.results) == 3
    assert resp_disabled.external_status == "skipped"
    assert calls == []


def test_nominatim_bbox_clip_dedup_and_viewbox_params() -> None:
    captured_urls: list[str] = []
    real_h3 = h3.latlng_to_cell(18.5150, 73.8450, 8)
    live = _make_live_bundle(
        facilities=[
            FacilityItem(id="f1", name="Deccan Corner", type="market", lon=73.84104, lat=18.51604),
        ],
        hex_ids=[real_h3],
        hex_wards=["Deccan Ward"],
    )
    index = build_local_place_index(live)

    osm_payload = [
        # Duplicate of local Deccan Corner at same rounded (lat, lon, norm_name)
        {"place_id": 1, "name": "Deccan Corner", "display_name": "Deccan Corner, TestCity", "lat": "18.51601", "lon": "73.84101"},
        # Outside bbox_full (lon > 73.95) -> must be clipped
        {"place_id": 2, "name": "Deccan Far Away", "display_name": "Deccan Far Away, Elsewhere", "lat": "18.52", "lon": "74.50"},
        # Valid inside bbox & inside red-zone H3 cell
        {"place_id": 3, "name": "Deccan Bus Stand", "display_name": "Deccan Bus Stand, TestCity, India", "lat": "18.5150", "lon": "73.8450"},
    ]

    def fake_fetch(url: str, timeout_s: float, headers: dict[str, str]) -> str:
        captured_urls.append(url)
        assert timeout_s == pytest.approx(3.5)
        assert "User-Agent" in headers
        return json.dumps(osm_payload)

    proxy = NominatimProxy(fetch_fn=fake_fetch)
    resp = search_city_places(
        "testcity",
        "deccan",
        limit=8,
        bbox_full=BBOX_FULL,
        index=index,
        cut_off_hex_ids={real_h3},
        open_facility_ids=None,
        closed_station_ids=set(),
        closed_ug_metro_names=set(),
        stage_m=0.0,
        live=live,
        nominatim=proxy,
        enable_external=True,
    )

    assert len(captured_urls) == 1
    parsed = urlparse(captured_urls[0])
    qs = parse_qs(parsed.query)
    # viewbox=west,north,east,south => min_lon,max_lat,max_lon,min_lat
    assert qs["viewbox"] == ["73.75,18.6,73.95,18.45"]
    assert qs["bounded"] == ["1"]
    assert qs["format"] == ["jsonv2"]
    assert qs["limit"] == ["6"]
    assert qs["addressdetails"] == ["0"]

    assert resp.external_status == "ok"
    assert [(r.name, r.source) for r in resp.results] == [
        ("Deccan Corner", "local"),
        ("Deccan Bus Stand", "osm"),
    ]
    osm_item = resp.results[1]
    assert osm_item.kind == "place"
    assert osm_item.in_red_zone is True
    assert osm_item.ward == "Deccan Ward"


def test_nominatim_cache_hit_and_throttle_spacing() -> None:
    now = [100.0]
    sleeps: list[float] = []
    fetch_calls: list[str] = []

    def clock() -> float:
        return now[0]

    def sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    def fake_fetch(url: str, *_) -> str:
        fetch_calls.append(url)
        return json.dumps(
            [{"place_id": 10, "name": "Station Chowk", "display_name": "Station Chowk, City", "lat": "18.52", "lon": "73.85"}]
        )

    proxy = NominatimProxy(
        max_entries=2,
        ttl_s=3600.0,
        min_interval_s=1.0,
        fetch_fn=fake_fetch,
        clock_fn=clock,
        sleep_fn=sleep,
    )

    # 1st call -> outbound fetch
    items1, st1 = proxy.search("cityA", "Station Chowk", BBOX_FULL)
    assert st1 == "ok"
    assert len(items1) == 1
    assert len(fetch_calls) == 1
    assert sleeps == []

    # 2nd identical query with different casing/whitespace -> cache hit, no fetch, no sleep
    now[0] += 0.1
    items2, st2 = proxy.search("cityA", "  station   chowk ", BBOX_FULL)
    assert st2 == "ok"
    assert len(items2) == 1
    assert len(fetch_calls) == 1
    assert sleeps == []

    # 3rd different query only 0.25s after 1st outbound call -> throttles for 0.75s
    now[0] = 100.25
    _, st3 = proxy.search("cityA", "Another Place", BBOX_FULL)
    assert st3 == "ok"
    assert len(fetch_calls) == 2
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(0.75, abs=1e-6)


@pytest.mark.parametrize(
    ("exc_or_payload", "expected_status"),
    [
        (TimeoutError("timed out"), "unavailable"),
        (urllib.error.URLError("DNS lookup failed"), "unavailable"),
        ("{not valid json", "unavailable"),
        ("<html><body>502 Bad Gateway</body></html>", "unavailable"),
        ('{"error": "unexpected object"}', "unavailable"),
        ("42", "unavailable"),
        (urllib.error.HTTPError("https://nominatim.openstreetmap.org/search", 429, "Too Many Requests", {}, io.BytesIO(b"")), "rate_limited"),
    ],
)
def test_nominatim_resilience_never_raises(exc_or_payload: object, expected_status: str) -> None:
    index = build_local_place_index(
        None,
        fallback_facilities=[FacilityItem(id="f1", name="Alpha Hospital", type="hospital", lon=73.85, lat=18.52)],
    )

    def flaky_fetch(url: str, *_) -> str:
        if isinstance(exc_or_payload, BaseException):
            raise exc_or_payload
        return str(exc_or_payload)

    proxy = NominatimProxy(fetch_fn=flaky_fetch, min_interval_s=0.0)

    resp = search_city_places(
        "testcity",
        "alpha",
        limit=8,
        bbox_full=BBOX_FULL,
        index=index,
        cut_off_hex_ids=set(),
        open_facility_ids=None,
        closed_station_ids=set(),
        closed_ug_metro_names=set(),
        stage_m=0.0,
        live=None,
        nominatim=proxy,
        enable_external=True,
    )

    assert resp.external_status == expected_status
    assert [r.id for r in resp.results] == ["f1"]


def test_privacy_raw_query_never_emitted_to_logs(caplog: pytest.LogCaptureFixture) -> None:
    secret_query = "private-patient-address-99421"
    index = build_local_place_index(None)

    def failing_fetch(url: str, *_) -> str:
        raise urllib.error.URLError(f"request failed for {url}")

    proxy = NominatimProxy(fetch_fn=failing_fetch, min_interval_s=0.0)

    with caplog.at_level(logging.DEBUG):
        resp = search_city_places(
            "testcity",
            secret_query,
            limit=8,
            bbox_full=BBOX_FULL,
            index=index,
            cut_off_hex_ids=set(),
            open_facility_ids=None,
            closed_station_ids=set(),
            closed_ug_metro_names=set(),
            stage_m=0.0,
            live=None,
            nominatim=proxy,
            enable_external=True,
        )

    assert resp.external_status == "unavailable"
    for rec in caplog.records:
        assert secret_query not in rec.getMessage()
        assert secret_query not in repr(rec.args)


def test_nominatim_lru_eviction_ttl_expiration_and_errors_not_cached() -> None:
    now = [0.0]
    calls: list[str] = []
    fail_first = [True]

    def clock() -> float:
        return now[0]

    def fetch(url: str, *_) -> str:
        calls.append(url)
        if "retryable" in url and fail_first[0]:
            fail_first[0] = False
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, io.BytesIO(b""))
        return json.dumps([{"place_id": len(calls), "name": "Result", "lat": "18.52", "lon": "73.85"}])

    proxy = NominatimProxy(
        max_entries=2,
        ttl_s=10.0,
        min_interval_s=0.0,
        fetch_fn=fetch,
        clock_fn=clock,
        sleep_fn=lambda _: None,
    )

    # 429 error is not cached -> second call succeeds
    items_err, st_err = proxy.search("c1", "retryable", BBOX_FULL)
    assert items_err == []
    assert st_err == "rate_limited"
    items_ok, st_ok = proxy.search("c1", "retryable", BBOX_FULL)
    assert len(items_ok) == 1
    assert st_ok == "ok"
    assert len(calls) == 2

    # Populate second key, touch first key (LRU), add third -> evicts second
    proxy.search("c1", "second", BBOX_FULL)
    proxy.search("c1", "retryable", BBOX_FULL)  # cache hit -> moves retryable to MRU
    assert len(calls) == 3
    proxy.search("c1", "third", BBOX_FULL)  # evicts "second"
    assert len(calls) == 4
    proxy.search("c1", "retryable", BBOX_FULL)  # still cached
    assert len(calls) == 4
    proxy.search("c1", "second", BBOX_FULL)  # was evicted -> fetches again
    assert len(calls) == 5

    # TTL expiration triggers fresh fetch
    now[0] += 15.0
    proxy.search("c1", "second", BBOX_FULL)
    assert len(calls) == 6


def test_nominatim_rate_lock_not_held_during_fetch() -> None:
    import threading

    first_entered = threading.Event()
    second_entered = threading.Event()
    release_first = threading.Event()
    lock_states: list[bool] = []
    proxy_ref: list[NominatimProxy] = []

    def concurrent_fetch(url: str, *_) -> str:
        lock_states.append(proxy_ref[0]._rate_lock.locked())
        if "first" in url:
            first_entered.set()
            assert release_first.wait(timeout=2.0), "second thread did not enter fetch concurrently"
        else:
            second_entered.set()
            release_first.set()
        return "[]"

    proxy = NominatimProxy(
        min_interval_s=0.0,
        fetch_fn=concurrent_fetch,
        sleep_fn=lambda _: None,
    )
    proxy_ref.append(proxy)

    results: list[tuple[list[dict], str]] = []
    t1 = threading.Thread(target=lambda: results.append(proxy.search("c1", "first", BBOX_FULL)))
    t2 = threading.Thread(target=lambda: results.append(proxy.search("c2", "second", BBOX_FULL)))
    t1.start()
    assert first_entered.wait(timeout=2.0)
    t2.start()
    assert second_entered.wait(timeout=2.0)
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert len(results) == 2
    assert all(st == "ok" for _, st in results)
    assert lock_states == [False, False]


def test_nominatim_cache_overwrite_at_max_entries_keeps_other_entry() -> None:
    now = [0.0]
    calls: list[str] = []
    proxy_ref: list[NominatimProxy] = []

    def clock() -> float:
        return now[0]

    def fetch(url: str, *_) -> str:
        calls.append(url)
        # Simulate beta (LRU) and alpha (MRU) already present when alpha's store runs at capacity.
        if "alpha" in url and len(calls) == 1:
            proxy = proxy_ref[0]
            with proxy._cache_lock:
                proxy._cache[("c1", "beta")] = (now[0] + 10.0, [{"place_id": 100, "name": "Beta", "lat": "18.52", "lon": "73.85"}])
                proxy._cache[("c1", "alpha")] = (now[0] + 10.0, [{"place_id": 99, "name": "Old", "lat": "18.52", "lon": "73.85"}])
        return json.dumps([{"place_id": len(calls), "name": "Result", "lat": "18.52", "lon": "73.85"}])

    proxy = NominatimProxy(
        max_entries=2,
        ttl_s=10.0,
        min_interval_s=0.0,
        fetch_fn=fetch,
        clock_fn=clock,
        sleep_fn=lambda _: None,
    )
    proxy_ref.append(proxy)

    # Without pop(cache_key, None), storing alpha at max_entries=2 would evict alpha (leaving beta) or an unrelated LRU entry.
    # Here we verify alpha overwrites cleanly in MRU position AND beta stays cached with no eviction.
    proxy.search("c1", "alpha", BBOX_FULL)
    assert len(calls) == 1
    assert list(proxy._cache.keys()) == [("c1", "beta"), ("c1", "alpha")]

    # beta must still be a cache hit
    beta_items, beta_status = proxy.search("c1", "beta", BBOX_FULL)
    assert beta_status == "ok"
    assert beta_items[0]["place_id"] == 100
    assert len(calls) == 1

    # alpha must hold the freshly stored value (place_id=1), not the stale 99
    alpha_items, alpha_status = proxy.search("c1", "alpha", BBOX_FULL)
    assert alpha_status == "ok"
    assert alpha_items[0]["place_id"] == 1
    assert len(calls) == 1


def test_nominatim_http_error_closes_response() -> None:
    closed = [False]

    class _TrackingBody(io.BytesIO):
        def close(self) -> None:
            closed[0] = True
            super().close()

    def failing_fetch(url: str, *_) -> str:
        raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, _TrackingBody(b"err"))

    proxy = NominatimProxy(fetch_fn=failing_fetch, min_interval_s=0.0)
    items, status = proxy.search("c1", "alpha", BBOX_FULL)
    assert items == []
    assert status == "unavailable"
    assert closed[0] is True


