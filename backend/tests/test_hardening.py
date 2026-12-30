"""Integration & hardening tests: structured headers, pagination, rate limiting, and E2E sync flow."""

from __future__ import annotations

from pathlib import Path

from anvexa.api import main as api_main
from tests.test_api_live import _ASGIClient


def _make_isolated_client(tmp_path: Path, monkeypatch) -> _ASGIClient:
    reports_dir = tmp_path / "reports"
    pub_dir = tmp_path / "published"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pub_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(api_main, "REPORTS_DIR", reports_dir, raising=False)
    monkeypatch.setattr(api_main, "PUBLISHED_DIR", pub_dir, raising=False)
    monkeypatch.setenv("ANVEXA_ADMIN_TOKEN", "integration-admin-secret")
    monkeypatch.setenv("ANVEXA_SMS_WEBHOOK_SECRET", "integration-sms-secret")
    monkeypatch.delenv("ANVEXA_ALLOW_INSECURE_LOCAL_ADMIN", raising=False)
    monkeypatch.delenv("ANVEXA_RATE_LIMIT_WRITE_PER_MIN", raising=False)
    return _ASGIClient(api_main.app)


def test_observability_and_security_headers_present(tmp_path: Path, monkeypatch) -> None:
    client = _make_isolated_client(tmp_path, monkeypatch)
    resp = client.request(
        "GET",
        "/api/health",
        headers={"X-Request-ID": "trace-check-01", "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"},
    )
    assert resp.status_code == 200
    assert resp.headers.get("x-request-id") == "trace-check-01"
    assert resp.headers.get("traceparent") == "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    assert resp.headers.get("x-response-time-ms") is not None
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "SAMEORIGIN"
    assert resp.headers.get("referrer-policy") == "no-referrer"


def test_reports_pagination_and_e2e_admin_citizen_flow(tmp_path: Path, monkeypatch) -> None:
    client = _make_isolated_client(tmp_path, monkeypatch)
    for i in range(5):
        r = client.request(
            "POST",
            "/api/city/pune/help-request",
            json_body={
                "lat": 18.52 + i * 0.001,
                "lon": 73.85 + i * 0.001,
                "profile": "senior",
                "kind": "emergency" if i % 2 == 0 else "transport",
                "note": f"req-{i}",
                "device_id": f"dev-{i}",
            },
        )
        assert r.status_code == 200

    p1 = client.request(
        "GET",
        "/api/city/pune/reports?limit=2&offset=0",
        headers={"X-Admin-Token": "integration-admin-secret"},
    )
    assert p1.status_code == 200
    b1 = p1.json()
    assert b1["total_count"] == 5
    assert b1["count"] == 2
    assert b1["offset"] == 0
    assert b1["limit"] == 2
    assert b1["has_more"] is True
    assert b1["open_count"] == 5

    p3 = client.request(
        "GET",
        "/api/city/pune/reports?limit=2&offset=4",
        headers={"X-Admin-Token": "integration-admin-secret"},
    )
    assert p3.status_code == 200
    b3 = p3.json()
    assert b3["count"] == 1
    assert b3["has_more"] is False

    # End-to-end: evaluate -> override open -> publish red zones -> citizen closures matches
    ev = client.request(
        "POST",
        "/api/city/pune/evaluate",
        json_body={"discharge_cusecs": 40000, "blocked_bridge_ids": [], "mode": "live", "facility_type": "hospital"},
    )
    assert ev.status_code == 200
    ev_body = ev.json()
    reopened = ev_body["blocked_bridge_ids"][0]
    cut_hexes = [h["hex_id"] for h in ev_body["cut_off_hexes"]]
    cut_wards = sorted({h["ward"] for h in ev_body["cut_off_hexes"] if h.get("ward")})

    pub = client.request(
        "POST",
        "/api/city/pune/publish",
        headers={"X-Admin-Token": "integration-admin-secret"},
        json_body={
            "discharge_cusecs": 40000,
            "stage_m": 8.0,
            "blocked_bridge_ids": ev_body["blocked_bridge_ids"],
            "override_open_bridge_ids": [reopened],
            "cut_off_hex_ids": cut_hexes,
            "cut_off_wards": cut_wards,
            "approved_shuttles": [],
            "advisory_note": "E2E verified advisory",
        },
    )
    assert pub.status_code == 200

    cl = client.request("GET", "/api/city/pune/citizen/closures")
    assert cl.status_code == 200
    cl_body = cl.json()
    assert reopened not in cl_body["closed_bridge_ids"]
    assert reopened in cl_body["override_open_bridge_ids"]
    assert len(cl_body["cut_off_hex_ids"]) == len(cut_hexes)
    assert cl_body["advisory_note"] == "E2E verified advisory"


def test_rate_limiter_enforces_429_with_retry_after(tmp_path: Path, monkeypatch) -> None:
    client = _make_isolated_client(tmp_path, monkeypatch)
    monkeypatch.setenv("ANVEXA_RATE_LIMIT_WRITE_PER_MIN", "2")
    # Fresh limiter bucket for clean deterministic assertion
    api_main.app.state.rate_limiter._buckets.clear()

    for _ in range(2):
        ok = client.request(
            "POST",
            "/api/city/pune/help-request",
            json_body={"lat": 18.52, "lon": 73.85, "profile": "fastest", "kind": "safe"},
        )
        assert ok.status_code == 200

    blocked = client.request(
        "POST",
        "/api/city/pune/help-request",
        json_body={"lat": 18.52, "lon": 73.85, "profile": "fastest", "kind": "safe"},
    )
    assert blocked.status_code == 429
    assert blocked.headers.get("retry-after") is not None
    assert blocked.headers.get("x-request-id") is not None
    # Reset limiter so subsequent tests are unaffected
    api_main.app.state.rate_limiter._buckets.clear()
