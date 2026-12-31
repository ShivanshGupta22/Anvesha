"""Tests for httpSMS CloudEvents SMS-to-Admin webhook and privacy-safe report inbox."""

from __future__ import annotations

import json
import os
from pathlib import Path

from anvexa.api import main as api_main
from tests.test_api_live import _ASGIClient


def _make_client(tmp_path: Path, monkeypatch) -> _ASGIClient:
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(api_main, "REPORTS_DIR", reports_dir, raising=False)
    monkeypatch.setenv("ANVEXA_ADMIN_TOKEN", "test-admin-secret")
    monkeypatch.setenv("ANVEXA_SMS_WEBHOOK_SECRET", "test-sms-secret")
    monkeypatch.delenv("ANVEXA_ALLOW_INSECURE_LOCAL_ADMIN", raising=False)
    return _ASGIClient(api_main.app)


def test_sms_webhook_ignores_non_received_event(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    resp = client.request(
        "POST",
        "/api/sms/webhook",
        headers={"X-Webhook-Secret": "test-sms-secret"},
        json_body={"type": "message.phone.sent", "data": {"contact": "+919800000001", "content": "hi"}},
    )
    assert resp.status_code == 200
    assert resp.json().get("ignored") is True


def test_sms_webhook_fails_closed_without_secret(tmp_path: Path, monkeypatch) -> None:
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(api_main, "REPORTS_DIR", reports_dir, raising=False)
    monkeypatch.delenv("ANVEXA_SMS_WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("ANVEXA_ALLOW_INSECURE_LOCAL_ADMIN", raising=False)
    client = _ASGIClient(api_main.app)
    resp = client.request(
        "POST",
        "/api/sms/webhook",
        json_body={"type": "message.phone.received", "data": {"contact": "+919800000001", "content": "ANVEXA|PUNE|18.52,73.85|PREG|CROWDED"}},
    )
    assert resp.status_code == 503


def test_sms_webhook_rejects_wrong_secret_and_bad_phone(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    bad_auth = client.request(
        "POST",
        "/api/sms/webhook",
        headers={"X-Webhook-Secret": "wrong"},
        json_body={"type": "message.phone.received", "data": {"contact": "+919800000001", "content": "ANVEXA|PUNE|18.52,73.85|WOMAN|DARK"}},
    )
    assert bad_auth.status_code == 401

    bad_phone = client.request(
        "POST",
        "/api/sms/webhook",
        headers={"X-Webhook-Secret": "test-sms-secret"},
        json_body={"type": "message.phone.received", "data": {"contact": "12345", "content": "ANVEXA|PUNE|18.52,73.85|WOMAN|DARK"}},
    )
    assert bad_phone.status_code == 200
    assert bad_phone.json().get("ignored") is True


def test_sms_webhook_parses_compact_message_hashes_phone_and_exposes_to_admin(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    raw_phone = "+919876543210"
    resp = client.request(
        "POST",
        "/api/sms/webhook",
        headers={"X-Webhook-Secret": "test-sms-secret"},
        json_body={
            "type": "message.phone.received",
            "data": {
                "contact": raw_phone,
                "content": "ANVEXA|PUNE|18.5204,73.8567|PREG|CROWDED|Near Swargate stand",
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] is True
    report_id = body["report_id"]
    assert raw_phone not in json.dumps(body)

    # Confirm raw phone number is NEVER written to disk
    stored_text = (tmp_path / "reports" / "pune.json").read_text(encoding="utf-8")
    assert raw_phone not in stored_text

    # Admin GET requires token
    unauth = client.request("GET", "/api/city/pune/reports")
    assert unauth.status_code == 401

    inbox = client.request("GET", "/api/city/pune/reports", headers={"X-Admin-Token": "test-admin-secret"})
    assert inbox.status_code == 200
    reports = inbox.json()["reports"]
    assert len(reports) == 1
    r = reports[0]
    assert r["id"] == report_id
    assert r["city_id"] == "pune"
    assert r["profile"] == "pregnant"
    assert r["kind"] == "crowded"
    assert r["lat"] == 18.5204
    assert r["lon"] == 73.8567
    assert r["note"] == "Near Swargate stand"
    assert r["status"] == "open"
    assert r["sender_hash"].startswith("sms-")
    assert raw_phone not in json.dumps(r)

    # Admin resolves report
    res = client.request(
        "POST",
        f"/api/city/pune/reports/{report_id}/resolve",
        headers={"X-Admin-Token": "test-admin-secret"},
        json_body={"status": "acknowledged"},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "acknowledged"

    inbox_after = client.request("GET", "/api/city/pune/reports", headers={"X-Admin-Token": "test-admin-secret"})
    assert inbox_after.json()["reports"][0]["status"] == "acknowledged"


def test_sms_webhook_rejects_invalid_coords_and_format(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    bad_coords = client.request(
        "POST",
        "/api/sms/webhook",
        headers={"X-Webhook-Secret": "test-sms-secret"},
        json_body={
            "type": "message.phone.received",
            "data": {"contact": "+919876543210", "content": "ANVEXA|PUNE|999.0,73.85|STD|ASSIST"},
        },
    )
    assert bad_coords.status_code == 200
    assert bad_coords.json().get("ignored") is True

    bad_fmt = client.request(
        "POST",
        "/api/sms/webhook",
        headers={"X-Webhook-Secret": "test-sms-secret"},
        json_body={
            "type": "message.phone.received",
            "data": {"contact": "+919876543210", "content": "random hello message"},
        },
    )
    assert bad_fmt.status_code == 200
    assert bad_fmt.json().get("ignored") is True


def test_base_exposes_configured_sms_gateway_number(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    monkeypatch.setenv("ANVEXA_SMS_GATEWAY_NUMBER", "+919900112233")
    r = client.request("GET", "/api/city/pune/base")
    assert r.status_code == 200
    assert r.json().get("sms_gateway_number") == "+919900112233"


def test_sms_sos_and_transport_codes_map_to_emergency_and_transport(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    r_em = client.request(
        "POST",
        "/api/sms/webhook",
        headers={"X-Webhook-Secret": "test-sms-secret"},
        json_body={
            "type": "message.phone.received",
            "data": {"contact": "+919876543211", "content": "ANVEXA|PUNE|18.52,73.85|SENIOR|SOS|Trapped"},
        },
    )
    assert r_em.status_code == 200
    assert r_em.json()["kind"] == "emergency"

    r_tr = client.request(
        "POST",
        "/api/sms/webhook",
        headers={"X-Webhook-Secret": "test-sms-secret"},
        json_body={
            "type": "message.phone.received",
            "data": {"contact": "+919876543212", "content": "ANVEXA|PUNE|18.53,73.86|PREG|TRANSPORT|Need bus"},
        },
    )
    assert r_tr.status_code == 200
    assert r_tr.json()["kind"] == "transport"


def test_citizen_help_request_persists_hashed_and_reaches_admin_inbox(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    raw_device = "device-secret-xyz-123"
    r1 = client.request(
        "POST",
        "/api/city/pune/help-request",
        json_body={
            "lat": 18.5204,
            "lon": 73.8567,
            "profile": "senior",
            "kind": "transport",
            "note": "Need wheelchair van",
            "device_id": raw_device,
        },
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["accepted"] is True
    assert body1["kind"] == "transport"
    assert raw_device not in json.dumps(body1)

    r2 = client.request(
        "POST",
        "/api/city/pune/help-request",
        json_body={
            "lat": 18.515,
            "lon": 73.845,
            "profile": "pregnant",
            "kind": "emergency",
            "note": "Water rising fast",
            "device_id": raw_device,
        },
    )
    assert r2.status_code == 200
    assert r2.json()["kind"] == "emergency"

    stored = (tmp_path / "reports" / "pune.json").read_text(encoding="utf-8")
    assert raw_device not in stored

    inbox = client.request("GET", "/api/city/pune/reports", headers={"X-Admin-Token": "test-admin-secret"})
    assert inbox.status_code == 200
    reps = inbox.json()["reports"]
    assert len(reps) == 2
    assert {r["kind"] for r in reps} == {"transport", "emergency"}
    assert all(r["source"] == "citizen_app" for r in reps)
    assert all(r["sender_hash"].startswith("web-") for r in reps)


def test_citizen_help_request_validates_bounds(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    bad = client.request(
        "POST",
        "/api/city/pune/help-request",
        json_body={"lat": 120.0, "lon": 73.85, "profile": "fastest", "kind": "emergency"},
    )
    assert bad.status_code == 422


def test_override_open_bridge_reopens_flood_closed_bridge(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path, monkeypatch)
    ev1 = client.request(
        "POST",
        "/api/city/pune/evaluate",
        json_body={
            "discharge_cusecs": 40000,
            "blocked_bridge_ids": [],
            "mode": "live",
            "facility_type": "hospital",
        },
    )
    assert ev1.status_code == 200
    closed_before = ev1.json()["blocked_bridge_ids"]
    assert len(closed_before) > 0
    target = closed_before[0]

    ev2 = client.request(
        "POST",
        "/api/city/pune/evaluate",
        json_body={
            "discharge_cusecs": 40000,
            "blocked_bridge_ids": [],
            "override_open_bridge_ids": [target],
            "mode": "live",
            "facility_type": "hospital",
        },
    )
    assert ev2.status_code == 200
    closed_after = ev2.json()["blocked_bridge_ids"]
    assert target not in closed_after
    assert len(closed_after) < len(closed_before)


def test_publish_persists_override_open_and_syncs_to_citizen_closures(tmp_path: Path, monkeypatch) -> None:
    pub_dir = tmp_path / "published"
    pub_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(api_main, "PUBLISHED_DIR", pub_dir, raising=False)
    client = _make_client(tmp_path, monkeypatch)

    ev = client.request(
        "POST",
        "/api/city/pune/evaluate",
        json_body={"discharge_cusecs": 40000, "blocked_bridge_ids": [], "mode": "live", "facility_type": "hospital"},
    )
    assert ev.status_code == 200
    closed = ev.json()["blocked_bridge_ids"]
    cut_hexes = [h["hex_id"] for h in ev.json()["cut_off_hexes"]]
    cut_wards = sorted({h["ward"] for h in ev.json()["cut_off_hexes"] if h.get("ward")})
    assert len(closed) >= 2
    assert len(cut_hexes) > 0
    reopened = closed[0]

    pub = client.request(
        "POST",
        "/api/city/pune/publish",
        headers={"X-Admin-Token": "test-admin-secret"},
        json_body={
            "discharge_cusecs": 40000,
            "stage_m": 8.0,
            "blocked_bridge_ids": closed,
            "override_open_bridge_ids": [reopened],
            "blocked_station_ids": ["st-swargate"],
            "blocked_route_pattern_ids": ["101"],
            "approved_shuttles": [],
            "advisory_note": "Auto-sync test",
            "cut_off_hex_ids": cut_hexes,
            "cut_off_wards": cut_wards,
        },
    )
    assert pub.status_code == 200

    cit = client.request("GET", "/api/city/pune/citizen/closures")
    assert cit.status_code == 200
    body = cit.json()
    assert body["discharge_cusecs"] == 40000
    assert reopened not in body["closed_bridge_ids"]
    assert reopened in body["override_open_bridge_ids"]
    assert body["blocked_station_ids"] == ["st-swargate"]
    assert body["blocked_route_pattern_ids"] == ["101"]
    assert body["advisory_note"] == "Auto-sync test"
    assert sorted(body["cut_off_hex_ids"]) == sorted(cut_hexes)
    assert sorted(body["cut_off_wards"]) == cut_wards
