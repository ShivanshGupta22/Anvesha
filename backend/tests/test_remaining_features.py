"""Tests for Remaining Items 2 & 3 Backend:
1. Capacity-aware shuttle recovery (`capacity_aware: bool = False`).
2. Transit click-picker endpoint (`GET /api/city/{city_id}/transit`).
3. `crowding_by_pattern` in `GET /api/city/{city_id}/citizen/closures`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import anyio
import numpy as np
import pytest

import anvexa.api.main as api_main
from anvexa.api.loader import CAPACITY_AWARE_NOTE, _celf_select_weighted
from anvexa.api.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
PUNE_PRESET_40K = REPO_ROOT / "data" / "presets" / "pune" / "flood_40k.json"
EXPECTED_ASSUMPTIONS_HASH = "72b3eaf57ff9b49f"


class _Response:
    def __init__(self, status_code: int, headers: dict[str, str], body: bytes) -> None:
        self.status_code = status_code
        self.headers = headers
        self.content = body

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


class _ASGIClient:
    """Minimal sync wrapper around an ASGI app using anyio (no httpx dependency needed)."""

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
        raw_headers: list[tuple[bytes, bytes]] = []
        hdrs = {k.lower(): v for k, v in (headers or {}).items()}
        body = b""
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            hdrs.setdefault("content-type", "application/json")
            hdrs.setdefault("content-length", str(len(body)))
        for k, v in hdrs.items():
            raw_headers.append((k.encode("latin-1"), v.encode("latin-1")))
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
        sent_body = False
        done = anyio.Event()

        async def receive() -> dict[str, Any]:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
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

        async def run() -> None:
            await self.app(scope, receive, send)

        anyio.run(run)
        return _Response(status_code, resp_headers, b"".join(chunks))

    def get(self, url: str) -> _Response:
        return self.request("GET", url)

    def post(
        self,
        url: str,
        json: Any = None,
        headers: dict[str, str] | None = None,
    ) -> _Response:
        return self.request("POST", url, json_body=json, headers=headers)


def _make_isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _ASGIClient:
    monkeypatch.setattr(api_main, "PUBLISHED_DIR", tmp_path / "published")
    app = create_app()
    return _ASGIClient(app)


def test_weighted_celf_applies_crowding_penalty_and_reports_unweighted_gains() -> None:
    """Crowding-relief penalty shifts choice away from congested hub while reporting true residents."""
    # Candidate 0 covers 100 residents but sits on a severely crowded corridor (r_scen = 2.0)
    # Candidate 1 covers 80 residents on an uncrowded corridor (r_scen = 0.6)
    cov = np.array(
        [
            [True, False],
            [False, True],
        ],
        dtype=bool,
    )
    weights = np.array([100.0, 80.0], dtype=np.float64)
    r_scen = np.array([2.0, 0.6], dtype=np.float64)
    mult = 1.0 / (1.0 + np.maximum(0.0, r_scen - 0.85))
    # Cand 0 penalized score: 100 / (1 + 1.15) = 46.51 < Cand 1 score: 80.0
    assert mult[0] == pytest.approx(1.0 / 2.15, rel=1e-9)
    assert mult[1] == pytest.approx(1.0, rel=1e-9)

    sel_u, gains_u, _red_u, tot_u = _celf_select_weighted(cov, weights, np.ones(2), k=1)
    assert sel_u == [0]
    assert gains_u == [100.0]
    assert tot_u == 100.0

    sel_c, gains_c, _red_c, tot_c = _celf_select_weighted(cov, weights, mult, k=1)
    assert sel_c == [1]
    # Unweighted resident count reported (never distorted by penalty multiplier)
    assert gains_c == [80.0]
    assert tot_c == 80.0
    assert tot_c <= float(np.sum(weights))


def test_capacity_aware_recovery_invariants_and_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """capacity_aware=True returns honest note & restored<=cut_off; False matches prebaked parity."""
    if not PUNE_PRESET_40K.is_file():
        pytest.skip("Pune flood_40k preset not on disk")
    preset = json.loads(PUNE_PRESET_40K.read_text(encoding="utf-8"))
    cut_off_people = float(preset["kpis"]["cut_off_people"])

    client = _make_isolated_client(tmp_path, monkeypatch)

    # Prebaked default (capacity_aware=False) stays intact
    r_pre = client.post(
        "/api/city/pune/recover",
        json={
            "discharge_cusecs": 40000,
            "facility_type": "hospital",
            "shuttle_k": 3,
            "mode": "prebaked",
            "preset_id": "flood_40k",
        },
    )
    assert r_pre.status_code == 200
    pre = r_pre.json()
    assert pre["capacity_aware"] is False
    assert pre["capacity_aware_note"] is None
    assert pre["assumptions_hash"] == EXPECTED_ASSUMPTIONS_HASH

    # Live capacity_aware=False exact parity against preset Plan C
    r_base = client.post(
        "/api/city/pune/recover",
        json={
            "discharge_cusecs": 40000,
            "facility_type": "hospital",
            "shuttle_k": 3,
            "mode": "live",
            "capacity_aware": False,
        },
    )
    assert r_base.status_code == 200
    base = r_base.json()
    assert base["data_mode"] == "live"
    assert base["capacity_aware"] is False
    assert base["capacity_aware_note"] is None
    assert base["assumptions_hash"] == pre["assumptions_hash"] == EXPECTED_ASSUMPTIONS_HASH

    base_c = next(p for p in base["plans"] if p["plan_id"] == "C")
    pre_c = next(p for p in pre["plans"] if p["plan_id"] == "C")
    assert base_c["people_restored"] == pytest.approx(pre_c["people_restored"], abs=0.2)
    assert base_c["people_restored_by_short_turns"] == pytest.approx(
        pre_c["people_restored_by_short_turns"], abs=0.2
    )
    assert base_c["people_restored_by_shuttles"] == pytest.approx(
        pre_c["people_restored_by_shuttles"], abs=0.2
    )

    # Live capacity_aware=True (even if mode="prebaked" is passed, must NOT return non-CA preset)
    r_ca = client.post(
        "/api/city/pune/recover",
        json={
            "discharge_cusecs": 40000,
            "facility_type": "hospital",
            "shuttle_k": 3,
            "mode": "prebaked",
            "preset_id": "flood_40k",
            "capacity_aware": True,
        },
    )
    assert r_ca.status_code == 200
    ca = r_ca.json()
    assert ca["data_mode"] == "live"
    assert ca["capacity_aware"] is True
    assert ca["capacity_aware_note"] == CAPACITY_AWARE_NOTE
    assert ca["assumptions_hash"] == base["assumptions_hash"]
    assert api_main.load_assumptions(api_main.DEFAULT_ASSUMPTIONS_PATH).config_hash() == EXPECTED_ASSUMPTIONS_HASH

    ca_c = next(p for p in ca["plans"] if p["plan_id"] == "C")
    assert 0.0 <= float(ca_c["people_restored"]) <= cut_off_people + 0.2
    assert (
        float(ca_c["people_restored_by_short_turns"])
        + float(ca_c["people_restored_by_shuttles"])
    ) == pytest.approx(float(ca_c["people_restored"]), abs=0.2)
    assert len(ca_c["shuttles"]) == len(base_c["shuttles"])


def test_transit_endpoint_returns_real_metro_and_bus_patterns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /api/city/pune/transit returns deduplicated CRS84 Metro (5 ug) + real bus patterns."""
    client = _make_isolated_client(tmp_path, monkeypatch)
    r = client.get("/api/city/pune/transit")
    assert r.status_code == 200
    body = r.json()
    assert body["city_id"] == "pune"
    assert body["data_mode"] == "live"
    assert body["is_synthetic"] is False

    stations = body["metro_stations"]
    assert len(stations) > 0
    # Deduplicated by station_name so no duplicate interchange pins
    names = [s["name"].lower() for s in stations]
    assert len(names) == len(set(names))
    ug = [s for s in stations if s["underground"] is True]
    assert len(ug) == 5, f"Expected 5 unique underground stations, got {len(ug)}: {[s['name'] for s in ug]}"

    for st in stations:
        assert st["id"] and st["name"]
        assert isinstance(st["underground"], bool)
        lon, lat = float(st["lon"]), float(st["lat"])
        assert math.isfinite(lon) and math.isfinite(lat)
        assert 73.5 <= lon <= 74.2 and 18.2 <= lat <= 18.9

    patterns = body["bus_patterns"]
    assert len(patterns) > 0
    counts = [p["edge_count"] for p in patterns]
    assert counts == sorted(counts, reverse=True)
    for pat in patterns:
        assert str(pat["route_pattern_id"]).isdigit()
        assert pat["label"]
        assert pat["edge_count"] > 0
        coords = pat["coords"]
        assert len(coords) >= 2
        for lon, lat in coords:
            assert math.isfinite(float(lon)) and math.isfinite(float(lat))
            assert 73.5 <= float(lon) <= 74.2 and 18.2 <= float(lat) <= 18.9

    # Also check limit query parameter
    r_lim = client.get("/api/city/pune/transit?limit=12")
    assert r_lim.status_code == 200
    assert len(r_lim.json()["bus_patterns"]) == 12


def test_citizen_closures_exposes_crowding_by_pattern(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """citizen/closures returns {} before publish, then live crowding_by_pattern after publish."""
    if not PUNE_PRESET_40K.is_file():
        pytest.skip("Pune flood_40k preset not on disk")
    preset = json.loads(PUNE_PRESET_40K.read_text(encoding="utf-8"))

    client = _make_isolated_client(tmp_path, monkeypatch)

    r0 = client.get("/api/city/pune/citizen/closures")
    assert r0.status_code == 200
    assert r0.json()["crowding_by_pattern"] == {}

    monkeypatch.setenv("ANVEXA_ADMIN_TOKEN", "rem-secret")
    r_pub = client.post(
        "/api/city/pune/publish",
        json={
            "discharge_cusecs": 40000,
            "stage_m": float(preset["stage_m"]),
            "blocked_bridge_ids": [],
            "preset_id": "flood_40k",
            "advisory_note": "Test flood 40k crowding publish",
        },
        headers={"X-Admin-Token": "rem-secret"},
    )
    assert r_pub.status_code == 200

    r1 = client.get("/api/city/pune/citizen/closures")
    assert r1.status_code == 200
    cmap = r1.json()["crowding_by_pattern"]
    assert isinstance(cmap, dict) and len(cmap) > 0
    for pid, lvl in cmap.items():
        assert isinstance(pid, str) and not pid.startswith("pattern:")
        assert lvl in ("green", "amber", "red")

    # Verify alignment with flood_40k preset crowded_corridors
    for row in preset.get("crowded_corridors", []):
        norm_pid = str(row["pattern_id"]).removeprefix("pattern:")
        assert cmap[norm_pid] == row["crowding_flag"]

    # Verify persistence across a fresh app instance reading from same PUBLISHED_DIR
    client2 = _ASGIClient(create_app())
    r2 = client2.get("/api/city/pune/citizen/closures")
    assert r2.status_code == 200
    assert r2.json()["crowding_by_pattern"] == cmap
