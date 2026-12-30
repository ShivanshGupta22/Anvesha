"""T30: FastAPI API schema, HTTP 206 PMTiles range, 4xx validation, and offline grep tests."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import anyio
import pytest

from anvexa.api import main as api_main

REPO_ROOT = Path(__file__).resolve().parents[2]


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

    def get(self, url: str, headers: dict[str, str] | None = None) -> _Response:
        return self.request("GET", url, headers=headers)

    def post(
        self,
        url: str,
        json: Any = None,
        headers: dict[str, str] | None = None,
    ) -> _Response:
        return self.request("POST", url, json_body=json, headers=headers)


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _ASGIClient:
    monkeypatch.setattr(api_main, "PUBLISHED_DIR", tmp_path / "published")
    return _ASGIClient(api_main.create_app())


def test_cities_and_base(client: _ASGIClient) -> None:
    r = client.get("/api/cities")
    assert r.status_code == 200
    cities = r.json()
    assert len(cities) >= 1
    cid = cities[0]["id"]

    b = client.get(f"/api/city/{cid}/base")
    assert b.status_code == 200
    data = b.json()
    assert data["city"]["id"] == cid
    assert data["data_mode"] in ("live", "prebaked", "toy")
    assert isinstance(data["assumptions_hash"], str) and len(data["assumptions_hash"]) == 16
    assert isinstance(data["data_year"], int)
    assert len(data["bridges"]) >= 10
    assert len(data["facilities"]) >= 4
    assert len(data["hexes"]) >= 10


def test_evaluate_schema_and_monotonicity(client: _ASGIClient) -> None:
    cid = client.get("/api/cities").json()[0]["id"]

    r0 = client.post(
        f"/api/city/{cid}/evaluate",
        json={"discharge_cusecs": 0, "facility_type": "hospital"},
    )
    assert r0.status_code == 200
    d0 = r0.json()
    assert "timing_ms" in d0 and d0["timing_ms"] >= 0
    assert isinstance(d0["assumptions_hash"], str) and len(d0["assumptions_hash"]) == 16
    assert isinstance(d0["data_year"], int)
    assert d0["kpis"]["pct_cut_off"] == 0.0
    assert [p["threshold_min"] for p in d0["sensitivity_sweep"]] == [15, 30, 45, 60]

    r1 = client.post(
        f"/api/city/{cid}/evaluate",
        json={"discharge_cusecs": 45000, "facility_type": "hospital"},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["kpis"]["pct_cut_off"] >= d0["kpis"]["pct_cut_off"]
    assert d1["kpis"]["pct_cut_off"] > 0.0
    assert len(d1["cut_off_hexes"]) > 0
    # Sensitivity sweep must be non-increasing in threshold minutes
    sweep_pcts = [p["pct_cut_off"] for p in d1["sensitivity_sweep"]]
    assert sweep_pcts == sorted(sweep_pcts, reverse=True)


def test_recover_plans_and_crowding(client: _ASGIClient) -> None:
    cid = client.get("/api/cities").json()[0]["id"]
    r = client.post(
        f"/api/city/{cid}/recover",
        json={"discharge_cusecs": 40000, "shuttle_k": 3},
    )
    assert r.status_code == 200
    data = r.json()
    assert "timing_ms" in data
    assert [p["plan_id"] for p in data["plans"]] == ["A", "B", "C"]
    plan_a, _plan_b, plan_c = data["plans"]
    assert plan_c["pct_cut_off"] <= plan_a["pct_cut_off"]
    for flag in data["crowding_flags"].values():
        assert flag in ("green", "amber", "red")


def test_criticality_top15(client: _ASGIClient) -> None:
    cid = client.get("/api/cities").json()[0]["id"]
    r = client.get(f"/api/city/{cid}/criticality")
    assert r.status_code == 200
    data = r.json()
    assert 1 <= len(data["bridges"]) <= 15
    assert data["bridges"][0]["rank"] == 1


def test_assumptions_get_and_update_hash(
    client: _ASGIClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANVEXA_ADMIN_TOKEN", "test-admin-token")
    cid = client.get("/api/cities").json()[0]["id"]
    g = client.get(f"/api/city/{cid}/assumptions")
    assert g.status_code == 200
    orig = g.json()
    orig_hash = orig["assumptions_hash"]
    walk = orig["assumptions"]["walk_speed_mps"]

    p = client.post(
        f"/api/city/{cid}/assumptions",
        json={"assumptions": {"walk_speed_mps": {**walk, "value": 1.4}}},
        headers={"X-Admin-Token": "test-admin-token"},
    )
    assert p.status_code == 200
    updated = p.json()
    assert updated["assumptions_hash"] != orig_hash
    assert updated["assumptions"]["walk_speed_mps"]["value"] == 1.4


def test_citizen_isolation_and_publish_token(
    client: _ASGIClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cid = client.get("/api/cities").json()[0]["id"]
    bid = client.get(f"/api/city/{cid}/base").json()["bridges"][0]["id"]

    # Admin runs an unpublished simulation
    sim = client.post(
        f"/api/city/{cid}/evaluate",
        json={"discharge_cusecs": 50000, "blocked_bridge_ids": [bid]},
    )
    assert sim.status_code == 200

    # Citizen endpoint MUST NOT show unpublished Admin simulations
    c0 = client.get(f"/api/city/{cid}/citizen/closures")
    assert c0.status_code == 200
    assert c0.json()["has_published_alert"] is False
    assert c0.json()["closed_bridge_ids"] == []
    assert c0.json()["emergency_number"] == "112"

    # Enable optional admin token
    monkeypatch.setenv("ANVEXA_ADMIN_TOKEN", "secret-123")
    unauth = client.post(
        f"/api/city/{cid}/publish",
        json={"discharge_cusecs": 0, "stage_m": 0.0, "blocked_bridge_ids": [bid]},
    )
    assert unauth.status_code == 401

    pub = client.post(
        f"/api/city/{cid}/publish",
        json={
            "discharge_cusecs": 0,
            "stage_m": 0.0,
            "blocked_bridge_ids": [bid],
            "advisory_note": "Bridge closed for testing",
        },
        headers={"X-Admin-Token": "secret-123"},
    )
    assert pub.status_code == 200
    assert pub.json()["closure_count"] == 1

    c1 = client.get(f"/api/city/{cid}/citizen/closures")
    assert c1.status_code == 200
    assert c1.json()["has_published_alert"] is True
    assert c1.json()["closed_bridge_ids"] == [bid]


def test_4xx_validation(
    client: _ASGIClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANVEXA_ADMIN_TOKEN", "test-admin-token")
    assert client.get("/api/city/does-not-exist/base").status_code == 404
    assert client.post("/api/city/does-not-exist/evaluate", json={}).status_code == 404

    cid = client.get("/api/cities").json()[0]["id"]
    bad_key = client.post(
        f"/api/city/{cid}/assumptions",
        json={"assumptions": {"nonexistent_key": {"value": 1, "source": "assumption"}}},
        headers={"X-Admin-Token": "test-admin-token"},
    )
    assert bad_key.status_code == 400

    neg = client.post(
        f"/api/city/{cid}/evaluate",
        json={"discharge_cusecs": -100},
    )
    assert neg.status_code == 422


def test_pmtiles_http_206_range(
    client: _ASGIClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = bytes(range(256)) * 4  # 1024 bytes
    tile_path = tmp_path / "demo.pmtiles"
    tile_path.write_bytes(sample)
    monkeypatch.setattr(api_main, "BASEMAP_DIR", tmp_path)

    full = client.get("/tiles/demo.pmtiles")
    assert full.status_code == 200
    assert full.content == sample
    assert full.headers["accept-ranges"] == "bytes"

    part = client.get("/tiles/demo.pmtiles", headers={"Range": "bytes=10-29"})
    assert part.status_code == 206
    assert part.headers["content-range"] == f"bytes 10-29/{len(sample)}"
    assert part.headers["content-length"] == "20"
    assert part.content == sample[10:30]

    suffix = client.get("/tiles/demo.pmtiles", headers={"Range": "bytes=-16"})
    assert suffix.status_code == 206
    assert suffix.content == sample[-16:]

    oob = client.get("/tiles/demo.pmtiles", headers={"Range": "bytes=9999-10000"})
    assert oob.status_code == 416

    missing = client.get("/tiles/missing.pmtiles")
    assert missing.status_code == 404


def test_no_hardcoded_city_or_epsg_in_api() -> None:
    forbidden = re.compile(r"\b(Pune|Bhide|Swargate)\b|EPSG:\d+", re.IGNORECASE)
    for py in (REPO_ROOT / "backend" / "src" / "anvexa" / "api").glob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert not forbidden.search(text), f"Forbidden city/EPSG token in {py}"


def test_frontend_offline_no_external_urls() -> None:
    url_re = re.compile(r"https?://(?!(?:localhost|127\.0\.0\.1)\b)[^\s\"'<>)]+", re.IGNORECASE)
    targets = [REPO_ROOT / "frontend" / "index.html"]
    targets.extend((REPO_ROOT / "frontend" / "src").rglob("*"))
    hits: list[str] = []
    for path in targets:
        if path.is_file() and path.suffix in (".html", ".ts", ".tsx", ".css", ".js", ".jsx"):
            text = path.read_text(encoding="utf-8")
            for match in url_re.findall(text):
                hits.append(f"{path.name}: {match}")
    assert not hits, f"External URLs found in frontend: {hits}"
