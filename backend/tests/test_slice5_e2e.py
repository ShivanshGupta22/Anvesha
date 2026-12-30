"""End-to-end checks for Slice 5: offline PWA assets, phone-pack server, and persistent publish."""

from __future__ import annotations

from pathlib import Path

from anvexa.api import main as api_main
from tests.test_api import _ASGIClient


def test_pwa_and_two_mode_routes_served() -> None:
    import re
    client = _ASGIClient(api_main.create_app())
    for route in ("/", "/admin", "/worker_router.js", "/sw.js", "/manifest.webmanifest", "/icon.svg"):
        resp = client.get(route)
        assert resp.status_code == 200, f"{route} returned {resp.status_code}"
        assert len(resp.content) > 0
    # Verify every CSS/JS asset referenced by the served SPA index.html actually resolves (Vite hashed or flat)
    html = client.get("/").content.decode("utf-8")
    refs = re.findall(r'(?:src|href)=["\'](\.?/[^"\']+\.(?:js|css))["\']', html)
    assert len(refs) >= 2, f"Expected CSS/JS references in index.html, got {refs}"
    for ref in refs:
        url = "/" + ref.lstrip("./")
        r = client.get(url)
        assert r.status_code == 200, f"Referenced asset {url} returned {r.status_code}"
        assert len(r.content) > 0


def test_phone_pack_endpoint_and_traversal_guard() -> None:
    client = _ASGIClient(api_main.create_app())
    bad = client.get("/phone-pack/pune/..%2Fmanifest.json")
    assert bad.status_code in (400, 404)
    bad_city = client.get("/phone-pack/..%2F..%2Fconfig/assumptions.default.json")
    assert bad_city.status_code in (400, 404)
    bad_ext = client.get("/phone-pack/pune/secret.env")
    assert bad_ext.status_code == 400
    # Direct handler check (bypasses URL normalization)
    from fastapi import HTTPException
    for evil_city in ("../published", "../../config", "pune/../surat"):
        try:
            _route = [r.endpoint for r in api_main.create_app().routes if getattr(r, "path", "") == "/phone-pack/{city_id}/{filename}"][0]
            _route(evil_city, "assumptions.default.json")
            raise AssertionError(f"Traversal allowed for {evil_city!r}")
        except HTTPException as exc:
            assert exc.status_code == 400

    pune_manifest = client.get("/phone-pack/pune/manifest.json")
    if pune_manifest.status_code == 200:
        assert pune_manifest.json()["nodes_count"] > 0

    surat_manifest = client.get("/phone-pack/surat/manifest.json")
    if surat_manifest.status_code == 200:
        assert surat_manifest.json()["nodes_count"] > 0


def test_admin_endpoints_fail_closed_without_token(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_main, "PUBLISHED_DIR", tmp_path)
    monkeypatch.delenv("ANVEXA_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("ANVEXA_ALLOW_INSECURE_LOCAL_ADMIN", raising=False)

    app = api_main.create_app()
    client = _ASGIClient(app)
    pub = client.post(
        "/api/city/pune/publish",
        json={"discharge_cusecs": 0, "stage_m": 0.0, "blocked_bridge_ids": []},
    )
    assert pub.status_code == 503
    upd = client.post("/api/city/pune/assumptions", json={"assumptions": {}})
    assert upd.status_code == 503


def test_publish_persists_across_app_restart(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_main, "PUBLISHED_DIR", tmp_path)
    monkeypatch.setenv("ANVEXA_ADMIN_TOKEN", "slice5-secret")

    app1 = api_main.create_app()
    c1 = _ASGIClient(app1)
    bid = c1.get("/api/city/pune/base").json()["bridges"][0]["id"]
    pub = c1.post(
        "/api/city/pune/publish",
        json={
            "discharge_cusecs": 0,
            "stage_m": 0.0,
            "blocked_bridge_ids": [bid],
            "advisory_note": "Persistence test alert",
        },
        headers={"X-Admin-Token": "slice5-secret"},
    )
    assert pub.status_code == 200
    assert (tmp_path / "pune.json").is_file()

    # Recreate app from scratch — persisted closure must survive restart
    app2 = api_main.create_app()
    c2 = _ASGIClient(app2)
    cl = c2.get("/api/city/pune/citizen/closures").json()
    assert cl["has_published_alert"] is True
    assert cl["closed_bridge_ids"] == [bid]
    assert cl["advisory_note"] == "Persistence test alert"
