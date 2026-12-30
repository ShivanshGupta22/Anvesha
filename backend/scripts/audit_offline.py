"""Reproducible offline browser audit for Anvexa (T36).

Audits the promoted React 19 + MapLibre GL + PMTiles app at
http://127.0.0.1:8000/ (Citizen) and /admin (Admin) using headless Chrome +
CDP over a stdlib RFC 6455 WebSocket client (zero extra pip dependencies):

- Blocks all external hosts via:
  `--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost`
- Enables SwiftShader WebGL for deterministic headless MapLibre rendering.
- Asserts zero JS `Runtime.exceptionThrown`, zero console/log errors, and zero
  external network requests across 2 consecutive cold-profile passes.
- Verifies HTTP endpoints: `/tiles/pune.pmtiles` (206),
  `/fonts/Noto%20Sans%20Medium/0-255.pbf` (200), `/sprites/light.json` (200),
  `/worker_router.js` (200), plus core API/phone-pack endpoints (200).
- Verifies zero external `http(s)://` URLs in `frontend/src/` and zero
  non-allowlisted external URLs in `frontend/dist/` (ignoring SVG/XML
  namespaces and transparently reporting static vendor license/doc strings).
- Verifies switching to Admin renders `PRE-BAKED` and `3.45%` cut-off via DOM
  evaluation, on both tab-switch and direct `/admin` reload.
- Captures `docs/evidence/citizen_offline.png` and
  `docs/evidence/admin_offline.png` (1440x900). Optional `--timeline-dir`
  copies the same PNGs for UI timeline attachment.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "frontend" / "src"
DIST_DIR = ROOT / "frontend" / "dist"
EVIDENCE_DIR = ROOT / "docs" / "evidence"
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_EXPECTED_CUTOFF = "3.45%"
PUNE_PRESETS_INDEX = ROOT / "data" / "presets" / "pune" / "index.json"


def load_expected_pune_40k_cutoff() -> str:
    """Read expected Pune 40k cut-off percentage from data/presets/pune/index.json."""
    try:
        if PUNE_PRESETS_INDEX.is_file():
            raw = json.loads(PUNE_PRESETS_INDEX.read_text(encoding="utf-8"))
            for item in raw.get("presets") or []:
                if isinstance(item, dict) and item.get("id") == "flood_40k":
                    pct = item.get("pct_cut_off")
                    if isinstance(pct, (int, float)):
                        return f"{float(pct):.2f}%"
    except (OSError, ValueError):
        pass
    return DEFAULT_EXPECTED_CUTOFF

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

URL_RE = re.compile(r"https?://[^\s'\"`<>)]+", re.I)
LOCAL_URL_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?(/|$)", re.I)
XML_NAMESPACE_URLS = {
    "http://www.w3.org/2000/svg",
    "http://www.w3.org/1998/Math/MathML",
    "http://www.w3.org/1999/xlink",
    "http://www.w3.org/1999/xhtml",
    "http://www.w3.org/XML/1998/namespace",
}
# Static non-fetched license / attribution / error-help strings baked into
# third-party npm packages (React, Tailwind, MapLibre GL, PMTiles, Noto OFL).
VENDOR_STATIC_ALLOWLIST_PREFIXES = (
    "https://tailwindcss.com",
    "https://react.dev/errors/",
    "https://maplibre.org/",
    "https://maplibre.invalid/",
    "https://github.com/maplibre/maplibre-gl-js/",
    "https://github.com/mapbox/mapbox-gl-js/issues/",
    "https://github.com/protomaps/PMTiles/",
    "https://github.com/notofonts",
    "https://scripts.sil.org/OFL",
)


def find_browser() -> str:
    for p in CHROME_CANDIDATES:
        if Path(p).is_file():
            return p
    for name in ("chrome", "google-chrome", "chromium", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError("No Chromium/Chrome/Edge browser found for offline audit.")


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def check_no_external_urls() -> dict[str, Any]:
    src_exts = {".ts", ".tsx", ".js", ".jsx", ".css", ".html", ".json", ".webmanifest"}
    dist_exts = {".html", ".css", ".js", ".webmanifest", ".json", ".svg", ".txt"}

    src_bad: list[str] = []
    for p in sorted(SRC_DIR.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in src_exts:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for m in URL_RE.finditer(text):
            u = m.group(0)
            if LOCAL_URL_RE.match(u) or u in XML_NAMESPACE_URLS:
                continue
            src_bad.append(f"{p.relative_to(ROOT)}: {u}")

    dist_bad: list[str] = []
    dist_vendor_static: set[str] = set()
    for p in sorted(DIST_DIR.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in dist_exts:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for m in URL_RE.finditer(text):
            u = m.group(0)
            if LOCAL_URL_RE.match(u) or u in XML_NAMESPACE_URLS:
                continue
            if u.startswith(VENDOR_STATIC_ALLOWLIST_PREFIXES):
                dist_vendor_static.add(u)
            else:
                dist_bad.append(f"{p.relative_to(ROOT)}: {u}")

    if src_bad:
        raise AssertionError(f"External URLs found in frontend/src: {src_bad}")
    if dist_bad:
        raise AssertionError(f"Non-allowlisted external URLs found in frontend/dist: {dist_bad}")

    return {
        "status": "CLEAN",
        "src_external_urls": src_bad,
        "dist_external_urls_non_allowlisted": dist_bad,
        "dist_bundled_vendor_static_strings": sorted(dist_vendor_static),
    }


def check_endpoints(base_url: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    checks: list[tuple[str, int, dict[str, str]]] = [
        ("/tiles/pune.pmtiles", 206, {"Range": "bytes=0-100"}),
        ("/fonts/Noto%20Sans%20Medium/0-255.pbf", 200, {}),
        ("/sprites/light.json", 200, {}),
        ("/worker_router.js", 200, {}),
        ("/api/cities", 200, {}),
        ("/api/city/pune/base", 200, {}),
        ("/api/city/pune/basemap", 200, {}),
        ("/api/city/pune/citizen/closures", 200, {}),
        ("/phone-pack/pune/manifest.json", 200, {}),
    ]
    for path, expected_status, headers in checks:
        req = urllib.request.Request(f"{base_url}{path}", headers=headers)
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = resp.read()
            if resp.status != expected_status:
                raise AssertionError(
                    f"{path} returned HTTP {resp.status}, expected {expected_status}"
                )
            out[path] = {"status": resp.status, "bytes": len(body)}
    return out


class CDPClient:
    """Minimal stdlib RFC 6455 WebSocket client for Chrome DevTools Protocol."""

    def __init__(self, ws_url: str, timeout: float = 30.0) -> None:
        parsed = urllib.parse.urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        self.sock.sendall(handshake.encode("ascii"))

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP WebSocket handshake closed early")
            buf += chunk
        header_bytes, leftover = buf.split(b"\r\n\r\n", 1)
        header_text = header_bytes.decode("latin-1")
        if " 101 " not in header_text.splitlines()[0]:
            raise RuntimeError(f"Unexpected CDP handshake status: {header_text.splitlines()[0]}")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept not in header_text:
            raise RuntimeError("Invalid Sec-WebSocket-Accept from Chrome")

        self._rx = bytearray(leftover)
        self._next_id = 0
        self.events: list[dict[str, Any]] = []

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def _recv_exact(self, n: int) -> bytes:
        while len(self._rx) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("CDP WebSocket connection closed")
            self._rx.extend(chunk)
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask_key = os.urandom(4)
        header = bytearray([0x80 | opcode])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> dict[str, Any]:
        fragments: list[bytes] = []
        while True:
            b0, b1 = self._recv_exact(2)
            fin = (b0 & 0x80) != 0
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F
            if length == 126:
                (length,) = struct.unpack("!H", self._recv_exact(2))
            elif length == 127:
                (length,) = struct.unpack("!Q", self._recv_exact(8))
            mask_key = self._recv_exact(4) if masked else b""
            data = self._recv_exact(length)
            if masked:
                data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))

            if opcode == 0x9:  # ping -> pong
                self._send_frame(0xA, data)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:  # close
                raise EOFError("CDP WebSocket closed by browser")
            if opcode in (0x1, 0x0):
                fragments.append(data)
                if fin:
                    return json.loads(b"".join(fragments).decode("utf-8"))

    def send(self, method: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
        self._next_id += 1
        cmd_id = self._next_id
        msg: dict[str, Any] = {"id": cmd_id, "method": method}
        if params:
            msg["params"] = params
        self._send_frame(0x1, json.dumps(msg).encode("utf-8"))

        deadline = time.monotonic() + timeout
        old_timeout = self.sock.gettimeout()
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"CDP command timed out: {method}")
                self.sock.settimeout(remaining)
                resp = self._recv_message()
                if resp.get("id") == cmd_id:
                    if "error" in resp:
                        raise RuntimeError(f"CDP error in {method}: {resp['error']}")
                    return resp.get("result", {})
                if "method" in resp:
                    self.events.append(resp)
        finally:
            self.sock.settimeout(old_timeout)

    def pump(self, duration_s: float) -> None:
        deadline = time.monotonic() + duration_s
        old_timeout = self.sock.gettimeout()
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.sock.settimeout(min(remaining, 0.25))
                try:
                    resp = self._recv_message()
                    if "method" in resp:
                        self.events.append(resp)
                except (socket.timeout, TimeoutError):
                    continue
        finally:
            self.sock.settimeout(old_timeout)

    def evaluate(self, expression: str) -> Any:
        res = self.send(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS eval exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def wait_for(self, expression: str, timeout_s: float = 25.0, poll_s: float = 0.25) -> Any:
        deadline = time.monotonic() + timeout_s
        last_val: Any = None
        while time.monotonic() < deadline:
            last_val = self.evaluate(expression)
            if last_val:
                return last_val
            self.pump(poll_s)
        raise TimeoutError(f"Timed out waiting for JS condition ({last_val!r}): {expression[:120]}")

    def screenshot(self, out_path: Path) -> int:
        res = self.send("Page.captureScreenshot", {"format": "png"}, timeout=30.0)
        raw = base64.b64decode(res["data"])
        out_path.write_bytes(raw)
        if len(raw) < 10_000:
            raise AssertionError(f"Screenshot too small ({len(raw)} bytes): {out_path}")
        return len(raw)


def wait_for_cdp_target(port: int, timeout_s: float = 15.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as resp:
                targets = json.loads(resp.read().decode("utf-8"))
                for t in targets:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        return str(t["webSocketDebuggerUrl"])
        except Exception:
            time.sleep(0.2)
    raise TimeoutError(f"Chrome CDP endpoint did not become ready on port {port}")


def summarize_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    exceptions: list[str] = []
    console_errors: list[str] = []
    log_errors: list[str] = []
    external_requests: list[str] = []
    local_responses: dict[str, list[int]] = {}
    failed_requests: list[str] = []
    console_warnings: list[str] = []

    for ev in events:
        method = ev.get("method")
        params = ev.get("params", {})
        if method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails", {})
            desc = (
                details.get("exception", {}).get("description")
                or details.get("text")
                or str(details)
            )
            exceptions.append(desc)
        elif method == "Runtime.consoleAPICalled":
            ctype = params.get("type")
            args = [str(a.get("value", a.get("description", ""))) for a in params.get("args", [])]
            msg = " ".join(args)
            if ctype == "error":
                console_errors.append(msg)
            elif ctype == "warning":
                console_warnings.append(msg[:200])
        elif method == "Log.entryAdded":
            entry = params.get("entry", {})
            if entry.get("level") == "error":
                log_errors.append(f"{entry.get('source')}: {entry.get('text')} ({entry.get('url', '')})")
        elif method == "Network.requestWillBeSent":
            url = str(params.get("request", {}).get("url", ""))
            if url.lower().startswith(("http://", "https://")) and not LOCAL_URL_RE.match(url):
                external_requests.append(url)
        elif method == "Network.responseReceived":
            resp = params.get("response", {})
            url = str(resp.get("url", ""))
            status = int(resp.get("status", 0))
            if LOCAL_URL_RE.match(url):
                parsed = urllib.parse.urlparse(url)
                path = parsed.path
                local_responses.setdefault(path, []).append(status)
        elif method == "Network.loadingFailed":
            if not params.get("canceled"):
                failed_requests.append(
                    f"{params.get('type')}: {params.get('errorText')} (reqId={params.get('requestId')})"
                )

    return {
        "exceptions": exceptions,
        "console_errors": console_errors,
        "log_errors": log_errors,
        "console_warnings_count": len(console_warnings),
        "external_requests": external_requests,
        "failed_requests": failed_requests,
        "browser_statuses": {
            k: sorted(set(v))
            for k, v in local_responses.items()
            if k in {
                "/tiles/pune.pmtiles",
                "/sprites/light.json",
                "/worker_router.js",
            }
            or (k.startswith("/fonts/") and k.endswith(".pbf"))
        },
    }


def run_pass(
    browser: str,
    run_idx: int,
    timeline_dir: Path | None,
    *,
    base_url: str,
    expected_cutoff: str,
) -> dict[str, Any]:
    port = pick_free_port()
    cit_png = EVIDENCE_DIR / "citizen_offline.png"
    adm_png = EVIDENCE_DIR / "admin_offline.png"
    expected_cutoff_js = json.dumps(expected_cutoff)

    with tempfile.TemporaryDirectory(
        prefix=f"anvexa_audit_{run_idx}_",
        ignore_cleanup_errors=True,
    ) as profile_dir:
        cmd = [
            browser,
            "--headless=new",
            f"--remote-debugging-port={port}",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-gpu-sandbox",
            "--enable-unsafe-swiftshader",
            "--use-gl=angle",
            "--use-angle=swiftshader-webgl",
            "--ignore-gpu-blocklist",
            f"--user-data-dir={profile_dir}",
            "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost",
            "--window-size=1440,900",
            "about:blank",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        cdp: CDPClient | None = None
        try:
            ws_url = wait_for_cdp_target(port, timeout_s=15.0)
            cdp = CDPClient(ws_url, timeout=30.0)
            cdp.send("Page.enable")
            cdp.send("Runtime.enable")
            cdp.send("Network.enable")
            cdp.send("Log.enable")
            cdp.send(
                "Emulation.setDeviceMetricsOverride",
                {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False},
            )

            # 1) Citizen ('/')
            cdp.send("Page.navigate", {"url": f"{base_url}/"})
            cdp.wait_for(
                """(() => {
                    if (document.readyState !== 'complete') return false;
                    const c = document.querySelector('canvas.maplibregl-canvas');
                    if (!c || c.width < 200 || c.height < 200) return false;
                    const txt = document.body ? document.body.innerText : '';
                    return txt.includes('Citizen') && txt.includes('Admin');
                })()""",
                timeout_s=25.0,
            )
            # Wait for PMTiles range response + SwiftShader vector tile paint settle.
            cdp.pump(3.0)
            webgl_renderer = cdp.evaluate(
                """(() => {
                    const c = document.createElement('canvas');
                    const gl = c.getContext('webgl2') || c.getContext('webgl');
                    if (!gl) return 'NO_WEBGL';
                    const ext = gl.getExtension('WEBGL_debug_renderer_info');
                    return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
                })()"""
            )
            cit_bytes = cdp.screenshot(cit_png)
            if timeline_dir is not None:
                shutil.copy2(cit_png, timeline_dir / "citizen_offline.png")

            # 2) Interactive tab click to Admin — verify PRE-BAKED & expected cut-off in DOM.
            clicked = cdp.evaluate(
                """(() => {
                    const btns = Array.from(document.querySelectorAll('[role="tab"]'));
                    const adm = btns.find(b => b.textContent && /Admin/i.test(b.textContent.trim()));
                    if (!adm) return false;
                    adm.click();
                    return true;
                })()"""
            )
            if not clicked:
                raise AssertionError("Could not find Admin tab button on Citizen page")

            cdp.wait_for(
                f"""(() => {{
                    const txt = document.body ? document.body.innerText : '';
                    return txt.includes('PRE-BAKED') && txt.includes({expected_cutoff_js});
                }})()""",
                timeout_s=20.0,
            )
            cdp.pump(2.0)
            switch_check = cdp.evaluate(
                f"""(() => {{
                    const txt = document.body ? document.body.innerText : '';
                    return {{
                        pathname: window.location.pathname,
                        has_prebaked: txt.includes('PRE-BAKED'),
                        has_expected_cutoff: txt.includes({expected_cutoff_js}),
                        has_cutoff_label: /cut[- ]off/i.test(txt),
                    }};
                }})()"""
            )

            # 3) Direct /admin reload — verify cold route + screenshot.
            cdp.send("Page.navigate", {"url": f"{base_url}/admin"})
            cdp.wait_for(
                f"""(() => {{
                    if (document.readyState !== 'complete') return false;
                    const c = document.querySelector('canvas.maplibregl-canvas');
                    if (!c || c.width < 200 || c.height < 200) return false;
                    const txt = document.body ? document.body.innerText : '';
                    return txt.includes('PRE-BAKED') && txt.includes({expected_cutoff_js});
                }})()""",
                timeout_s=25.0,
            )
            cdp.pump(3.0)
            admin_check = cdp.evaluate(
                f"""(() => {{
                    const txt = document.body ? document.body.innerText : '';
                    return {{
                        pathname: window.location.pathname,
                        has_prebaked: txt.includes('PRE-BAKED'),
                        has_expected_cutoff: txt.includes({expected_cutoff_js}),
                        has_cutoff_label: /cut[- ]off/i.test(txt),
                        canvas_count: document.querySelectorAll('canvas.maplibregl-canvas').length,
                    }};
                }})()"""
            )
            adm_bytes = cdp.screenshot(adm_png)
            if timeline_dir is not None:
                shutil.copy2(adm_png, timeline_dir / "admin_offline.png")

            ev_summary = summarize_events(cdp.events)
        finally:
            if cdp is not None:
                cdp.close()
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    assert switch_check["has_prebaked"] and switch_check["has_expected_cutoff"], (
        f"Run {run_idx}: Tab switch to Admin missing PRE-BAKED/{expected_cutoff}: {switch_check}"
    )
    assert admin_check["has_prebaked"] and admin_check["has_expected_cutoff"], (
        f"Run {run_idx}: Direct /admin missing PRE-BAKED/{expected_cutoff}: {admin_check}"
    )
    assert not ev_summary["exceptions"], (
        f"Run {run_idx}: JS exceptions thrown: {ev_summary['exceptions']}"
    )
    assert not ev_summary["console_errors"], (
        f"Run {run_idx}: Console errors: {ev_summary['console_errors']}"
    )
    assert not ev_summary["log_errors"], (
        f"Run {run_idx}: Browser log errors: {ev_summary['log_errors']}"
    )
    assert not ev_summary["external_requests"], (
        f"Run {run_idx}: External network requests attempted: {ev_summary['external_requests']}"
    )
    pmtiles_statuses = ev_summary["browser_statuses"].get("/tiles/pune.pmtiles", [])
    assert 206 in pmtiles_statuses, (
        f"Run {run_idx}: Browser did not receive HTTP 206 for /tiles/pune.pmtiles: {ev_summary['browser_statuses']}"
    )

    return {
        "run": run_idx,
        "webgl_renderer": webgl_renderer,
        "citizen_png": str(cit_png),
        "citizen_bytes": cit_bytes,
        "admin_png": str(adm_png),
        "admin_bytes": adm_bytes,
        "tab_switch_admin_check": switch_check,
        "direct_admin_check": admin_check,
        "runtime_exceptions": len(ev_summary["exceptions"]),
        "console_errors": len(ev_summary["console_errors"]),
        "log_errors": len(ev_summary["log_errors"]),
        "external_requests": len(ev_summary["external_requests"]),
        "console_warnings_count": ev_summary["console_warnings_count"],
        "failed_requests": ev_summary["failed_requests"],
        "browser_statuses": ev_summary["browser_statuses"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline React+MapLibre+PMTiles CDP audit")
    parser.add_argument(
        "--base-url",
        type=str,
        default=DEFAULT_BASE_URL,
        help="Base URL of the local Anvexa server (default: http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--timeline-dir",
        type=Path,
        default=None,
        help="Optional directory to save copies of citizen_offline.png and admin_offline.png",
    )
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")
    expected_cutoff = load_expected_pune_40k_cutoff()

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    if args.timeline_dir is not None:
        args.timeline_dir.mkdir(parents=True, exist_ok=True)

    browser = find_browser()
    url_audit = check_no_external_urls()
    endpoint_checks = check_endpoints(base_url)

    report: dict[str, Any] = {
        "browser": browser,
        "base_url": base_url,
        "expected_pune_40k_cutoff": expected_cutoff,
        "stack": "React 19 + MapLibre GL + PMTiles",
        "offline_flag": "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost",
        "external_url_audit": url_audit,
        "endpoint_checks": endpoint_checks,
        "passes": [],
    }
    for run_idx in (1, 2):
        report["passes"].append(
            run_pass(
                browser,
                run_idx,
                args.timeline_dir,
                base_url=base_url,
                expected_cutoff=expected_cutoff,
            )
        )

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
