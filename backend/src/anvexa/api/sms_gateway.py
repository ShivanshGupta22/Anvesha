"""httpSMS CloudEvents SMS-to-Admin gateway parser and privacy-safe atomic inbox store.

Zero hardcoded phone numbers, tokens, or city names. Raw citizen phone numbers are
hashed with SHA-256 (salted via ANVEXA_SMS_HASH_SALT or secret fallback) and NEVER
written to disk or exposed to the Admin UI.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

E164_RE = re.compile(r"^\+[1-9]\d{6,14}$")
MAX_REPORTS_PER_CITY = 500
MAX_NOTE_LEN = 120

PROFILE_MAP: dict[str, str] = {
    "STD": "fastest",
    "FASTEST": "fastest",
    "STANDARD": "fastest",
    "WOMAN": "woman",
    "WOMEN": "woman",
    "SENIOR": "senior",
    "ELDER": "senior",
    "PREG": "pregnant",
    "PREGNANT": "pregnant",
    "CHILD": "child",
    "STROLLER": "child",
    "WHEEL": "wheelchair",
    "WHEELCHAIR": "wheelchair",
    "STEPFREE": "wheelchair",
}

KIND_MAP: dict[str, Literal["assist", "blocked", "crowded", "dark", "safe", "transport", "emergency"]] = {
    "ASSIST": "assist",
    "HELP": "assist",
    "SOS": "emergency",
    "EMERGENCY": "emergency",
    "EMERG": "emergency",
    "URGENT": "emergency",
    "TRANSPORT": "transport",
    "TRANS": "transport",
    "RIDE": "transport",
    "SHUTTLE": "transport",
    "BLOCKED": "blocked",
    "BLOCK": "blocked",
    "CLOSED": "blocked",
    "CROWDED": "crowded",
    "CROWD": "crowded",
    "BUSY": "crowded",
    "DARK": "dark",
    "UNSAFE": "dark",
    "UNLIT": "dark",
    "SAFE": "safe",
}

_REPORTS_LOCK = threading.RLock()


def _hash_salt() -> str:
    salt = os.environ.get("ANVEXA_SMS_HASH_SALT", "").strip()
    if salt:
        return salt
    return "anvexa-local-dev-salt"


def _cap_reports(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep up to MAX_REPORTS_PER_CITY items, evicting resolved reports before open ones."""
    if len(items) <= MAX_REPORTS_PER_CITY:
        return items
    overflow = len(items) - MAX_REPORTS_PER_CITY
    drop_indices: set[int] = set()
    # Evict oldest dismissed/acknowledged first
    for idx in range(len(items) - 1, -1, -1):
        if len(drop_indices) >= overflow:
            break
        if items[idx].get("status") != "open":
            drop_indices.add(idx)
    # If still over cap, evict oldest open items
    for idx in range(len(items) - 1, -1, -1):
        if len(drop_indices) >= overflow:
            break
        if idx not in drop_indices:
            drop_indices.add(idx)
    return [item for idx, item in enumerate(items) if idx not in drop_indices]


def hash_sender_phone(phone: str) -> str:
    """One-way salted SHA-256 short sender identifier so raw phone numbers are never stored."""
    digest = hashlib.sha256(f"{_hash_salt()}:{phone.strip()}".encode("utf-8")).hexdigest()
    return f"sms-{digest[:10]}"


def hash_device_id(device_id: str) -> str:
    """One-way salted SHA-256 short identifier for direct Citizen web condition reports."""
    digest = hashlib.sha256(f"{_hash_salt()}:web:{device_id.strip()}".encode("utf-8")).hexdigest()
    return f"web-{digest[:10]}"


def sanitize_city_slug(raw: str) -> str:
    slug = raw.strip().lower()
    if not slug or not all(ch.isalnum() or ch in ("_", "-") for ch in slug):
        return ""
    return slug


def parse_anvexa_sms(content: str) -> dict[str, Any] | None:
    """Parse compact ANVEXA SMS payload.

    Format: ``ANVEXA|<CITY>|<LAT>,<LON>|<PROFILE>|<KIND>[|<NOTE>]``
    Returns ``None`` if message is not an ANVEXA-prefixed message (caller should ignore).
    Raises ``ValueError`` if it IS an ANVEXA message but malformed (bad coords/profile/kind).
    """
    text = (content or "").strip()
    if "|" not in text:
        return None
    parts = [p.strip() for p in text.split("|")]
    if not parts or parts[0].upper() != "ANVEXA":
        return None
    if len(parts) < 5:
        raise ValueError("Expected ANVEXA|CITY|LAT,LON|PROFILE|KIND[|NOTE]")

    city_id = sanitize_city_slug(parts[1])
    if not city_id:
        raise ValueError("Invalid city code in SMS")

    coord_parts = [c.strip() for c in parts[2].split(",")]
    if len(coord_parts) != 2:
        raise ValueError("Expected LAT,LON coordinates in SMS")
    try:
        lat = float(coord_parts[0])
        lon = float(coord_parts[1])
    except ValueError as exc:
        raise ValueError("Non-numeric coordinates in SMS") from exc
    if not (math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError("Coordinates out of valid WGS84 bounds")

    profile_key = parts[3].upper()
    profile = PROFILE_MAP.get(profile_key)
    if profile is None:
        raise ValueError(f"Unsupported rider profile code: {parts[3]}")

    kind_key = parts[4].upper()
    kind = KIND_MAP.get(kind_key)
    if kind is None:
        raise ValueError(f"Unsupported report kind code: {parts[4]}")

    note = " | ".join(parts[5:]).replace("\r", " ").replace("\n", " ").strip() if len(parts) > 5 else ""
    if len(note) > MAX_NOTE_LEN:
        note = note[:MAX_NOTE_LEN]

    return {
        "city_id": city_id,
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "profile": profile,
        "kind": kind,
        "note": note,
    }


def verify_webhook_secret(
    provided_header: str | None,
    authorization: str | None,
    client_host: str,
) -> tuple[bool, int, str]:
    """Fail-closed webhook verification matching ``_verify_admin_token`` semantics."""
    required = os.environ.get("ANVEXA_SMS_WEBHOOK_SECRET", "").strip()
    if not required:
        allow_insecure = os.environ.get("ANVEXA_ALLOW_INSECURE_LOCAL_ADMIN", "").strip() == "1"
        if allow_insecure and client_host in {"127.0.0.1", "::1", "localhost"}:
            return True, 200, ""
        return (
            False,
            503,
            "SMS webhook authentication is not configured (set ANVEXA_SMS_WEBHOOK_SECRET)",
        )
    provided = (provided_header or "").strip()
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if not provided or not hmac.compare_digest(provided, required):
        return False, 401, "Invalid or missing SMS webhook secret"
    return True, 200, ""


def _reports_path(reports_dir: Path, city_id: str) -> Path:
    safe_city = Path(city_id).name
    if safe_city != city_id or not sanitize_city_slug(safe_city):
        raise ValueError("Invalid city id")
    resolved_root = reports_dir.resolve()
    target = (reports_dir / f"{safe_city}.json").resolve()
    if not target.is_relative_to(resolved_root):
        raise ValueError("Invalid reports path")
    return target


def _load_reports_unlocked(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
    except (OSError, json.JSONDecodeError):
        return []
    return []


def _save_reports_unlocked(reports_dir: Path, path: Path, items: list[dict[str, Any]]) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(items, ensure_ascii=False, indent=2)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=reports_dir,
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def append_sms_report(
    reports_dir: Path,
    *,
    city_id: str,
    sender_phone: str,
    lat: float,
    lon: float,
    profile: str,
    kind: Literal["assist", "blocked", "crowded", "dark", "safe", "transport", "emergency"],
    note: str = "",
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "city_id": city_id,
        "sender_hash": hash_sender_phone(sender_phone),
        "source": "httpsms",
        "lat": round(float(lat), 6),
        "lon": round(float(lon), 6),
        "profile": profile,
        "kind": kind,
        "note": note,
        "status": "open",
        "received_at": datetime.now(timezone.utc).isoformat(),
    }
    with _REPORTS_LOCK:
        path = _reports_path(reports_dir, city_id)
        items = _load_reports_unlocked(path)
        items.insert(0, record)
        items = _cap_reports(items)
        _save_reports_unlocked(reports_dir, path, items)
    return record


def append_web_help_report(
    reports_dir: Path,
    *,
    city_id: str,
    device_id: str,
    lat: float,
    lon: float,
    profile: str,
    kind: Literal["safe", "transport", "emergency"],
    note: str = "",
) -> dict[str, Any]:
    if not (math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError("Coordinates out of valid WGS84 bounds")
    safe_note = (note or "").replace("\r", " ").replace("\n", " ").strip()[:MAX_NOTE_LEN]
    safe_profile = (profile or "fastest").strip().lower()[:32]
    record: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "city_id": city_id,
        "sender_hash": hash_device_id(device_id or "anon"),
        "source": "citizen_app",
        "lat": round(float(lat), 6),
        "lon": round(float(lon), 6),
        "profile": safe_profile,
        "kind": kind,
        "note": safe_note,
        "status": "open",
        "received_at": datetime.now(timezone.utc).isoformat(),
    }
    with _REPORTS_LOCK:
        path = _reports_path(reports_dir, city_id)
        items = _load_reports_unlocked(path)
        items.insert(0, record)
        items = _cap_reports(items)
        _save_reports_unlocked(reports_dir, path, items)
    return record


def list_reports(reports_dir: Path, city_id: str) -> list[dict[str, Any]]:
    with _REPORTS_LOCK:
        path = _reports_path(reports_dir, city_id)
        return _load_reports_unlocked(path)


def resolve_report(
    reports_dir: Path,
    city_id: str,
    report_id: str,
    status: Literal["open", "acknowledged", "dismissed"],
) -> dict[str, Any] | None:
    with _REPORTS_LOCK:
        path = _reports_path(reports_dir, city_id)
        items = _load_reports_unlocked(path)
        updated: dict[str, Any] | None = None
        for item in items:
            if item.get("id") == report_id:
                item["status"] = status
                item["resolved_at"] = datetime.now(timezone.utc).isoformat()
                updated = dict(item)
                break
        if updated is not None:
            _save_reports_unlocked(reports_dir, path, items)
        return updated
