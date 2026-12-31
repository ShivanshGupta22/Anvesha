"""Local-first place search index and cached/throttled Nominatim proxy."""

from __future__ import annotations

import inspect
import json
import logging
import math
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import h3

from anvexa.api.schemas import (
    BridgeItem,
    FacilityItem,
    HexZone,
    PlaceKind,
    PlaceSearchResponse,
    PlaceSearchResult,
)

if TYPE_CHECKING:
    from anvexa.api.loader import LiveCityBundle

logger = logging.getLogger(__name__)

_WORD_SPLIT_RE = re.compile(r"[\s\-_/(),.]+")
_BRIDGE_DEDUP_RADIUS_M = 150.0
_EARTH_RADIUS_M = 6_371_000.0
_BRIDGE_KIND_SUBTITLES: dict[str, str] = {
    "river_bridge": "River bridge",
    "dry_flyover": "Flyover",
    "underpass": "Underpass",
    "arterial": "Arterial",
}
_WARD_PROP_KEYS: tuple[str, ...] = (
    "ward_name",
    "wardname",
    "Name2",
    "Name1",
    "NAME",
    "name",
    "prabhag",
    "ward_id",
)


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = phi2 - phi1
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi * 0.5) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam * 0.5) ** 2
    return 2.0 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _bbox_contains(bbox_full: tuple[float, float, float, float], lon: float, lat: float) -> bool:
    if not (math.isfinite(lon) and math.isfinite(lat)):
        return False
    min_lon, min_lat, max_lon, max_lat = bbox_full
    return min_lon <= lon <= max_lon and min_lat <= lat <= max_lat


def _point_in_polygon(lon: float, lat: float, polygon: Sequence[tuple[float, float]]) -> bool:
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    x, y = lon, lat
    x1, y1 = polygon[n - 1]
    for x2, y2 in polygon:
        if (y1 > y) != (y2 > y):
            denom = y2 - y1
            if denom != 0.0:
                x_intersect = (x2 - x1) * (y - y1) / denom + x1
                if x < x_intersect:
                    inside = not inside
        x1, y1 = x2, y2
    return inside


def _ring_centroid(ring: Sequence[Sequence[float]]) -> tuple[float, float, float] | None:
    pts: list[tuple[float, float]] = []
    for pt in ring:
        if len(pt) < 2:
            continue
        x, y = float(pt[0]), float(pt[1])
        if math.isfinite(x) and math.isfinite(y):
            pts.append((x, y))
    if len(pts) < 3:
        if not pts:
            return None
        return (
            sum(p[0] for p in pts) / len(pts),
            sum(p[1] for p in pts) / len(pts),
            0.0,
        )
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    area2 = 0.0
    cx_acc = 0.0
    cy_acc = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx_acc += (x0 + x1) * cross
        cy_acc += (y0 + y1) * cross
    if abs(area2) > 1e-12:
        return cx_acc / (3.0 * area2), cy_acc / (3.0 * area2), abs(area2) * 0.5
    unique = pts[:-1]
    return (
        sum(p[0] for p in unique) / len(unique),
        sum(p[1] for p in unique) / len(unique),
        0.0,
    )


def _geometry_centroid(geometry: dict[str, Any] | None) -> tuple[float, float] | None:
    if not isinstance(geometry, dict):
        return None
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if not coords:
        return None
    if gtype == "Polygon" and isinstance(coords, list) and coords:
        c = _ring_centroid(coords[0])
        return (c[0], c[1]) if c is not None else None
    if gtype == "MultiPolygon" and isinstance(coords, list):
        best: tuple[float, float, float] | None = None
        for poly in coords:
            if isinstance(poly, list) and poly:
                c = _ring_centroid(poly[0])
                if c is not None and (best is None or c[2] > best[2]):
                    best = c
        return (best[0], best[1]) if best is not None else None
    return None


def _match_rank(norm_name: str, norm_q: str) -> int | None:
    if not norm_name or not norm_q:
        return None
    if norm_name == norm_q:
        return 0
    if norm_name.startswith(norm_q):
        return 1
    for tok in _WORD_SPLIT_RE.split(norm_name):
        if tok and tok.startswith(norm_q):
            return 2
    if norm_q in norm_name:
        return 3
    return None


@dataclass(frozen=True)
class LocalPlaceEntry:
    """Indexed city place record used for local-first autocomplete and matching."""

    id: str
    name: str
    norm_name: str
    subtitle: str
    kind: PlaceKind
    lat: float
    lon: float
    facility_id: str | None = None
    station_name: str | None = None
    ward_hint: str | None = None
    bridge_id: str | None = None
    station_keys: tuple[str, ...] = ()
    bridge_ids: tuple[str, ...] = ()


class LocalPlaceIndex:
    """In-memory local place search index over facilities, bridges, metro, and wards."""

    def __init__(self, entries: Sequence[LocalPlaceEntry] = ()) -> None:
        self.entries: tuple[LocalPlaceEntry, ...] = tuple(entries)

    def query(self, query_text: str, *, limit: int = 8) -> list[LocalPlaceEntry]:
        norm_q = _normalize_text(query_text)
        if not norm_q or limit <= 0:
            return []
        scored: list[tuple[int, int, str, str, LocalPlaceEntry]] = []
        for entry in self.entries:
            rank = _match_rank(entry.norm_name, norm_q)
            if rank is not None:
                scored.append((rank, len(entry.norm_name), entry.norm_name, entry.id, entry))
        scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        return [item[4] for item in scored[:limit]]


def _extract_ward_label(props: dict[str, Any] | None) -> str:
    if not isinstance(props, dict):
        return ""
    for key in _WARD_PROP_KEYS:
        raw = props.get(key)
        if raw is None:
            continue
        label = str(raw).strip()
        if label and label.lower() != "unassigned":
            return label
    return ""


def build_local_place_index(
    live: LiveCityBundle | None,
    fallback_facilities: Sequence[FacilityItem] = (),
    fallback_bridges: Sequence[BridgeItem] = (),
) -> LocalPlaceIndex:
    """Build a deduplicated LocalPlaceIndex from a live bundle or fallback items."""
    entries: list[LocalPlaceEntry] = []

    facilities = list(live.facilities) if (live is not None and live.facilities) else list(fallback_facilities)
    for fac in facilities:
        lat, lon = float(fac.lat), float(fac.lon)
        name = fac.name.strip() or fac.id
        norm_name = _normalize_text(name)
        if not norm_name or not (math.isfinite(lat) and math.isfinite(lon)):
            continue
        entries.append(
            LocalPlaceEntry(
                id=fac.id,
                name=name,
                norm_name=norm_name,
                subtitle=fac.type.capitalize(),
                kind="facility",
                lat=lat,
                lon=lon,
                facility_id=fac.id,
            )
        )

    bridges = list(live.bridges) if (live is not None and live.bridges) else list(fallback_bridges)
    # Group bridges with identical normalized name within 150 m into a single entry.
    bridge_groups: list[dict[str, Any]] = []
    for br in bridges:
        lat, lon = float(br.lat), float(br.lon)
        name = br.name.strip() or br.id
        norm_name = _normalize_text(name)
        if not norm_name or not (math.isfinite(lat) and math.isfinite(lon)):
            continue
        matched_group: dict[str, Any] | None = None
        for grp in bridge_groups:
            if grp["norm_name"] == norm_name and _haversine_m(lat, lon, grp["lat"], grp["lon"]) <= _BRIDGE_DEDUP_RADIUS_M:
                matched_group = grp
                break
        if matched_group is None:
            bridge_groups.append(
                {
                    "id": br.id,
                    "name": name,
                    "norm_name": norm_name,
                    "subtitle": _BRIDGE_KIND_SUBTITLES.get(br.kind, "Bridge"),
                    "lat": lat,
                    "lon": lon,
                    "bridge_ids": [br.id],
                }
            )
        else:
            matched_group["bridge_ids"].append(br.id)

    for grp in bridge_groups:
        entries.append(
            LocalPlaceEntry(
                id=grp["id"],
                name=grp["name"],
                norm_name=grp["norm_name"],
                subtitle=grp["subtitle"],
                kind="bridge",
                lat=grp["lat"],
                lon=grp["lon"],
                bridge_id=grp["id"],
                bridge_ids=tuple(grp["bridge_ids"]),
            )
        )

    if live is not None and live.metro_stations:
        metro_by_norm: dict[str, dict[str, Any]] = {}
        for st in live.metro_stations:
            raw_lon = float(st.get("lon", float("nan")))
            raw_lat = float(st.get("lat", float("nan")))
            if not (math.isfinite(raw_lat) and math.isfinite(raw_lon)):
                continue
            sname = str(st.get("station_name") or "").strip()
            stop_name = str(st.get("stop_name") or "").strip()
            stop_id = str(st.get("stop_id") or "").strip()
            matched_ug = str(st.get("matched_underground_name") or "").strip()
            label = sname or stop_name or stop_id
            norm_name = _normalize_text(label)
            if not norm_name:
                continue
            sid = stop_id or label
            keys = {k.lower() for k in (sname, stop_name, stop_id, matched_ug, sid) if k}
            existing = metro_by_norm.get(norm_name)
            if existing is None:
                metro_by_norm[norm_name] = {
                    "id": sid,
                    "name": label,
                    "norm_name": norm_name,
                    "lat": raw_lat,
                    "lon": raw_lon,
                    "keys": set(keys),
                }
            else:
                existing["keys"].update(keys)
                prefer_new = (":" in existing["id"] and ":" not in sid) or (
                    (":" in existing["id"]) == (":" in sid) and sid < existing["id"]
                )
                if prefer_new:
                    existing["id"] = sid
                    existing["lat"] = raw_lat
                    existing["lon"] = raw_lon
        for m in metro_by_norm.values():
            entries.append(
                LocalPlaceEntry(
                    id=f"metro:{m['id']}" if not m["id"].startswith("metro:") else m["id"],
                    name=m["name"],
                    norm_name=m["norm_name"],
                    subtitle="Metro station",
                    kind="metro",
                    lat=m["lat"],
                    lon=m["lon"],
                    station_name=m["name"],
                    station_keys=tuple(sorted(m["keys"])),
                )
            )

    if live is not None and isinstance(live.wards_geojson, dict):
        seen_wards: set[str] = set()
        for feat in live.wards_geojson.get("features") or ():
            if not isinstance(feat, dict):
                continue
            label = _extract_ward_label(feat.get("properties"))
            norm_name = _normalize_text(label)
            if not norm_name or norm_name in seen_wards:
                continue
            centroid = _geometry_centroid(feat.get("geometry"))
            if centroid is None:
                continue
            lon, lat = centroid
            if not (math.isfinite(lon) and math.isfinite(lat)):
                continue
            seen_wards.add(norm_name)
            entries.append(
                LocalPlaceEntry(
                    id=f"ward:{norm_name}",
                    name=label,
                    norm_name=norm_name,
                    subtitle="Ward",
                    kind="ward",
                    lat=lat,
                    lon=lon,
                    ward_hint=label,
                )
            )

    return LocalPlaceIndex(entries)


def _default_nominatim_fetch(url: str, timeout_s: float, headers: dict[str, str]) -> bytes:
    req = urllib.request.Request(url, headers=headers, method="GET")
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as resp:
        return resp.read()


class NominatimProxy:
    """Thread-safe LRU/TTL cache + global >= 1s throttled Nominatim search proxy."""

    def __init__(
        self,
        *,
        max_entries: int = 512,
        ttl_s: float = 3600.0,
        min_interval_s: float = 1.0,
        timeout_s: float = 3.5,
        user_agent: str = "ANVEXA-ResilientMobility/1.0 (+local-proxy)",
        fetch_fn: Callable[..., Any] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._max_entries = max(0, int(max_entries))
        self._ttl_s = max(0.0, float(ttl_s))
        self._min_interval_s = max(0.0, float(min_interval_s))
        self._timeout_s = float(timeout_s)
        self._user_agent = user_agent
        self._fetch_fn = fetch_fn if fetch_fn is not None else _default_nominatim_fetch
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._cache: OrderedDict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._rate_lock = threading.Lock()
        self._last_request_ts: float | None = None
        self._fetch_arity = self._detect_fetch_arity(self._fetch_fn)

    @staticmethod
    def _detect_fetch_arity(fn: Callable[..., Any]) -> int:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return 3
        params = list(sig.parameters.values())
        if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
            return 3
        pos = [
            p
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        return len(pos)

    def _call_fetch(self, url: str) -> Any:
        headers = {
            "User-Agent": self._user_agent,
            "Accept": "application/json",
        }
        if self._fetch_arity <= 1:
            return self._fetch_fn(url)
        if self._fetch_arity == 2:
            return self._fetch_fn(url, self._timeout_s)
        return self._fetch_fn(url, self._timeout_s, headers)

    def search(
        self,
        city_id: str,
        query: str,
        bbox_full: tuple[float, float, float, float],
    ) -> tuple[list[dict[str, Any]], str]:
        norm_q = _normalize_text(query)
        if not norm_q:
            return [], "ok"

        cache_key = (city_id, norm_q)
        now = self._clock_fn()
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                expires_at, items = cached
                if now < expires_at:
                    self._cache.move_to_end(cache_key)
                    return [dict(it) for it in items], "ok"
                self._cache.pop(cache_key, None)

        min_lon, min_lat, max_lon, max_lat = bbox_full
        viewbox = f"{min_lon},{max_lat},{max_lon},{min_lat}"
        qs = urllib.parse.urlencode(
            {
                "q": norm_q,
                "viewbox": viewbox,
                "bounded": "1",
                "format": "jsonv2",
                "limit": "6",
                "addressdetails": "0",
            }
        )
        url = f"https://nominatim.openstreetmap.org/search?{qs}"

        wait_s = 0.0
        with self._rate_lock:
            cur_ts = self._clock_fn()
            if self._last_request_ts is None or self._min_interval_s <= 0.0:
                scheduled_ts = cur_ts
            else:
                scheduled_ts = max(cur_ts, self._last_request_ts + self._min_interval_s)
                wait_s = scheduled_ts - cur_ts
            self._last_request_ts = scheduled_ts

        if wait_s > 0.0:
            self._sleep_fn(wait_s)

        try:
            raw_payload = self._call_fetch(url)
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code == 429:
                logger.warning("Nominatim rate-limited for city=%s", city_id)
                return [], "rate_limited"
            logger.warning("Nominatim HTTP %s for city=%s", exc.code, city_id)
            return [], "unavailable"
        except Exception as exc:
            if getattr(exc, "code", None) == 429 or getattr(exc, "status_code", None) == 429:
                logger.warning("Nominatim rate-limited for city=%s", city_id)
                return [], "rate_limited"
            logger.warning("Nominatim fetch failed for city=%s (%s)", city_id, type(exc).__name__)
            return [], "unavailable"

        try:
            if isinstance(raw_payload, bytes):
                parsed = json.loads(raw_payload.decode("utf-8", errors="replace"))
            elif isinstance(raw_payload, str):
                parsed = json.loads(raw_payload)
            else:
                parsed = raw_payload
        except Exception as exc:
            logger.warning("Nominatim parse failed for city=%s (%s)", city_id, type(exc).__name__)
            return [], "unavailable"

        if not isinstance(parsed, list):
            logger.warning("Nominatim returned non-list payload for city=%s", city_id)
            return [], "unavailable"

        items = [dict(item) for item in parsed if isinstance(item, dict)]

        if self._max_entries > 0 and self._ttl_s > 0.0:
            store_ts = self._clock_fn()
            with self._cache_lock:
                self._cache.pop(cache_key, None)
                while len(self._cache) >= self._max_entries:
                    self._cache.popitem(last=False)
                self._cache[cache_key] = (store_ts + self._ttl_s, [dict(it) for it in items])

        return items, "ok"


class _SpatialStatusHelper:
    """Fast reusable red-zone and ward lookup over H3 cells + synthetic hex polygons."""

    def __init__(self, live: LiveCityBundle | None, cut_off_hex_ids: set[str]) -> None:
        self._hex_ward_map: dict[str, str] = {}
        self._real_cut_off_by_res: dict[int, set[str]] = {}
        self._synthetic_cut_off_zones: list[HexZone] = []
        self._default_h3_res: int | None = None

        if live is not None:
            for hid, ward in zip(live.hex_ids, live.hex_wards):
                if hid and ward:
                    self._hex_ward_map[hid] = ward
                if self._default_h3_res is None and hid and h3.is_valid_cell(hid):
                    self._default_h3_res = h3.get_resolution(hid)
            for hz in live.hex_zones:
                if hz.hex_id and hz.ward:
                    self._hex_ward_map.setdefault(hz.hex_id, hz.ward)
                if self._default_h3_res is None and hz.hex_id and h3.is_valid_cell(hz.hex_id):
                    self._default_h3_res = h3.get_resolution(hz.hex_id)

        synthetic_ids: set[str] = set()
        for hx in cut_off_hex_ids:
            if hx and h3.is_valid_cell(hx):
                res = h3.get_resolution(hx)
                if self._default_h3_res is None:
                    self._default_h3_res = res
                self._real_cut_off_by_res.setdefault(res, set()).add(hx)
            elif hx:
                synthetic_ids.add(hx)

        if synthetic_ids and live is not None:
            self._synthetic_cut_off_zones = [
                hz for hz in live.hex_zones if hz.hex_id in synthetic_ids and len(hz.polygon) >= 3
            ]

    def check(self, lat: float, lon: float, ward_hint: str | None) -> tuple[bool, str | None]:
        for res, hset in self._real_cut_off_by_res.items():
            try:
                cell = h3.latlng_to_cell(lat, lon, res)
            except Exception:
                continue
            if cell in hset:
                return True, self._hex_ward_map.get(cell) or ward_hint

        for hz in self._synthetic_cut_off_zones:
            if _point_in_polygon(lon, lat, hz.polygon):
                return True, hz.ward or ward_hint

        ward = ward_hint
        if ward is None and self._default_h3_res is not None:
            try:
                cell = h3.latlng_to_cell(lat, lon, self._default_h3_res)
                ward = self._hex_ward_map.get(cell)
            except Exception:
                ward = ward_hint
        return False, ward


def _is_bridge_flooded(
    bridge_ids: tuple[str, ...],
    stage_m: float,
    live: LiveCityBundle | None,
    *,
    blocked_bridge_ids: set[str] | None = None,
    override_open_bridge_ids: set[str] | None = None,
) -> bool:
    if not bridge_ids:
        return False
    override_set = override_open_bridge_ids or set()
    blocked_set = blocked_bridge_ids or set()
    if any(bid in override_set for bid in bridge_ids):
        return False
    if any(bid in blocked_set for bid in bridge_ids):
        return True
    if stage_m <= 0.0 or live is None or not live.bridge_edge_ids:
        return False
    flood_hand_m = getattr(live, "flood_hand_m", None)
    if flood_hand_m is None or len(flood_hand_m) == 0:
        return False
    is_underpass = getattr(live, "is_underpass_edge", None)
    n_edges = len(flood_hand_m)
    for bid in bridge_ids:
        for eid in live.bridge_edge_ids.get(bid, ()):
            if 0 <= eid < n_edges:
                if is_underpass is not None and eid < len(is_underpass) and bool(is_underpass[eid]) and stage_m >= 0.25:
                    return True
                h = float(flood_hand_m[eid])
                if math.isfinite(h) and h <= stage_m:
                    return True
    return False


def _parse_nominatim_item(
    item: dict[str, Any],
    bbox_full: tuple[float, float, float, float],
) -> tuple[str, str, str, str, float, float] | None:
    try:
        lat = float(item["lat"])
        lon = float(item["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    if not _bbox_contains(bbox_full, lon, lat):
        return None

    raw_name = str(item.get("name") or "").strip()
    display_name = str(item.get("display_name") or "").strip()
    if raw_name:
        name = raw_name
        if display_name.lower().startswith(raw_name.lower() + ","):
            subtitle = display_name[len(raw_name) + 1 :].strip() or "Place"
        elif display_name and display_name != raw_name:
            subtitle = display_name
        else:
            subtitle = str(item.get("type") or item.get("category") or "Place").replace("_", " ").capitalize()
    elif display_name:
        parts = [p.strip() for p in display_name.split(",", 1)]
        name = parts[0]
        subtitle = parts[1] if len(parts) > 1 and parts[1] else "Place"
    else:
        return None

    norm_name = _normalize_text(name)
    if not norm_name:
        return None
    raw_pid = item.get("place_id") or item.get("osm_id") or f"{round(lat, 5)},{round(lon, 5)}"
    osm_id = f"osm:{raw_pid}"
    return osm_id, name, norm_name, subtitle, lat, lon


def search_city_places(
    city_id: str,
    query: str,
    *,
    limit: int = 8,
    bbox_full: tuple[float, float, float, float],
    index: LocalPlaceIndex,
    cut_off_hex_ids: set[str],
    open_facility_ids: set[str] | None,
    closed_station_ids: set[str],
    closed_ug_metro_names: set[str],
    stage_m: float,
    live: LiveCityBundle | None,
    nominatim: NominatimProxy | None,
    blocked_bridge_ids: set[str] | None = None,
    override_open_bridge_ids: set[str] | None = None,
    enable_external: bool = True,
) -> PlaceSearchResponse:
    """Run local-first place search with live disruption tagging and optional OSM fallback."""
    eff_limit = max(1, int(limit))
    norm_q = _normalize_text(query)
    if not norm_q:
        return PlaceSearchResponse(
            city_id=city_id,
            query=query,
            external_status="skipped",
            results=[],
        )

    spatial = _SpatialStatusHelper(live, cut_off_hex_ids)
    closed_station_lower = {s.strip().lower() for s in closed_station_ids if s and s.strip()}
    closed_ug_lower = {s.strip().lower() for s in closed_ug_metro_names if s and s.strip()}

    local_entries = index.query(norm_q, limit=eff_limit)
    results: list[PlaceSearchResult] = []
    seen_keys: set[tuple[str, float, float]] = set()

    for entry in local_entries:
        in_red_zone, ward = spatial.check(entry.lat, entry.lon, entry.ward_hint)
        is_closed = False
        status_reason: str | None = None

        if entry.kind == "facility":
            fid = entry.facility_id or entry.id
            if open_facility_ids is not None and fid not in open_facility_ids:
                is_closed = True
                status_reason = "Closed / flooded"
            elif in_red_zone:
                status_reason = "In cut-off / red zone"
        elif entry.kind == "metro":
            keys = set(entry.station_keys)
            keys.add(entry.id.lower())
            keys.add(entry.norm_name)
            if entry.station_name:
                keys.add(entry.station_name.strip().lower())
            if keys & closed_ug_lower:
                is_closed = True
                status_reason = "Underground Metro station closed"
            elif keys & closed_station_lower:
                is_closed = True
                status_reason = "Metro station closed"
            elif in_red_zone:
                status_reason = "In cut-off / red zone"
        elif entry.kind == "bridge":
            bids = entry.bridge_ids or ((entry.bridge_id or entry.id),)
            if _is_bridge_flooded(
                bids,
                stage_m,
                live,
                blocked_bridge_ids=blocked_bridge_ids,
                override_open_bridge_ids=override_open_bridge_ids,
            ):
                is_closed = True
                status_reason = "Flooded / closed"
            elif in_red_zone:
                status_reason = "In cut-off / red zone"
        elif in_red_zone:
            status_reason = "In cut-off / red zone"

        results.append(
            PlaceSearchResult(
                id=entry.id,
                name=entry.name,
                subtitle=entry.subtitle,
                kind=entry.kind,
                lat=entry.lat,
                lon=entry.lon,
                source="local",
                in_red_zone=in_red_zone,
                is_closed_or_flooded=is_closed,
                status_reason=status_reason,
                ward=ward,
            )
        )
        seen_keys.add((entry.norm_name, round(entry.lat, 4), round(entry.lon, 4)))

    if len(results) >= eff_limit or not enable_external or nominatim is None:
        return PlaceSearchResponse(
            city_id=city_id,
            query=query,
            external_status="skipped",
            results=results[:eff_limit],
        )

    raw_osm, ext_status = nominatim.search(city_id, norm_q, bbox_full)
    for item in raw_osm:
        if len(results) >= eff_limit:
            break
        parsed = _parse_nominatim_item(item, bbox_full)
        if parsed is None:
            continue
        osm_id, name, norm_name, subtitle, lat, lon = parsed
        dedup_key = (norm_name, round(lat, 4), round(lon, 4))
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        in_red_zone, ward = spatial.check(lat, lon, None)
        results.append(
            PlaceSearchResult(
                id=osm_id,
                name=name,
                subtitle=subtitle,
                kind="place",
                lat=lat,
                lon=lon,
                source="osm",
                in_red_zone=in_red_zone,
                is_closed_or_flooded=False,
                status_reason="In cut-off / red zone" if in_red_zone else None,
                ward=ward,
            )
        )

    return PlaceSearchResponse(
        city_id=city_id,
        query=query,
        external_status=ext_status,  # type: ignore[arg-type]
        results=results[:eff_limit],
    )
