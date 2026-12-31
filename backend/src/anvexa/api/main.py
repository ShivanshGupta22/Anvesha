"""T27/T28: Canonical FastAPI server for Anvexa (city-agnostic, offline-first)."""

from __future__ import annotations

import csv
import hmac
import io
import json
import logging
import math
import os
import statistics
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from anvexa.api.loader import (
    CAPACITY_AWARE_NOTE,
    LiveCityBundle,
    closed_underground_metro_stations,
    compute_crowding_by_pattern,
    compute_open_facilities,
    criticality_live,
    evaluate_live_v2,
    get_transit_picker_data,
    load_live_snapshot,
    recover_live_v2,
    resolve_live_discharge_stage,
)
from anvexa.api.place_search import (
    LocalPlaceIndex,
    NominatimProxy,
    build_local_place_index,
    search_city_places,
)
from anvexa.api.point_router import route_citizen_point_to_point
from anvexa.api.schemas import (
    AssumptionsResponse,
    BaseResponse,
    BridgeItem,
    CitizenClosuresResponse,
    CitizenHelpRequest,
    CitizenPointRouteRequest,
    CitizenPointRouteResponse,
    CitizenReportsResponse,
    CitySummary,
    CriticalityItem,
    CriticalityResponse,
    CrowdingCorridorItem,
    CrowdingLevel,
    DataMode,
    EvaluateRequest,
    EvaluateResponse,
    FacilityItem,
    FacilityType,
    HexEvalStatus,
    HexZone,
    KPIMetrics,
    PlaceSearchResponse,
    PlanComparison,
    PublishRequest,
    PublishResponse,
    RecoverRequest,
    RecoverResponse,
    ResolveReportRequest,
    SensitivityPoint,
    ShuttlePlacement,
    TransitResponse,
    UnreachableFacility,
)
from anvexa.api.sms_gateway import (
    E164_RE,
    append_sms_report,
    append_web_help_report,
    list_reports,
    parse_anvexa_sms,
    resolve_report,
    verify_webhook_secret,
)
from anvexa.api.tiles import serve_pmtiles
from anvexa.config import AssumptionsConfig, CityProfile, load_assumptions, load_city_profile

# Resolve repository root from backend/src/anvexa/api/main.py -> parents[4]
REPO_ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = REPO_ROOT / "backend" / "config"
CITIES_DIR = CONFIG_DIR / "cities"
DEFAULT_ASSUMPTIONS_PATH = CONFIG_DIR / "assumptions.default.json"
COMPILED_DIR = REPO_ROOT / "data" / "compiled"
SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots"
PRESETS_DIR = REPO_ROOT / "data" / "presets"
BENCHMARKS_DIR = REPO_ROOT / "data" / "benchmarks"
PHONE_PACKS_DIR = REPO_ROOT / "data" / "phone_packs"
PUBLISHED_DIR = REPO_ROOT / "data" / "published"
REPORTS_DIR = REPO_ROOT / "data" / "reports"
BASEMAP_DIR = REPO_ROOT / "data" / "basemap"
FRONTEND_DIST_DIR = REPO_ROOT / "frontend" / "dist"

logger = logging.getLogger(__name__)


class _SlidingWindowLimiter:
    """Thread-safe, memory-bounded per-key sliding-window rate limiter (single-node)."""

    def __init__(self, max_keys: int = 4096) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, str], deque[float]] = {}
        self._max_keys = max_keys

    def check(self, bucket: str, client_key: str, limit: int, window_s: float = 60.0) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - window_s
        key = (bucket, client_key)
        with self._lock:
            dq = self._buckets.get(key)
            if dq is None:
                if len(self._buckets) >= self._max_keys:
                    # Prune oldest/empty keys to bound memory under spoofed IP bursts
                    stale = [k for k, v in self._buckets.items() if not v or v[-1] <= cutoff]
                    for k in stale:
                        self._buckets.pop(k, None)
                    if len(self._buckets) >= self._max_keys:
                        self._buckets.pop(next(iter(self._buckets)))
                dq = deque()
                self._buckets[key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(math.ceil(window_s - (now - dq[0]))))
                return False, retry_after
            dq.append(now)
            return True, 0


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def _crowding_level(ratio: float, amber: float, red: float) -> CrowdingLevel:
    if ratio > red:
        return "red"
    if ratio > amber:
        return "amber"
    return "green"


def _make_hex_polygon(lon: float, lat: float, rx: float, ry: float) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for k in range(6):
        ang = math.radians(60 * k + 30)
        pts.append((round(lon + rx * math.cos(ang), 6), round(lat + ry * math.sin(ang), 6)))
    pts.append(pts[0])
    return pts


def _stage_from_discharge(discharge: int) -> float:
    return round(discharge / 10000.0 * 1.15, 2)


def _discharge_from_stage(stage_m: float) -> int:
    return int(round(stage_m / 1.15 * 10000.0))


_LOCAL_ADMIN_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def _verify_admin_token(
    x_admin_token: str | None,
    authorization: str | None,
    request: Request,
) -> None:
    required_token = os.environ.get("ANVEXA_ADMIN_TOKEN", "").strip()
    if not required_token:
        allow_insecure = os.environ.get("ANVEXA_ALLOW_INSECURE_LOCAL_ADMIN", "").strip() == "1"
        client_host = request.client.host if request.client is not None else ""
        if allow_insecure and client_host in _LOCAL_ADMIN_HOSTS:
            return
        raise HTTPException(
            status_code=503,
            detail="Admin authentication is not configured (set ANVEXA_ADMIN_TOKEN)",
        )
    provided = (x_admin_token or "").strip()
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if not provided or not hmac.compare_digest(provided, required_token):
        raise HTTPException(status_code=401, detail="Invalid or missing admin token")


@dataclass
class PublishedState:
    published_at: str | None = None
    discharge_cusecs: int = 0
    stage_m: float = 0.0
    blocked_bridge_ids: list[str] = field(default_factory=list)
    override_open_bridge_ids: list[str] = field(default_factory=list)
    blocked_edge_ids: list[str] = field(default_factory=list)
    blocked_route_pattern_ids: list[str] = field(default_factory=list)
    blocked_station_ids: list[str] = field(default_factory=list)
    preset_id: str | None = None
    approved_shuttles: list[ShuttlePlacement] = field(default_factory=list)
    advisory_note: str = ""
    assumptions_hash: str | None = None
    open_facilities: list[FacilityItem] | None = None
    crowding_by_pattern: dict[str, CrowdingLevel] = field(default_factory=dict)
    cut_off_hex_ids: list[str] = field(default_factory=list)
    cut_off_wards: list[str] = field(default_factory=list)


@dataclass
class CityStore:
    profile: CityProfile
    assumptions: AssumptionsConfig
    data_mode: DataMode
    is_synthetic: bool
    river_line: list[tuple[float, float]]
    bridges: list[BridgeItem]
    facilities: list[FacilityItem]
    hexes: list[HexZone]
    baseline_times_s: dict[str, float]
    live_bundle: LiveCityBundle | None = None
    assumptions_modified: bool = False
    initial_assumptions_hash: str = ""
    published: PublishedState = field(default_factory=PublishedState)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def __post_init__(self) -> None:
        if not self.initial_assumptions_hash:
            self.initial_assumptions_hash = self.current_assumptions_hash()

    @property
    def city_id(self) -> str:
        return self.profile.id

    def current_assumptions_hash(self) -> str:
        with self.lock:
            return self.assumptions.config_hash()

    def citizen_assumptions_hash(self) -> str:
        with self.lock:
            return self.published.assumptions_hash or self.initial_assumptions_hash

    def current_data_year(self) -> int:
        if self.live_bundle is not None:
            return self.live_bundle.data_year
        return self.profile.population_year

    def summary(self) -> CitySummary:
        min_lon, min_lat, max_lon, max_lat = self.profile.bbox_corridor
        center = (round((min_lon + max_lon) / 2.0, 6), round((min_lat + max_lat) / 2.0, 6))
        return CitySummary(
            id=self.profile.id,
            name=self.profile.name,
            bbox=self.profile.bbox_corridor,
            center=center,
            population_source=self.profile.population_source,
            population_year=self.profile.population_year,
            showcase_event=self.profile.showcase_event,
            data_mode=self.data_mode,
            is_synthetic=self.is_synthetic,
        )


def _build_toy_store(profile: CityProfile, assumptions: AssumptionsConfig) -> CityStore:
    """Build a deterministic labelled toy fixture centered on profile.bbox_corridor.

    # ponytail: decoupled placeholder fixture used when no compiled city bundle exists yet.
    """
    min_lon, min_lat, max_lon, max_lat = profile.bbox_corridor
    lon_span = max_lon - min_lon
    lat_span = max_lat - min_lat
    mid_lat = (min_lat + max_lat) / 2.0

    # Simple river curve crossing west->east near corridor midpoint
    river_line: list[tuple[float, float]] = [
        (round(min_lon + lon_span * (i / 10.0), 6), round(mid_lat + lat_span * 0.06 * math.sin(i * 0.65), 6))
        for i in range(11)
    ]

    # Build 15 bridges/crossings using asset_thresholds where available, else generic names
    threshold_map = {t.name: t.discharge_cusecs for t in profile.asset_thresholds}
    bridge_defs: list[tuple[str, str, str, int, float]] = []
    # Seed named bridges from city config thresholds first
    for idx, (bname, thr) in enumerate(threshold_map.items()):
        bridge_defs.append((f"br-{idx + 1}", bname, "river_bridge", thr, round(8.5 + idx * 2.1, 1)))
    # Fill remaining deterministic crossings up to 15
    generic_thresholds = [
        18000, 24000, 28000, 30000, 32000, 35000, 38000, 40000,
        42000, 45000, 48000, 50000, 54000, 58000, 62000,
    ]
    kind_cycle = ["river_bridge", "river_bridge", "underpass", "dry_flyover", "river_bridge"]
    kind_labels = {"river_bridge": "Crossing", "underpass": "Underpass", "dry_flyover": "Flyover"}
    for idx in range(len(bridge_defs), 15):
        thr = generic_thresholds[idx % len(generic_thresholds)]
        kind = kind_cycle[idx % len(kind_cycle)]
        label = f"{kind_labels[kind]} {idx + 1} (toy)"
        impact = round(max(2.0, 18.0 - idx * 0.9), 1)
        bridge_defs.append((f"br-{idx + 1}", label, kind, thr, impact))

    bridges: list[BridgeItem] = []
    for i, (bid, bname, bkind, thr, impact) in enumerate(bridge_defs):
        frac = 0.08 + (i / max(1, len(bridge_defs) - 1)) * 0.84
        blon = round(min_lon + lon_span * frac, 6)
        rlat = mid_lat + lat_span * 0.06 * math.sin((frac * 10.0) * 0.65)
        offset = lat_span * (0.04 if bkind == "underpass" else 0.0)
        blat = round(rlat + offset, 6)
        coords = [
            (blon, round(blat - lat_span * 0.065, 6)),
            (blon, round(blat + lat_span * 0.065, 6)),
        ]
        bridges.append(
            BridgeItem(
                id=bid,
                name=bname,
                kind=bkind,  # type: ignore[arg-type]
                lon=blon,
                lat=blat,
                discharge_threshold=thr,
                baseline_cut_off_pct=impact,
                coordinates=coords,
            )
        )

    # Facilities: 3 per type (hospital, school, market, shelter)
    facilities: list[FacilityItem] = []
    fac_specs: list[tuple[FacilityType, str, float, float, bool, bool, float]] = [
        ("hospital", "General Hospital (toy)", 0.28, 0.72, True, True, 0.62),
        ("hospital", "Central Medical (toy)", 0.56, 0.30, True, True, 0.78),
        ("hospital", "East Clinic (toy)", 0.80, 0.68, True, False, 0.45),
        ("school", "North High School (toy)", 0.24, 0.76, True, True, 0.40),
        ("school", "Riverbank School (toy)", 0.48, 0.26, True, True, 0.55),
        ("school", "East Public School (toy)", 0.76, 0.74, True, True, 0.35),
        ("market", "Main Market (toy)", 0.36, 0.62, True, True, 0.68),
        ("market", "South Bazaar (toy)", 0.60, 0.28, True, False, 0.88),
        ("market", "Station Market (toy)", 0.82, 0.58, True, True, 0.52),
        ("shelter", "Relief Hall North (toy)", 0.20, 0.80, True, True, 0.48),
        ("shelter", "Civic Shelter South (toy)", 0.52, 0.22, True, True, 0.70),
        ("shelter", "Community Hall East (toy)", 0.84, 0.78, True, True, 0.30),
    ]
    amber = float(assumptions.crowding_amber.value)
    red = float(assumptions.crowding_red.value)
    for idx, (ftype, fname, fx, fy, lit, step_free, load) in enumerate(fac_specs):
        facilities.append(
            FacilityItem(
                id=f"{ftype}:toy-{idx + 1}",
                name=fname,
                type=ftype,
                lon=round(min_lon + lon_span * fx, 6),
                lat=round(min_lat + lat_span * fy, 6),
                open=True,
                crowding_ratio=load,
                crowding_level=_crowding_level(load, amber, red),
                well_lit_access=lit,
                step_free_access=step_free,
            )
        )

    # 6 x 4 deterministic hex-like zones straddling the river corridor
    cols, rows = 6, 4
    dx = lon_span / (cols + 0.5)
    dy = lat_span / (rows + 0.6)
    rx = dx * 0.46
    ry = dy * 0.48
    ward_names = ["Ward A (toy)", "Ward B (toy)", "Ward C (toy)", "Ward D (toy)"]
    hexes: list[HexZone] = []
    baseline_times_s: dict[str, float] = {}
    for r in range(rows):
        for c in range(cols):
            clon = round(min_lon + dx * (c + 0.75 + (0.25 if r % 2 else 0.0)), 6)
            clat = round(min_lat + dy * (r + 0.8), 6)
            hid = f"88toy{r:01d}{c:01d}fffffffff"
            side: str = "north" if clat >= mid_lat else "south"
            ward = ward_names[(r // 2) * 2 + (c // 3)]
            pop = float(1200 + ((r * 7 + c * 5) % 9) * 350)
            # Lower elevation near river rows (r=1,2)
            elev_rank = 0 if r in (1, 2) else 1
            hexes.append(
                HexZone(
                    hex_id=hid,
                    ward=ward,
                    population=pop,
                    center=(clon, clat),
                    polygon=_make_hex_polygon(clon, clat, rx, ry),
                    side=side,  # type: ignore[arg-type]
                    elevation_rank=elev_rank,
                )
            )
            # Baseline travel time in seconds (deterministic, 480..1260s)
            baseline_times_s[hid] = float(540 + (r * 3 + c * 5) * 45)

    return CityStore(
        profile=profile,
        assumptions=assumptions,
        data_mode="toy",
        is_synthetic=True,
        river_line=river_line,
        bridges=bridges,
        facilities=facilities,
        hexes=hexes,
        baseline_times_s=baseline_times_s,
    )


def _load_stores() -> dict[str, CityStore]:
    assumptions = load_assumptions(DEFAULT_ASSUMPTIONS_PATH)
    stores: dict[str, CityStore] = {}
    if not CITIES_DIR.is_dir():
        return stores
    for yml in sorted(CITIES_DIR.glob("*.yaml")):
        profile = load_city_profile(yml)
        snap_dir = SNAPSHOTS_DIR / profile.id
        if (snap_dir / "graph.npz").is_file() and (snap_dir / "manifest.json").is_file():
            try:
                bundle = load_live_snapshot(snap_dir, assumptions, profile=profile)
                mode: DataMode = "toy" if bundle.is_synthetic else "live"
                stores[profile.id] = CityStore(
                    profile=profile,
                    assumptions=assumptions,
                    data_mode=mode,
                    is_synthetic=bundle.is_synthetic,
                    river_line=[],
                    bridges=bundle.bridges,
                    facilities=bundle.facilities,
                    hexes=bundle.hex_zones,
                    baseline_times_s={},
                    live_bundle=bundle,
                )
                continue
            except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
                logger.warning("Failed to load live snapshot %s (%s); falling back to toy", snap_dir, exc)
        stores[profile.id] = _build_toy_store(profile, assumptions)
    return stores


def _get_store(stores: dict[str, CityStore], city_id: str) -> CityStore:
    store = stores.get(city_id)
    if store is None:
        raise HTTPException(status_code=404, detail=f"Unknown city id: {city_id}")
    return store


def _resolve_discharge_stage(discharge: int | None, stage: float | None) -> tuple[int, float]:
    if discharge is not None:
        d = int(discharge)
        s = float(stage) if stage is not None else _stage_from_discharge(d)
        return d, s
    if stage is not None:
        s = float(stage)
        return _discharge_from_stage(s), s
    return 0, 0.0


def _active_closed_bridges(
    store: CityStore,
    discharge_cusecs: int,
    manual_bridge_ids: list[str],
    manual_edge_ids: list[str],
) -> set[str]:
    closed = {b.id for b in store.bridges if discharge_cusecs > 0 and b.discharge_threshold <= discharge_cusecs}
    valid_ids = {b.id for b in store.bridges}
    for bid in manual_bridge_ids:
        if bid in valid_ids:
            closed.add(bid)
    # Allow edge IDs matching bridge IDs or prefixed with edge:
    for eid in manual_edge_ids:
        norm = eid.removeprefix("edge:")
        if norm in valid_ids:
            closed.add(norm)
    return closed


def _evaluate_store(
    store: CityStore,
    discharge_cusecs: int,
    stage_m: float,
    blocked_bridge_ids: list[str],
    blocked_edge_ids: list[str],
    well_lit_safe: bool,
    step_free: bool,
    facility_type: str,
    limit_s: int,
) -> tuple[KPIMetrics, list[HexEvalStatus], list[HexEvalStatus], list[UnreachableFacility], list[SensitivityPoint], set[str]]:
    closed_bridges = _active_closed_bridges(store, discharge_cusecs, blocked_bridge_ids, blocked_edge_ids)
    total_bridges = max(1, len(store.bridges))
    closed_frac = len(closed_bridges) / total_bridges

    # Effective travel limit per facility type from assumptions
    limit_cfg = getattr(store.assumptions, f"{facility_type}_limit_s", store.assumptions.hospital_limit_s)
    type_limit_s = min(limit_s, int(limit_cfg.value))

    safety_mult = float(store.assumptions.safety_unknown_factor.value) if well_lit_safe else 1.0
    step_mult = float(store.assumptions.steps_multiplier.value) if step_free else 1.0
    mode_mult = 1.0 + (safety_mult - 1.0) * 0.25 + (step_mult - 1.0) * 0.2

    # Nearest facility candidates for requested type
    fac_pool = [
        f for f in store.facilities
        if facility_type == "all" or f.type == facility_type
    ]
    if not fac_pool:
        fac_pool = store.facilities

    all_hexes: list[HexEvalStatus] = []
    cut_off_hexes: list[HexEvalStatus] = []
    baseline_vals: list[float] = []
    reachable_vals: list[float] = []
    delta_vals: list[float] = []
    ward_total: dict[str, float] = {}
    ward_cut: dict[str, float] = {}
    total_pop = 0.0
    cut_pop = 0.0

    for idx, hx in enumerate(store.hexes):
        total_pop += hx.population
        ward_total[hx.ward] = ward_total.get(hx.ward, 0.0) + hx.population
        base_t = store.baseline_times_s[hx.hex_id] * mode_mult
        baseline_vals.append(base_t)

        # Deterministic cut-off pressure from closed bridges + river proximity
        river_bias = 0.22 if hx.elevation_rank == 0 else 0.0
        hex_pressure = closed_frac * 1.15 + river_bias * (1.0 if closed_bridges else 0.0)
        detour_s = round(closed_frac * 900.0 * (1.3 if hx.elevation_rank == 0 else 0.8), 1)
        scenario_t = base_t + detour_s

        # Monotone threshold for cut-off: more closed bridges -> monotonically more cut-off hexes
        hex_resilience = 0.12 + ((idx * 7 + (0 if hx.elevation_rank == 0 else 5)) % 12) * 0.075
        is_cut = bool(closed_bridges) and (hex_pressure >= hex_resilience or scenario_t > type_limit_s)

        nearest = min(
            fac_pool,
            key=lambda f: (f.lon - hx.center[0]) ** 2 + (f.lat - hx.center[1]) ** 2,
        )

        status = HexEvalStatus(
            hex_id=hx.hex_id,
            ward=hx.ward,
            population=hx.population,
            cut_off=is_cut,
            time_s=None if is_cut else round(scenario_t, 1),
            delta_s=None if is_cut else round(scenario_t - base_t, 1),
            nearest_facility_id=nearest.id,
            nearest_facility_name=nearest.name,
        )
        if is_cut:
            cut_pop += hx.population
            ward_cut[hx.ward] = ward_cut.get(hx.ward, 0.0) + hx.population
            cut_off_hexes.append(status)
        else:
            reachable_vals.append(scenario_t)
            delta_vals.append(scenario_t - base_t)
        all_hexes.append(status)

    # Unreachable facilities when discharge is high / crossings closed
    unreachable: list[UnreachableFacility] = []
    if closed_frac >= 0.25:
        for f in store.facilities:
            if facility_type != "all" and f.type != facility_type:
                continue
            if (closed_frac >= 0.5 and f.type in ("school", "market")) or (closed_frac >= 0.25 and not f.step_free_access):
                unreachable.append(
                    UnreachableFacility(
                        facility_id=f.id,
                        name=f.name,
                        type=f.type,
                        reason="River crossing closures isolate approach corridor (toy scenario)",
                    )
                )

    worst_ward = ""
    worst_pct = 0.0
    for w, tot in ward_total.items():
        pct = (ward_cut.get(w, 0.0) / tot * 100.0) if tot > 0 else 0.0
        if pct >= worst_pct:
            worst_pct = pct
            worst_ward = w

    kpis = KPIMetrics(
        pct_cut_off=round((cut_pop / total_pop * 100.0) if total_pop > 0 else 0.0, 2),
        cut_off_people=round(cut_pop, 1),
        total_people=round(total_pop, 1),
        baseline_mean_s=round(statistics.mean(baseline_vals), 1) if baseline_vals else 0.0,
        reachable_only_mean_s=round(statistics.mean(reachable_vals), 1) if reachable_vals else 0.0,
        fixed_cohort_delta_s=round(statistics.mean(delta_vals), 1) if delta_vals else 0.0,
        median_time_s=round(statistics.median(reachable_vals), 1) if reachable_vals else 0.0,
        worst_ward_name=worst_ward,
        worst_ward_cut_off_pct=round(worst_pct, 2),
        unreachable_facilities_count=len(unreachable),
    )

    # Sensitivity sweep for 15 / 30 / 45 / 60 minutes (strictly non-increasing in threshold)
    sweep: list[SensitivityPoint] = []
    for mins in (15, 30, 45, 60):
        thr_s = mins * 60
        c_pop = 0.0
        for st in all_hexes:
            if st.cut_off or (st.time_s is not None and st.time_s > thr_s):
                c_pop += st.population
        sweep.append(
            SensitivityPoint(
                threshold_min=mins,
                pct_cut_off=round((c_pop / total_pop * 100.0) if total_pop > 0 else 0.0, 2),
                cut_off_people=round(c_pop, 1),
            )
        )

    return kpis, cut_off_hexes, all_hexes, unreachable, sweep, closed_bridges


def _build_shuttle_candidates(
    store: CityStore,
    cut_off_hexes: list[HexEvalStatus],
    shuttle_k: int,
) -> list[ShuttlePlacement]:
    if shuttle_k <= 0 or not cut_off_hexes:
        return []
    hex_map = {h.hex_id: h for h in store.hexes}
    amber = float(store.assumptions.crowding_amber.value)
    red = float(store.assumptions.crowding_red.value)
    bus_cap = max(1.0, float(store.assumptions.bus_vehicle_capacity.value))
    trip_rate = float(store.assumptions.essential_trip_rate.value)
    transit_share = float(store.assumptions.share_using_transit.value)

    # Group cut-off hexes by ward to form deterministic candidate clusters
    by_ward: dict[str, list[HexEvalStatus]] = {}
    for hx in cut_off_hexes:
        by_ward.setdefault(hx.ward, []).append(hx)

    ranked_wards = sorted(
        by_ward.items(),
        key=lambda kv: sum(x.population for x in kv[1]),
        reverse=True,
    )

    shuttles: list[ShuttlePlacement] = []
    for idx in range(min(shuttle_k, len(ranked_wards))):
        ward_name, group = ranked_wards[idx]
        pop_restored = round(sum(x.population for x in group) * 0.72, 1)
        lons = [hex_map[x.hex_id].center[0] for x in group]
        lats = [hex_map[x.hex_id].center[1] for x in group]
        demand = pop_restored * trip_rate * transit_share
        # Assume 4 departures/hour per shuttle route
        capacity = bus_cap * 4.0
        load_ratio = round(demand / capacity, 2)
        shuttles.append(
            ShuttlePlacement(
                shuttle_id=f"shuttle-{idx + 1}",
                name=f"Emergency Shuttle {idx + 1} (toy)",
                corridor=f"{ward_name} <-> Open Hub",
                lon=round(sum(lons) / len(lons), 6),
                lat=round(sum(lats) / len(lats), 6),
                people_restored=pop_restored,
                marginal_gain=pop_restored,
                load_ratio=load_ratio,
                crowding_flag=_crowding_level(load_ratio, amber, red),
                covered_hex_ids=[x.hex_id for x in group],
            )
        )
    return shuttles


def create_app(nominatim_proxy: NominatimProxy | None = None) -> FastAPI:
    app = FastAPI(
        title="Anvexa Resilience API",
        version="0.1.0",
        description="City-agnostic offline-first urban mobility resilience planner API.",
    )

    # Allow local dev origins only (Rule A2.13)
    app.add_middleware(GZipMiddleware, minimum_size=500)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    rate_limiter = _SlidingWindowLimiter()
    app.state.rate_limiter = rate_limiter

    @app.middleware("http")
    async def observability_and_rate_limit(request: Request, call_next: Any) -> Response:
        req_id = (request.headers.get("X-Request-ID") or "").strip()[:64] or uuid.uuid4().hex[:16]
        traceparent = (request.headers.get("traceparent") or "").strip()[:128]
        t0 = time.perf_counter()
        path = request.url.path
        method = request.method
        client_host = request.client.host if request.client is not None else "unknown"

        # Sliding-window rate limiting on write/heavy/search API endpoints
        if path.startswith("/api/"):
            bucket = None
            limit = 0
            if method == "POST":
                write_limit = _env_int("ANVEXA_RATE_LIMIT_WRITE_PER_MIN", 60)
                compute_limit = _env_int("ANVEXA_RATE_LIMIT_COMPUTE_PER_MIN", 180)
                if path == "/api/sms/webhook" or path.endswith("/help-request"):
                    bucket, limit = "write", write_limit
                elif (
                    path.endswith("/evaluate")
                    or path.endswith("/recover")
                    or path.endswith("/citizen/route")
                ):
                    bucket, limit = "compute", compute_limit
            elif method == "GET" and path.endswith("/places/search"):
                search_limit = _env_int("ANVEXA_RATE_LIMIT_SEARCH_PER_MIN", 30)
                bucket, limit = "search", search_limit
            if bucket is not None and limit > 0:
                allowed, retry_after = rate_limiter.check(bucket, client_host, limit, 60.0)
                if not allowed:
                    dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    logger.warning(
                        json.dumps(
                            {
                                "event": "rate_limited",
                                "request_id": req_id,
                                "method": method,
                                "path": path,
                                "status": 429,
                                "duration_ms": dur_ms,
                                "retry_after_s": retry_after,
                                "bucket": bucket,
                            }
                        )
                    )
                    return JSONResponse(
                        {"detail": "Rate limit exceeded. Please wait before retrying."},
                        status_code=429,
                        headers={
                            "Retry-After": str(retry_after),
                            "X-Request-ID": req_id,
                            "X-Content-Type-Options": "nosniff",
                        },
                    )

        response = await call_next(request)
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers.setdefault("X-Request-ID", req_id)
        response.headers["X-Response-Time-Ms"] = f"{dur_ms:.2f}"
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if traceparent:
            response.headers.setdefault("traceparent", traceparent)
        if path.startswith("/api/"):
            log_record: dict[str, Any] = {
                "event": "http_request",
                "request_id": req_id,
                "method": method,
                "path": path,
                "status": response.status_code,
                "duration_ms": dur_ms,
            }
            if traceparent:
                log_record["traceparent"] = traceparent
            logger.info(json.dumps(log_record))
        return response

    stores: dict[str, CityStore] = _load_stores()
    # T40: Restore persisted citizen advisories across server restarts.
    for cid, st in stores.items():
        pub_file = PUBLISHED_DIR / f"{cid}.json"
        if pub_file.is_file():
            try:
                raw_pub = json.loads(pub_file.read_text(encoding="utf-8"))
                st.published = PublishedState(
                    published_at=raw_pub.get("published_at"),
                    discharge_cusecs=int(raw_pub.get("discharge_cusecs", 0)),
                    stage_m=float(raw_pub.get("stage_m", 0.0)),
                    blocked_bridge_ids=list(raw_pub.get("blocked_bridge_ids", [])),
                    override_open_bridge_ids=list(raw_pub.get("override_open_bridge_ids", [])),
                    blocked_edge_ids=list(raw_pub.get("blocked_edge_ids", [])),
                    blocked_route_pattern_ids=list(raw_pub.get("blocked_route_pattern_ids", [])),
                    blocked_station_ids=list(raw_pub.get("blocked_station_ids", [])),
                    preset_id=raw_pub.get("preset_id"),
                    approved_shuttles=[ShuttlePlacement.model_validate(s) for s in raw_pub.get("approved_shuttles", [])],
                    advisory_note=str(raw_pub.get("advisory_note", "")),
                    assumptions_hash=raw_pub.get("assumptions_hash"),
                    open_facilities=(
                        [FacilityItem.model_validate(f) for f in raw_pub["open_facilities"]]
                        if isinstance(raw_pub.get("open_facilities"), list)
                        else None
                    ),
                    crowding_by_pattern=(
                        {
                            str(k): v
                            for k, v in raw_pub["crowding_by_pattern"].items()
                            if v in ("green", "amber", "red")
                        }
                        if isinstance(raw_pub.get("crowding_by_pattern"), dict)
                        else {}
                    ),
                    cut_off_hex_ids=list(raw_pub.get("cut_off_hex_ids", [])),
                    cut_off_wards=list(raw_pub.get("cut_off_wards", [])),
                )
            except (OSError, KeyError, ValueError, ValidationError) as exc:
                logger.warning("Failed to restore persisted advisory %s: %s", pub_file, exc)
    app.state.stores = stores
    place_indices: dict[str, LocalPlaceIndex] = {
        cid: build_local_place_index(
            st.live_bundle,
            fallback_facilities=st.facilities,
            fallback_bridges=st.bridges,
        )
        for cid, st in stores.items()
    }
    app.state.place_indices = place_indices
    app.state.nominatim_proxy = nominatim_proxy if nominatim_proxy is not None else NominatimProxy()

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "cities": sorted(stores.keys())}

    @app.get("/api/cities", response_model=list[CitySummary])
    def list_cities() -> list[CitySummary]:
        return [stores[k].summary() for k in sorted(stores.keys())]

    @app.get("/api/city/{city_id}/base", response_model=BaseResponse)
    def get_city_base(city_id: str) -> BaseResponse:
        store = _get_store(stores, city_id)
        return BaseResponse(
            city=store.summary(),
            data_mode=store.data_mode,
            is_synthetic=store.is_synthetic,
            data_year=store.current_data_year(),
            assumptions_hash=store.current_assumptions_hash(),
            assumptions=store.assumptions.model_dump(),
            schedule_label="Saved static schedule (GTFS)",
            sms_gateway_number=(os.environ.get("ANVEXA_SMS_GATEWAY_NUMBER", "").strip() or None),
            river_line=store.river_line,
            bridges=store.bridges,
            facilities=store.facilities,
            hexes=store.hexes,
            tag_coverage=store.live_bundle.tag_coverage if store.live_bundle is not None else {},
            flood_ladder=[r.model_dump() for r in store.profile.flood_ladder],
            rivers_geojson=store.live_bundle.rivers_geojson if store.live_bundle is not None else None,
            underground_metro_closed=(
                closed_underground_metro_stations(store.live_bundle, store.published.stage_m)
                if store.live_bundle is not None
                else []
            ),
        )

    def _accepted_preset_hashes(store: CityStore, ah: str) -> set[str]:
        if store.assumptions_modified:
            return {ah}
        return {ah, store.assumptions.config_hash()}

    def _safe_preset_path(city_id: str, preset_id: str) -> Path | None:
        safe_id = Path(preset_id).name
        if (
            safe_id != preset_id
            or not safe_id
            or safe_id in (".", "..")
            or not all(ch.isalnum() or ch in ("_", "-") for ch in safe_id)
        ):
            return None
        preset_dir = (PRESETS_DIR / city_id).resolve()
        candidate = (preset_dir / f"{safe_id}.json").resolve()
        if not candidate.is_relative_to(preset_dir) or not candidate.is_file():
            return None
        return candidate

    def _try_load_prebaked_eval(
        store: CityStore,
        ah: str,
        req: EvaluateRequest,
    ) -> EvaluateResponse | None:
        if req.mode != "prebaked" or req.well_lit_safe or req.step_free or req.override_open_bridge_ids:
            return None
        preset_dir = PRESETS_DIR / store.city_id
        if not preset_dir.is_dir():
            return None
        accepted_hashes = _accepted_preset_hashes(store, ah)
        candidates: list[Path] = []
        if req.preset_id:
            p = _safe_preset_path(store.city_id, req.preset_id)
            if p is not None:
                candidates.append(p)
        elif (
            req.stage_m is None
            and req.discharge_cusecs is not None
            and not req.blocked_bridge_ids
            and not req.blocked_edge_ids
            and not req.blocked_route_pattern_ids
            and not req.blocked_station_ids
        ):
            candidates.extend(sorted(preset_dir.glob(f"d{int(req.discharge_cusecs)}_{req.facility_type}_k*.json")))
            flood_alias = preset_dir / f"flood_{int(req.discharge_cusecs) // 1000}k.json"
            if flood_alias.is_file() and int(req.discharge_cusecs) % 1000 == 0:
                candidates.append(flood_alias)
        for p in candidates:
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if raw.get("assumptions_hash") not in accepted_hashes:
                    continue
                if raw.get("facility_type", req.facility_type) != req.facility_type:
                    continue
                if int(raw.get("limit_s", -1)) != int(req.limit_s):
                    continue
                if req.search_limit_s is not None and raw.get("search_limit_s") is not None:
                    if int(raw["search_limit_s"]) != int(req.search_limit_s):
                        continue
                if req.connect_limit_s is not None and raw.get("connect_limit_s") is not None:
                    if int(raw["connect_limit_s"]) != int(req.connect_limit_s):
                        continue
                return EvaluateResponse(
                    city_id=raw["city_id"],
                    data_mode="prebaked",
                    is_synthetic=bool(raw.get("is_synthetic", False)),
                    timing_ms=0.0,
                    assumptions_hash=raw["assumptions_hash"],
                    data_year=int(raw["data_year"]),
                    scenario_label=raw["scenario_label"],
                    discharge_cusecs=int(raw["discharge_cusecs"]),
                    stage_m=float(raw["stage_m"]),
                    blocked_bridge_ids=list(raw.get("blocked_bridge_ids", [])),
                    blocked_edge_ids=list(raw.get("blocked_edge_ids", [])),
                    blocked_route_pattern_ids=list(raw.get("blocked_route_pattern_ids", [])),
                    blocked_station_ids=list(raw.get("blocked_station_ids", [])),
                    preset_id=raw.get("preset_id") or req.preset_id,
                    search_limit_s=raw.get("search_limit_s"),
                    connect_limit_s=raw.get("connect_limit_s"),
                    kpis=KPIMetrics.model_validate(raw["kpis"]),
                    cut_off_hexes=[HexEvalStatus.model_validate(h) for h in raw["cut_off_hexes"]],
                    all_hexes=[HexEvalStatus.model_validate(h) for h in raw["all_hexes"]],
                    unreachable_facilities=[UnreachableFacility.model_validate(u) for u in raw["unreachable_facilities"]],
                    sensitivity_sweep=[SensitivityPoint.model_validate(s) for s in raw["sensitivity_sweep"]],
                    underground_metro_closed=list(raw.get("underground_metro_closed", [])),
                    crowded_corridors=[
                        CrowdingCorridorItem.model_validate(c) for c in raw.get("crowded_corridors", [])
                    ],
                    n_amber_routes=int(raw.get("n_amber_routes", 0)),
                    n_red_routes=int(raw.get("n_red_routes", 0)),
                    baseline_red_share=float(raw.get("baseline_red_share", 0.0)),
                    calibration_status=raw.get("calibration_status", "uncalibrated"),
                )
            except (OSError, KeyError, ValueError, ValidationError):
                continue
        return None

    @app.post("/api/city/{city_id}/evaluate", response_model=EvaluateResponse)
    def evaluate_city(city_id: str, req: EvaluateRequest) -> EvaluateResponse:
        t0 = time.perf_counter()
        store = _get_store(stores, city_id)
        ah = store.current_assumptions_hash()
        prebaked = _try_load_prebaked_eval(store, ah, req)
        if prebaked is not None:
            prebaked.timing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return prebaked
        if store.live_bundle is not None:
            discharge, stage = resolve_live_discharge_stage(
                store.live_bundle, req.discharge_cusecs, req.stage_m
            )
            ev = evaluate_live_v2(
                live=store.live_bundle,
                assumptions=store.assumptions,
                assumptions_hash=ah,
                stage_m=stage,
                blocked_bridge_ids=req.blocked_bridge_ids,
                blocked_edge_ids=req.blocked_edge_ids,
                well_lit_safe=req.well_lit_safe,
                step_free=req.step_free,
                facility_type=req.facility_type,
                limit_s=req.limit_s,
                blocked_route_pattern_ids=req.blocked_route_pattern_ids,
                blocked_station_ids=req.blocked_station_ids,
                override_open_bridge_ids=req.override_open_bridge_ids,
                search_limit_override=req.search_limit_s,
                connect_limit_override=req.connect_limit_s,
            )
            kpis = ev["kpis"]
            cut_off_hexes = ev["cut_off_hexes"]
            all_hexes = ev["all_hexes"]
            unreachable = ev["unreachable"]
            sweep = ev["sweep"]
            closed_list = ev["closed_bridge_ids"]
            ug_closed = ev["underground_metro_closed"]
            extra_eval: dict[str, Any] = {
                "blocked_route_pattern_ids": ev["blocked_route_pattern_ids"],
                "blocked_station_ids": ev["blocked_station_ids"],
                "preset_id": req.preset_id,
                "search_limit_s": ev["search_limit_s"],
                "connect_limit_s": ev["connect_limit_s"],
                "crowded_corridors": ev["crowded_corridors"],
                "n_amber_routes": ev["n_amber_routes"],
                "n_red_routes": ev["n_red_routes"],
                "baseline_red_share": ev["baseline_red_share"],
                "calibration_status": ev["calibration_status"],
            }
        else:
            discharge, stage = _resolve_discharge_stage(req.discharge_cusecs, req.stage_m)
            override_set = set(req.override_open_bridge_ids)
            eff_blocked = [b for b in req.blocked_bridge_ids if b not in override_set]
            kpis, cut_off_hexes, all_hexes, unreachable, sweep, closed = _evaluate_store(
                store=store,
                discharge_cusecs=discharge,
                stage_m=stage,
                blocked_bridge_ids=eff_blocked,
                blocked_edge_ids=req.blocked_edge_ids,
                well_lit_safe=req.well_lit_safe,
                step_free=req.step_free,
                facility_type=req.facility_type,
                limit_s=req.limit_s,
            )
            closed_list = sorted(closed)
            ug_closed = []
            extra_eval = {
                "blocked_route_pattern_ids": list(req.blocked_route_pattern_ids),
                "blocked_station_ids": list(req.blocked_station_ids),
                "preset_id": req.preset_id,
                "search_limit_s": int(req.search_limit_s or store.assumptions.search_limit_s.value),
                "connect_limit_s": int(req.connect_limit_s or req.limit_s),
            }
        # Never echo req.mode="prebaked" on a live CSR evaluation.
        mode_out: DataMode = store.data_mode
        scope_tag = f"[{store.live_bundle.snapshot_mode}] " if store.live_bundle is not None else ""
        timing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        label = (
            f"{scope_tag}Baseline (0 cusecs, {len(closed_list)} closed)"
            if discharge == 0 and not closed_list
            else f"{scope_tag}{discharge:,} cusecs / {stage:.2f} m ({len(closed_list)} closed)"
        )
        return EvaluateResponse(
            city_id=store.city_id,
            data_mode=mode_out,
            is_synthetic=store.is_synthetic,
            timing_ms=timing_ms,
            assumptions_hash=ah,
            data_year=store.current_data_year(),
            scenario_label=label,
            discharge_cusecs=discharge,
            stage_m=stage,
            blocked_bridge_ids=closed_list,
            blocked_edge_ids=req.blocked_edge_ids,
            kpis=kpis,
            cut_off_hexes=cut_off_hexes,
            all_hexes=all_hexes,
            unreachable_facilities=unreachable,
            sensitivity_sweep=sweep,
            underground_metro_closed=ug_closed,
            **extra_eval,
        )

    def _try_load_prebaked_recover(
        store: CityStore,
        ah: str,
        req: RecoverRequest,
    ) -> RecoverResponse | None:
        if req.mode != "prebaked" or req.capacity_aware or req.override_open_bridge_ids:
            return None
        accepted_hashes = _accepted_preset_hashes(store, ah)
        candidates: list[Path] = []
        if req.preset_id:
            p = _safe_preset_path(store.city_id, req.preset_id)
            if p is not None:
                candidates.append(p)
        elif (
            req.stage_m is None
            and req.discharge_cusecs is not None
            and not req.blocked_bridge_ids
            and not req.blocked_edge_ids
            and not req.blocked_route_pattern_ids
            and not req.blocked_station_ids
        ):
            direct = PRESETS_DIR / store.city_id / f"d{int(req.discharge_cusecs)}_{req.facility_type}_k{int(req.shuttle_k)}.json"
            if direct.is_file():
                candidates.append(direct)
            primary_k3 = PRESETS_DIR / store.city_id / f"d{int(req.discharge_cusecs)}_{req.facility_type}_k3.json"
            if primary_k3.is_file() and primary_k3 not in candidates:
                candidates.append(primary_k3)
            flood_alias = PRESETS_DIR / store.city_id / f"flood_{int(req.discharge_cusecs) // 1000}k.json"
            if flood_alias.is_file() and int(req.discharge_cusecs) % 1000 == 0 and flood_alias not in candidates:
                candidates.append(flood_alias)
        for preset_path in candidates:
            try:
                raw = json.loads(preset_path.read_text(encoding="utf-8"))
                if raw.get("assumptions_hash") not in accepted_hashes:
                    continue
                if raw.get("facility_type", req.facility_type) != req.facility_type:
                    continue
                rec_src: dict[str, Any] | None = None
                if int(raw.get("shuttle_k", -1)) == int(req.shuttle_k):
                    rec_src = raw
                elif isinstance(raw.get("recoveries_by_k"), dict):
                    maybe_k = raw["recoveries_by_k"].get(str(int(req.shuttle_k)))
                    if isinstance(maybe_k, dict):
                        rec_src = maybe_k
                if rec_src is None:
                    continue
                return RecoverResponse(
                    city_id=raw["city_id"],
                    data_mode="prebaked",
                    is_synthetic=bool(raw.get("is_synthetic", False)),
                    timing_ms=0.0,
                    assumptions_hash=raw["assumptions_hash"],
                    data_year=int(raw["data_year"]),
                    shuttle_k=int(req.shuttle_k),
                    plans=[PlanComparison.model_validate(p) for p in rec_src["plans"]],
                    selected_shuttles=[ShuttlePlacement.model_validate(s) for s in rec_src["selected_shuttles"]],
                    crowding_flags=dict(rec_src["crowding_flags"]),
                    blocked_route_pattern_ids=list(raw.get("blocked_route_pattern_ids", [])),
                    blocked_station_ids=list(raw.get("blocked_station_ids", [])),
                    preset_id=raw.get("preset_id") or req.preset_id,
                    short_turns_feasible_total=int(rec_src.get("short_turns_feasible_total", 0)),
                    short_turns_applied_count=int(rec_src.get("short_turns_applied_count", 0)),
                    fleet_needed_patterns=int(rec_src.get("fleet_needed_patterns", 0)),
                    fleet_needed_buses=int(rec_src.get("fleet_needed_buses", 0)),
                    people_restored_by_short_turns=float(rec_src.get("people_restored_by_short_turns", 0.0)),
                    people_restored_by_shuttles=float(rec_src.get("people_restored_by_shuttles", 0.0)),
                    background_occupancy=rec_src.get("background_occupancy"),
                    calibration_status=rec_src.get("calibration_status", "uncalibrated"),
                    crowded_corridors=[
                        CrowdingCorridorItem.model_validate(c) for c in rec_src.get("crowded_corridors", [])
                    ],
                    n_amber_routes=int(rec_src.get("n_amber_routes", 0)),
                    n_red_routes=int(rec_src.get("n_red_routes", 0)),
                    baseline_red_share=float(rec_src.get("baseline_red_share", 0.0)),
                    short_turn_detour_coords=list(rec_src.get("short_turn_detour_coords", [])),
                )
            except (OSError, KeyError, ValueError, ValidationError):
                continue
        return None

    @app.post("/api/city/{city_id}/recover", response_model=RecoverResponse)
    def recover_city(city_id: str, req: RecoverRequest) -> RecoverResponse:
        t0 = time.perf_counter()
        store = _get_store(stores, city_id)
        ah = store.current_assumptions_hash()
        prebaked_rec = _try_load_prebaked_recover(store, ah, req)
        if prebaked_rec is not None:
            prebaked_rec.timing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return prebaked_rec
        if store.live_bundle is not None:
            _discharge, stage = resolve_live_discharge_stage(
                store.live_bundle, req.discharge_cusecs, req.stage_m
            )
            rec = recover_live_v2(
                live=store.live_bundle,
                assumptions=store.assumptions,
                assumptions_hash=ah,
                stage_m=stage,
                blocked_bridge_ids=req.blocked_bridge_ids,
                blocked_edge_ids=req.blocked_edge_ids,
                facility_type=req.facility_type,
                shuttle_k=req.shuttle_k,
                blocked_route_pattern_ids=req.blocked_route_pattern_ids,
                blocked_station_ids=req.blocked_station_ids,
                override_open_bridge_ids=req.override_open_bridge_ids,
                search_limit_override=req.search_limit_s,
                connect_limit_override=req.connect_limit_s,
                background_occupancy_override=req.background_occupancy,
                capacity_aware=req.capacity_aware,
            )
            timing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return RecoverResponse(
                city_id=store.city_id,
                data_mode=store.data_mode,
                is_synthetic=store.is_synthetic,
                timing_ms=timing_ms,
                assumptions_hash=ah,
                data_year=store.current_data_year(),
                shuttle_k=req.shuttle_k,
                plans=rec["plans"],
                selected_shuttles=rec["selected_shuttles"],
                crowding_flags=rec["crowding_flags"],
                blocked_route_pattern_ids=rec["blocked_route_pattern_ids"],
                blocked_station_ids=rec["blocked_station_ids"],
                preset_id=req.preset_id,
                short_turns_feasible_total=rec["short_turns_feasible_total"],
                short_turns_applied_count=rec["short_turns_applied_count"],
                fleet_needed_patterns=rec["fleet_needed_patterns"],
                fleet_needed_buses=rec["fleet_needed_buses"],
                people_restored_by_short_turns=rec["people_restored_by_short_turns"],
                people_restored_by_shuttles=rec["people_restored_by_shuttles"],
                background_occupancy=rec["background_occupancy"],
                calibration_status=rec["calibration_status"],
                crowded_corridors=rec["crowded_corridors"],
                n_amber_routes=rec["n_amber_routes"],
                n_red_routes=rec["n_red_routes"],
                baseline_red_share=rec["baseline_red_share"],
                short_turn_detour_coords=rec["short_turn_detour_coords"],
                capacity_aware=bool(rec["capacity_aware"]),
                capacity_aware_note=rec["capacity_aware_note"],
            )
        discharge, stage = _resolve_discharge_stage(req.discharge_cusecs, req.stage_m)
        kpis, cut_off_hexes, _all, _unreach, _sweep, _closed = _evaluate_store(
            store=store,
            discharge_cusecs=discharge,
            stage_m=stage,
            blocked_bridge_ids=req.blocked_bridge_ids,
            blocked_edge_ids=req.blocked_edge_ids,
            well_lit_safe=False,
            step_free=False,
            facility_type=req.facility_type,
            limit_s=3600,
        )
        amber = float(store.assumptions.crowding_amber.value)
        red = float(store.assumptions.crowding_red.value)

        c_shuttles = _build_shuttle_candidates(store, cut_off_hexes, req.shuttle_k)
        c_restored = round(sum(s.people_restored for s in c_shuttles), 1)
        b_shuttles = c_shuttles[: max(0, req.shuttle_k - 1)]
        b_restored = round(sum(s.people_restored for s in b_shuttles) * 0.68, 1)

        tot = max(1.0, kpis.total_people)
        plan_a_cut = kpis.pct_cut_off
        plan_b_cut = round(max(0.0, (kpis.cut_off_people - b_restored) / tot * 100.0), 2)
        plan_c_cut = round(max(0.0, (kpis.cut_off_people - c_restored) / tot * 100.0), 2)

        c_max_load = max((s.load_ratio for s in c_shuttles), default=0.0)
        b_max_load = max((s.load_ratio for s in b_shuttles), default=0.0)

        plans = [
            PlanComparison(
                plan_id="A",
                name="Plan A — Re-route only",
                description="No extra vehicles; residents use remaining open corridors.",
                pct_cut_off=plan_a_cut,
                people_restored=0.0,
                mean_time_s=kpis.reachable_only_mean_s,
                crowding_max_ratio=0.0,
                crowding_flag="green",
                shuttle_count=0,
                shuttles=[],
            ),
            PlanComparison(
                plan_id="B",
                name="Plan B — Fixed nearest shuttles",
                description="Heuristic shuttles placed at nearest river bridge approaches.",
                pct_cut_off=plan_b_cut,
                people_restored=b_restored,
                people_restored_capped=b_restored,
                mean_time_s=round(max(300.0, kpis.reachable_only_mean_s - 90.0), 1),
                crowding_max_ratio=b_max_load,
                crowding_flag=_crowding_level(b_max_load, amber, red),
                shuttle_count=len(b_shuttles),
                shuttles=b_shuttles,
            ),
            PlanComparison(
                plan_id="C",
                name="Plan C — Optimized shuttle coverage (CELF)",
                description="Greedy maximum-coverage placement on open-road corridors (toy).",
                pct_cut_off=plan_c_cut,
                people_restored=c_restored,
                people_restored_capped=c_restored,
                mean_time_s=round(max(300.0, kpis.reachable_only_mean_s - 180.0), 1),
                crowding_max_ratio=c_max_load,
                crowding_flag=_crowding_level(c_max_load, amber, red),
                shuttle_count=len(c_shuttles),
                shuttles=c_shuttles,
            ),
        ]
        crowding_flags = {s.shuttle_id: s.crowding_flag for s in c_shuttles}
        timing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RecoverResponse(
            city_id=store.city_id,
            data_mode=store.data_mode,
            is_synthetic=store.is_synthetic,
            timing_ms=timing_ms,
            assumptions_hash=ah,
            data_year=store.current_data_year(),
            shuttle_k=req.shuttle_k,
            plans=plans,
            selected_shuttles=c_shuttles,
            crowding_flags=crowding_flags,
            capacity_aware=req.capacity_aware,
            capacity_aware_note=CAPACITY_AWARE_NOTE if req.capacity_aware else None,
        )

    def _validate_safe_city_id(city_id: str) -> str:
        safe_city = Path(city_id).name
        if (
            safe_city != city_id
            or not safe_city
            or safe_city in (".", "..")
            or not all(ch.isalnum() or ch in ("_", "-") for ch in safe_city)
        ):
            raise HTTPException(status_code=400, detail="Invalid city id")
        return safe_city

    @app.get("/api/city/{city_id}/criticality/extras")
    def get_criticality_extras(city_id: str) -> Response:
        safe_city = _validate_safe_city_id(city_id)
        root_resolved = BENCHMARKS_DIR.resolve()
        target = (BENCHMARKS_DIR / f"{safe_city}_criticality_extras.json").resolve()
        if not target.is_relative_to(root_resolved) or not target.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Criticality extras not available for {safe_city}",
            )
        return FileResponse(str(target), media_type="application/json")

    @app.get("/api/city/{city_id}/presets")
    def get_city_presets(city_id: str) -> Response:
        safe_city = _validate_safe_city_id(city_id)
        root_resolved = PRESETS_DIR.resolve()
        target = (PRESETS_DIR / safe_city / "index.json").resolve()
        if not target.is_relative_to(root_resolved) or not target.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Presets index not available for {safe_city}",
            )
        return FileResponse(str(target), media_type="application/json")

    @app.get("/api/city/{city_id}/criticality", response_model=CriticalityResponse)
    def get_criticality(city_id: str, mode: Literal["live", "prebaked"] = "live") -> CriticalityResponse:
        store = _get_store(stores, city_id)
        ah = store.current_assumptions_hash()
        accepted_hashes = _accepted_preset_hashes(store, ah)
        tau_val: float | None = None
        extras_path = BENCHMARKS_DIR / f"{store.city_id}_criticality_extras.json"
        if extras_path.is_file():
            try:
                raw_ex = json.loads(extras_path.read_text(encoding="utf-8"))
                k_obj = raw_ex.get("kendall_tau_b")
                if isinstance(k_obj, dict) and isinstance(k_obj.get("tau"), (int, float)):
                    tau_val = float(k_obj["tau"])
                elif isinstance(k_obj, (int, float)):
                    tau_val = float(k_obj)
            except (OSError, ValueError):
                pass
        if mode == "prebaked":
            crit_path = PRESETS_DIR / store.city_id / "criticality.json"
            if crit_path.is_file():
                try:
                    raw = json.loads(crit_path.read_text(encoding="utf-8"))
                    if raw.get("assumptions_hash") in accepted_hashes:
                        return CriticalityResponse(
                            city_id=raw["city_id"],
                            data_mode="prebaked",
                            is_synthetic=bool(raw.get("is_synthetic", False)),
                            assumptions_hash=raw["assumptions_hash"],
                            data_year=int(raw["data_year"]),
                            bridges=[CriticalityItem.model_validate(b) for b in raw["bridges"]],
                            arterials=[CriticalityItem.model_validate(b) for b in raw.get("arterials", [])],
                            transit_patterns=[CriticalityItem.model_validate(b) for b in raw.get("transit_patterns", [])],
                            kendall_tau_b=tau_val,
                        )
                except (OSError, KeyError, ValueError, ValidationError):
                    pass
        if store.live_bundle is not None:
            items = criticality_live(store.live_bundle, store.assumptions, ah)
            art_items: list[CriticalityItem] = []
            tr_items: list[CriticalityItem] = []
            t24b_path = PRESETS_DIR / store.city_id / "criticality.json"
            if t24b_path.is_file():
                try:
                    raw_c = json.loads(t24b_path.read_text(encoding="utf-8"))
                    if raw_c.get("assumptions_hash") in accepted_hashes:
                        art_items = [CriticalityItem.model_validate(b) for b in raw_c.get("arterials", [])]
                        tr_items = [CriticalityItem.model_validate(b) for b in raw_c.get("transit_patterns", [])]
                except (OSError, KeyError, ValueError, ValidationError):
                    pass
            return CriticalityResponse(
                city_id=store.city_id,
                data_mode=store.data_mode,
                is_synthetic=store.is_synthetic,
                assumptions_hash=ah,
                data_year=store.current_data_year(),
                bridges=items,
                arterials=art_items,
                transit_patterns=tr_items,
                kendall_tau_b=tau_val,
            )
        total_pop = sum(h.population for h in store.hexes)
        ranked = sorted(
            store.bridges,
            key=lambda b: (-b.baseline_cut_off_pct, b.discharge_threshold, b.id),
        )[:15]
        items = [
            CriticalityItem(
                rank=rank,
                bridge_id=b.id,
                name=b.name,
                kind=b.kind,
                discharge_threshold=b.discharge_threshold,
                cut_off_pct_if_closed=b.baseline_cut_off_pct,
                people_affected=round(total_pop * b.baseline_cut_off_pct / 100.0, 1),
                mean_delta_s=round(b.baseline_cut_off_pct * 22.0, 1),
                lon=b.lon,
                lat=b.lat,
            )
            for rank, b in enumerate(ranked, start=1)
        ]
        return CriticalityResponse(
            city_id=store.city_id,
            data_mode=store.data_mode,
            is_synthetic=store.is_synthetic,
            assumptions_hash=ah,
            data_year=store.current_data_year(),
            bridges=items,
        )

    @app.get("/api/city/{city_id}/assumptions", response_model=AssumptionsResponse)
    def get_assumptions(city_id: str) -> AssumptionsResponse:
        store = _get_store(stores, city_id)
        return AssumptionsResponse(
            city_id=store.city_id,
            assumptions_hash=store.current_assumptions_hash(),
            data_year=store.current_data_year(),
            assumptions=store.assumptions.model_dump(),
        )

    @app.post("/api/city/{city_id}/assumptions", response_model=AssumptionsResponse)
    def update_assumptions(
        city_id: str,
        payload: dict[str, Any],
        request: Request,
        x_admin_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> AssumptionsResponse:
        _verify_admin_token(x_admin_token, authorization, request)
        store = _get_store(stores, city_id)
        raw = payload.get("assumptions", payload)
        if not isinstance(raw, dict):
            raise HTTPException(status_code=400, detail="Assumptions payload must be a JSON object")
        with store.lock:
            merged = store.assumptions.model_dump()
            for k, v in raw.items():
                if k not in merged:
                    raise HTTPException(status_code=400, detail=f"Unknown assumption key: {k}")
                merged[k] = v
            if (
                "hospital_limit_s" in raw
                and "connect_limit_s" not in raw
                and isinstance(merged.get("hospital_limit_s"), dict)
                and isinstance(merged.get("connect_limit_s"), dict)
            ):
                new_lim = merged["hospital_limit_s"].get("value")
                if isinstance(new_lim, (int, float)):
                    merged["connect_limit_s"]["hospital"] = int(new_lim)
            try:
                updated = AssumptionsConfig.model_validate(merged)
            except ValidationError as exc:
                raise HTTPException(status_code=422, detail=exc.errors()) from exc
            store.assumptions = updated
            store.assumptions_modified = True
            if store.live_bundle is not None:
                store.live_bundle.clear_caches()
            return AssumptionsResponse(
                city_id=store.city_id,
                assumptions_hash=store.current_assumptions_hash(),
                data_year=store.current_data_year(),
                assumptions=store.assumptions.model_dump(),
            )

    @app.post("/api/city/{city_id}/publish", response_model=PublishResponse)
    def publish_to_citizens(
        city_id: str,
        req: PublishRequest,
        request: Request,
        x_admin_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> PublishResponse:
        _verify_admin_token(x_admin_token, authorization, request)

        store = _get_store(stores, city_id)
        valid_ids = {b.id for b in store.bridges}
        override_open_ids = [
            bid
            for bid in req.override_open_bridge_ids
            if bid in valid_ids
            or (bid.startswith("way:") and bid[4:].isdigit())
            or (bid.startswith("pattern:") and bid[8:].isdigit())
        ]
        override_open_set = set(override_open_ids)
        # Allow arterial way:* and transit pattern:* IDs from T24B criticality alongside bridges
        closed_ids = [
            bid
            for bid in req.blocked_bridge_ids
            if (
                bid in valid_ids
                or (bid.startswith("way:") and bid[4:].isdigit())
                or (bid.startswith("pattern:") and bid[8:].isdigit())
            )
            and bid not in override_open_set
        ]
        now_iso = datetime.now(timezone.utc).isoformat()
        with store.lock:
            assumptions_snapshot = store.assumptions
            pub_hash = store.current_assumptions_hash()
            accepted_hashes = _accepted_preset_hashes(store, pub_hash)
        open_facs = (
            compute_open_facilities(
                store.live_bundle,
                req.stage_m,
                closed_ids,
                req.blocked_edge_ids,
                blocked_route_pattern_ids=req.blocked_route_pattern_ids,
                blocked_station_ids=req.blocked_station_ids,
                override_open_bridge_ids=override_open_ids,
            )
            if store.live_bundle is not None
            else list(store.facilities)
        )
        crowding_map: dict[str, CrowdingLevel] = {}
        has_pub_scenario = bool(
            closed_ids
            or req.blocked_edge_ids
            or req.blocked_route_pattern_ids
            or req.blocked_station_ids
            or req.discharge_cusecs > 0
            or req.stage_m > 0.0
        )
        preset_loaded_fallback: dict[str, CrowdingLevel] = {}
        preset_used_full = False
        if req.preset_id and not override_open_ids:
            preset_path = _safe_preset_path(store.city_id, req.preset_id)
            if preset_path is not None:
                try:
                    raw_p = json.loads(preset_path.read_text(encoding="utf-8"))
                    if raw_p.get("assumptions_hash") in accepted_hashes:
                        overrides_differ = (
                            (bool(closed_ids) and set(closed_ids) != set(raw_p.get("blocked_bridge_ids", [])))
                            or set(req.blocked_edge_ids) != set(raw_p.get("blocked_edge_ids", []))
                            or set(req.blocked_route_pattern_ids) != set(raw_p.get("blocked_route_pattern_ids", []))
                            or set(req.blocked_station_ids) != set(raw_p.get("blocked_station_ids", []))
                            or int(req.discharge_cusecs) != int(raw_p.get("discharge_cusecs", 0))
                            or abs(float(req.stage_m) - float(raw_p.get("stage_m", 0.0))) > 1e-3
                        )
                        raw_full_map = raw_p.get("crowding_by_pattern")
                        if (
                            isinstance(raw_full_map, dict)
                            and len(raw_full_map) > 0
                            and not overrides_differ
                        ):
                            crowding_map = {
                                str(k).removeprefix("pattern:"): v
                                for k, v in raw_full_map.items()
                                if v in ("green", "amber", "red")
                            }
                            preset_used_full = bool(crowding_map)
                        elif not overrides_differ:
                            for item in raw_p.get("crowded_corridors", []):
                                raw_pid = str(item.get("pattern_id", "")).strip().removeprefix("pattern:")
                                flag = item.get("crowding_flag")
                                if raw_pid and flag in ("green", "amber", "red"):
                                    preset_loaded_fallback[raw_pid] = flag
                            if preset_loaded_fallback:
                                crowding_map = dict(preset_loaded_fallback)
                                preset_used_full = True
                except (OSError, ValueError):
                    crowding_map = {}
                    preset_loaded_fallback = {}
        if not preset_used_full and has_pub_scenario and store.live_bundle is not None:
            try:
                crowding_map = compute_crowding_by_pattern(
                    store.live_bundle,
                    assumptions_snapshot,
                    pub_hash,
                    req.stage_m,
                    closed_ids,
                    req.blocked_edge_ids,
                    blocked_route_pattern_ids=req.blocked_route_pattern_ids,
                    blocked_station_ids=req.blocked_station_ids,
                    override_open_bridge_ids=override_open_ids,
                )
            except (ValueError, KeyError, RuntimeError) as exc:
                logger.warning("Failed to compute crowding_by_pattern on publish for %s: %s", store.city_id, exc)
                crowding_map = preset_loaded_fallback
        elif not crowding_map and preset_loaded_fallback:
            crowding_map = preset_loaded_fallback
        note = req.advisory_note.strip() or (
            f"Published {len(closed_ids)} crossing closure(s) and {len(req.approved_shuttles)} approved shuttle(s)."
        )
        valid_hex_ids = {h.hex_id for h in store.hexes}
        safe_cut_hex_ids = sorted({hid for hid in req.cut_off_hex_ids if hid in valid_hex_ids})
        safe_cut_wards = sorted({str(w).strip() for w in req.cut_off_wards if str(w).strip()})
        new_pub = PublishedState(
            published_at=now_iso,
            discharge_cusecs=req.discharge_cusecs,
            stage_m=req.stage_m,
            blocked_bridge_ids=closed_ids,
            override_open_bridge_ids=override_open_ids,
            blocked_edge_ids=req.blocked_edge_ids,
            blocked_route_pattern_ids=list(req.blocked_route_pattern_ids),
            blocked_station_ids=list(req.blocked_station_ids),
            preset_id=req.preset_id,
            approved_shuttles=req.approved_shuttles,
            advisory_note=note,
            assumptions_hash=pub_hash,
            open_facilities=open_facs,
            crowding_by_pattern=crowding_map,
            cut_off_hex_ids=safe_cut_hex_ids,
            cut_off_wards=safe_cut_wards,
        )
        payload_text = json.dumps(
            {
                "published_at": now_iso,
                "discharge_cusecs": req.discharge_cusecs,
                "stage_m": req.stage_m,
                "blocked_bridge_ids": closed_ids,
                "override_open_bridge_ids": override_open_ids,
                "blocked_edge_ids": req.blocked_edge_ids,
                "blocked_route_pattern_ids": list(req.blocked_route_pattern_ids),
                "blocked_station_ids": list(req.blocked_station_ids),
                "preset_id": req.preset_id,
                "approved_shuttles": [s.model_dump() for s in req.approved_shuttles],
                "advisory_note": note,
                "assumptions_hash": pub_hash,
                "open_facilities": [f.model_dump() for f in open_facs],
                "crowding_by_pattern": crowding_map,
                "cut_off_hex_ids": safe_cut_hex_ids,
                "cut_off_wards": safe_cut_wards,
            },
            indent=2,
        )
        with store.lock:
            PUBLISHED_DIR.mkdir(parents=True, exist_ok=True)
            pub_target = PUBLISHED_DIR / f"{store.city_id}.json"
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=PUBLISHED_DIR,
                    suffix=".tmp",
                    delete=False,
                ) as tmp_fh:
                    tmp_path = tmp_fh.name
                    tmp_fh.write(payload_text)
                    tmp_fh.flush()
                    os.fsync(tmp_fh.fileno())
                os.replace(tmp_path, pub_target)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
            store.published = new_pub
        return PublishResponse(
            city_id=store.city_id,
            published_at=now_iso,
            assumptions_hash=pub_hash,
            closure_count=len(closed_ids),
            shuttle_count=len(req.approved_shuttles),
            advisory_note=note,
        )

    @app.get("/api/city/{city_id}/transit", response_model=TransitResponse)
    def get_city_transit(city_id: str, limit: int = 80) -> TransitResponse:
        store = _get_store(stores, city_id)
        safe_limit = max(1, min(500, int(limit)))
        if store.live_bundle is not None:
            stations, patterns = get_transit_picker_data(
                store.live_bundle, max_bus_patterns=safe_limit
            )
        else:
            stations, patterns = [], []
        return TransitResponse(
            city_id=store.city_id,
            data_mode=store.data_mode,
            is_synthetic=store.is_synthetic,
            metro_stations=stations,
            bus_patterns=patterns,
        )

    @app.get("/api/city/{city_id}/citizen/closures", response_model=CitizenClosuresResponse)
    def get_citizen_closures(city_id: str, request: Request, response: Response) -> CitizenClosuresResponse | Response:
        store = _get_store(stores, city_id)
        with store.lock:
            pub = store.published
            citizen_hash = store.citizen_assumptions_hash()
            etag = f'W/"pub-{pub.published_at or "none"}-{citizen_hash}"'
            inm = request.headers.get("if-none-match", "")
            if inm and etag in inm:
                return Response(status_code=304, headers={"ETag": etag, "Cache-Control": "no-store"})
            response.headers["ETag"] = etag
            response.headers["Cache-Control"] = "no-store"
            has_alert = pub.published_at is not None and (
                len(pub.blocked_bridge_ids) > 0
                or len(pub.blocked_edge_ids) > 0
                or len(pub.blocked_route_pattern_ids) > 0
                or len(pub.blocked_station_ids) > 0
                or pub.discharge_cusecs > 0
                or pub.stage_m > 0.0
                or len(pub.cut_off_hex_ids) > 0
            )
            return CitizenClosuresResponse(
                city_id=store.city_id,
                published_at=pub.published_at,
                has_published_alert=has_alert,
                advisory_note=pub.advisory_note if pub.published_at else "No active published closures. Showing normal saved routes.",
                schedule_label="Saved static schedule (GTFS)",
                data_mode=store.data_mode,
                is_synthetic=store.is_synthetic,
                data_year=store.current_data_year(),
                assumptions_hash=citizen_hash,
                closed_bridge_ids=list(pub.blocked_bridge_ids),
                override_open_bridge_ids=list(pub.override_open_bridge_ids),
                closed_edge_ids=list(pub.blocked_edge_ids),
                blocked_route_pattern_ids=list(pub.blocked_route_pattern_ids),
                blocked_station_ids=list(pub.blocked_station_ids),
                preset_id=pub.preset_id,
                discharge_cusecs=pub.discharge_cusecs,
                stage_m=pub.stage_m,
                approved_shuttles=list(pub.approved_shuttles),
                open_facilities=list(pub.open_facilities) if pub.open_facilities is not None else list(store.facilities),
                underground_metro_closed=(
                    closed_underground_metro_stations(store.live_bundle, pub.stage_m)
                    if store.live_bundle is not None
                    else []
                ),
                crowding_by_pattern=dict(pub.crowding_by_pattern),
                cut_off_hex_ids=list(pub.cut_off_hex_ids),
                cut_off_wards=list(pub.cut_off_wards),
                emergency_number="112",
            )

    @app.get(
        "/api/city/{city_id}/places/search",
        response_model=PlaceSearchResponse,
        response_model_exclude_none=False,
    )
    def search_places(
        city_id: str,
        q: str = Query(..., min_length=2, max_length=120),
        limit: int = Query(default=8, ge=1, le=15),
    ) -> PlaceSearchResponse:
        q_clean = q.strip()
        if len(q_clean) < 2:
            raise HTTPException(
                status_code=422,
                detail="Search query must contain at least 2 non-whitespace characters.",
            )
        store = _get_store(stores, city_id)
        with store.lock:
            pub = store.published
            cut_off_hex_ids = set(pub.cut_off_hex_ids)
            open_facility_ids = (
                {f.id for f in pub.open_facilities}
                if pub.open_facilities is not None
                else None
            )
            closed_station_ids = set(pub.blocked_station_ids)
            blocked_bridge_ids = set(pub.blocked_bridge_ids)
            override_open_bridge_ids = set(pub.override_open_bridge_ids)
            stage_m = float(pub.stage_m)
            live = store.live_bundle
            bbox_full = store.profile.bbox_full
        index = app.state.place_indices.get(store.city_id)
        if index is None:
            index = build_local_place_index(
                live,
                fallback_facilities=store.facilities,
                fallback_bridges=store.bridges,
            )
            app.state.place_indices[store.city_id] = index
        closed_ug_metro_names = (
            set(closed_underground_metro_stations(live, stage_m))
            if live is not None
            else set()
        )
        enable_external = os.environ.get("ANVEXA_ENABLE_EXTERNAL_GEOCODE", "1").strip() != "0"
        return search_city_places(
            store.city_id,
            q_clean,
            limit=limit,
            bbox_full=bbox_full,
            index=index,
            cut_off_hex_ids=cut_off_hex_ids,
            open_facility_ids=open_facility_ids,
            closed_station_ids=closed_station_ids,
            closed_ug_metro_names=closed_ug_metro_names,
            blocked_bridge_ids=blocked_bridge_ids,
            override_open_bridge_ids=override_open_bridge_ids,
            stage_m=stage_m,
            live=live,
            nominatim=app.state.nominatim_proxy,
            enable_external=enable_external,
        )

    @app.post(
        "/api/city/{city_id}/citizen/route",
        response_model=CitizenPointRouteResponse,
        response_model_exclude_none=False,
    )
    def route_citizen_custom(
        city_id: str,
        req: CitizenPointRouteRequest,
    ) -> CitizenPointRouteResponse:
        store = _get_store(stores, city_id)
        min_lon, min_lat, max_lon, max_lat = store.profile.bbox_full
        pad = 0.02
        if not (
            (min_lon - pad) <= req.origin_lon <= (max_lon + pad)
            and (min_lat - pad) <= req.origin_lat <= (max_lat + pad)
        ):
            raise HTTPException(
                status_code=400,
                detail="Origin coordinates are outside the city coverage area.",
            )
        if not (
            (min_lon - pad) <= req.dest_lon <= (max_lon + pad)
            and (min_lat - pad) <= req.dest_lat <= (max_lat + pad)
        ):
            raise HTTPException(
                status_code=400,
                detail="Destination coordinates are outside the city coverage area.",
            )
        with store.lock:
            live = store.live_bundle
            assumptions_snapshot = store.assumptions
            pub = store.published
            assumptions_hash = pub.assumptions_hash or store.initial_assumptions_hash
            pub_stage_m = float(pub.stage_m)
            pub_discharge = float(pub.discharge_cusecs)
            pub_blocked_bridge_ids = list(pub.blocked_bridge_ids)
            pub_blocked_edge_ids = list(pub.blocked_edge_ids)
            pub_override_open_bridge_ids = list(pub.override_open_bridge_ids)
            pub_blocked_route_pattern_ids = list(pub.blocked_route_pattern_ids)
            pub_blocked_station_ids = list(pub.blocked_station_ids)
            pub_crowding_by_pattern = dict(pub.crowding_by_pattern)
            pub_cut_off_hex_ids = list(pub.cut_off_hex_ids)
            pub_open_facilities = (
                list(pub.open_facilities) if pub.open_facilities is not None else None
            )
            pub_at = pub.published_at
        if live is None:
            raise HTTPException(
                status_code=503,
                detail="Live routing graph is not available for this city.",
            )
        return route_citizen_point_to_point(
            live,
            assumptions_snapshot,
            req=req,
            published_stage_m=pub_stage_m,
            published_discharge_cusecs=pub_discharge,
            published_blocked_bridge_ids=pub_blocked_bridge_ids,
            published_blocked_edge_ids=pub_blocked_edge_ids,  # type: ignore[arg-type]
            published_override_open_bridge_ids=pub_override_open_bridge_ids,
            published_blocked_route_pattern_ids=pub_blocked_route_pattern_ids,
            published_blocked_station_ids=pub_blocked_station_ids,
            published_crowding_by_pattern=pub_crowding_by_pattern,
            published_cut_off_hex_ids=pub_cut_off_hex_ids,
            published_open_facilities=pub_open_facilities,
            published_at=pub_at,
            assumptions_hash=assumptions_hash,
        )

    @app.get("/api/city/{city_id}/report.csv")
    def download_situation_report_csv(
        city_id: str,
        discharge_cusecs: int = 40000,
        facility_type: Literal["hospital", "school", "market", "shelter", "all"] = "hospital",
        shuttle_k: int = 3,
        limit_s: int = 3600,
    ) -> Response:
        """T43: Export deterministic CSV situation report for a given scenario."""
        store = _get_store(stores, city_id)
        ah = store.current_assumptions_hash()
        ev = evaluate_city(
            city_id,
            EvaluateRequest(
                discharge_cusecs=max(0, min(200000, int(discharge_cusecs))),
                facility_type=facility_type,
                limit_s=max(60, min(14400, int(limit_s))),
                mode="live",
            ),
        )
        rec = recover_city(
            city_id,
            RecoverRequest(
                discharge_cusecs=max(0, min(200000, int(discharge_cusecs))),
                facility_type=facility_type,
                shuttle_k=max(0, min(12, int(shuttle_k))),
            ),
        )
        def _csv_safe(val: Any) -> Any:
            if not isinstance(val, str):
                return val
            stripped = val.lstrip()
            if (stripped and stripped[0] in ("=", "+", "-", "@", "\t", "\r")) or (val and val[0] in ("\t", "\r")):
                return "'" + val
            return val

        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["section", "key", "value", "extra"])
        w.writerow(["meta", "city_id", _csv_safe(store.city_id), ""])
        w.writerow(["meta", "data_mode", _csv_safe(str(ev.data_mode)), _csv_safe(f"is_synthetic={ev.is_synthetic}")])
        w.writerow(["meta", "assumptions_hash", _csv_safe(ah), _csv_safe(f"data_year={ev.data_year}")])
        w.writerow(["meta", "discharge_cusecs", ev.discharge_cusecs, _csv_safe(f"stage_m={ev.stage_m}")])
        w.writerow(["kpi", "pct_cut_off", ev.kpis.pct_cut_off, _csv_safe(f"people={ev.kpis.cut_off_people}")])
        w.writerow(["kpi", "total_people", ev.kpis.total_people, _csv_safe(f"facility_type={facility_type}")])
        w.writerow(["kpi", "baseline_mean_s", ev.kpis.baseline_mean_s, ""])
        w.writerow(["kpi", "reachable_only_mean_s", ev.kpis.reachable_only_mean_s, ""])
        w.writerow(["kpi", "fixed_cohort_delta_s", ev.kpis.fixed_cohort_delta_s, ""])
        w.writerow(["kpi", "worst_ward", _csv_safe(ev.kpis.worst_ward_name), _csv_safe(f"pct={ev.kpis.worst_ward_cut_off_pct}")])
        w.writerow(["kpi", "unreachable_facilities", ev.kpis.unreachable_facilities_count, ""])
        w.writerow(["closures", "closed_bridge_count", len(ev.blocked_bridge_ids), _csv_safe(";".join(ev.blocked_bridge_ids[:50]))])
        for p in rec.plans:
            w.writerow([_csv_safe(f"plan_{p.plan_id}"), "pct_cut_off", p.pct_cut_off, _csv_safe(f"restored={p.people_restored};capped={p.people_restored_capped};shuttles={p.shuttle_count};crowding={p.crowding_flag}")])
        for s in rec.selected_shuttles:
            w.writerow(["shuttle", _csv_safe(s.shuttle_id), _csv_safe(s.corridor), _csv_safe(f"restored={s.people_restored};load={s.load_ratio};flag={s.crowding_flag};rescue={s.needs_rescue_access}")])
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{store.city_id}_situation_report.csv"'},
        )

    @app.get("/api/city/{city_id}/basemap")
    def get_city_basemap(city_id: str) -> Response:
        """Serve pre-exported offline road network + ward boundaries for the Canvas2D map."""
        safe_city = Path(city_id).name
        if (
            safe_city != city_id
            or not safe_city
            or safe_city in (".", "..")
            or not all(ch.isalnum() or ch in ("_", "-") for ch in safe_city)
        ):
            raise HTTPException(status_code=400, detail="Invalid city id")
        root_resolved = SNAPSHOTS_DIR.resolve()
        wards_target = (SNAPSHOTS_DIR / safe_city / "wards.geojson").resolve()
        if wards_target.is_relative_to(root_resolved) and wards_target.is_file():
            try:
                wards_fc = json.loads(wards_target.read_text(encoding="utf-8"))
                return JSONResponse(
                    content={"city_id": safe_city, "arterials": [], "local": [], "wards": wards_fc},
                    headers={"Cache-Control": "public, max-age=86400"},
                )
            except (OSError, ValueError):
                pass
        target = (SNAPSHOTS_DIR / safe_city / "basemap_roads.json").resolve()
        if not target.is_relative_to(root_resolved) or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Basemap not found for {safe_city}")
        return FileResponse(
            str(target),
            media_type="application/json",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.post("/api/sms/webhook")
    async def sms_webhook(
        request: Request,
        x_webhook_secret: str | None = Header(default=None, alias="X-Webhook-Secret"),
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> JSONResponse:
        """Receive httpSMS CloudEvents webhook (`message.phone.received`) into Admin inbox."""
        client_host = request.client.host if request.client is not None else ""
        ok, status_code, detail = verify_webhook_secret(x_webhook_secret, authorization, client_host)
        if not ok:
            raise HTTPException(status_code=status_code, detail=detail)
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON") from exc
        if not isinstance(payload, dict) or payload.get("type") != "message.phone.received":
            return JSONResponse({"ignored": True})
        data = payload.get("data")
        if not isinstance(data, dict):
            return JSONResponse({"ignored": True})
        sender = str(data.get("contact") or "").strip()
        content = str(data.get("content") or "").strip()
        if not sender or not content:
            return JSONResponse({"ignored": True, "reason": "missing_contact_or_content"})
        if not E164_RE.match(sender):
            return JSONResponse({"ignored": True, "reason": "invalid_phone_format"})
        try:
            parsed = parse_anvexa_sms(content)
        except ValueError as exc:
            return JSONResponse({"ignored": True, "reason": str(exc)})
        if parsed is None:
            return JSONResponse({"ignored": True})
        if parsed["city_id"] not in stores:
            return JSONResponse({"ignored": True, "reason": f"unknown_city:{parsed['city_id']}"})
        record = append_sms_report(
            REPORTS_DIR,
            city_id=parsed["city_id"],
            sender_phone=sender,
            lat=parsed["lat"],
            lon=parsed["lon"],
            profile=parsed["profile"],
            kind=parsed["kind"],
            note=parsed["note"],
        )
        return JSONResponse(
            {
                "accepted": True,
                "report_id": record["id"],
                "city_id": record["city_id"],
                "kind": record["kind"],
                "profile": record["profile"],
            }
        )

    @app.post("/api/city/{city_id}/help-request")
    def create_citizen_help_request(
        city_id: str,
        req: CitizenHelpRequest,
    ) -> JSONResponse:
        """Accept direct Citizen condition reports (OK / Need Transport / Emergency) into Admin inbox."""
        store = _get_store(stores, city_id)
        try:
            record = append_web_help_report(
                REPORTS_DIR,
                city_id=store.city_id,
                device_id=req.device_id,
                lat=req.lat,
                lon=req.lon,
                profile=req.profile,
                kind=req.kind,
                note=req.note,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(
            {
                "accepted": True,
                "report_id": record["id"],
                "city_id": record["city_id"],
                "kind": record["kind"],
                "profile": record["profile"],
                "received_at": record["received_at"],
            }
        )

    @app.get("/api/city/{city_id}/reports", response_model=CitizenReportsResponse)
    def get_city_reports(
        city_id: str,
        request: Request,
        limit: int = 50,
        offset: int = 0,
        x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> CitizenReportsResponse:
        _verify_admin_token(x_admin_token, authorization, request)
        store = _get_store(stores, city_id)
        items = list_reports(REPORTS_DIR, store.city_id)
        total_cnt = len(items)
        open_cnt = sum(1 for it in items if it.get("status") == "open")
        safe_limit = max(1, min(500, int(limit)))
        safe_offset = max(0, int(offset))
        page = items[safe_offset : safe_offset + safe_limit]
        return CitizenReportsResponse(
            city_id=store.city_id,
            count=len(page),
            open_count=open_cnt,
            total_count=total_cnt,
            offset=safe_offset,
            limit=safe_limit,
            has_more=(safe_offset + len(page)) < total_cnt,
            reports=page,
        )

    @app.post("/api/city/{city_id}/reports/{report_id}/resolve")
    def resolve_city_report(
        city_id: str,
        report_id: str,
        req: ResolveReportRequest,
        request: Request,
        x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> JSONResponse:
        _verify_admin_token(x_admin_token, authorization, request)
        store = _get_store(stores, city_id)
        updated = resolve_report(REPORTS_DIR, store.city_id, report_id, req.status)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Report not found: {report_id}")
        return JSONResponse(updated)

    @app.get("/phone-pack/{city_id}/{filename}")
    def get_phone_pack_file(city_id: str, filename: str) -> Response:
        """T38/T39: Serve chunked offline citizen pack files with strict path-traversal guard."""
        safe_city = Path(city_id).name
        safe_name = Path(filename).name
        if (
            safe_city != city_id
            or not safe_city
            or safe_city in (".", "..")
            or not all(ch.isalnum() or ch in ("_", "-") for ch in safe_city)
            or safe_name != filename
            or not (safe_name.endswith(".json") or safe_name.endswith(".json.gz"))
        ):
            raise HTTPException(status_code=400, detail="Invalid phone pack path")
        root_resolved = PHONE_PACKS_DIR.resolve()
        for folder in (f"{safe_city}_full", safe_city):
            target = (PHONE_PACKS_DIR / folder / safe_name).resolve()
            if not target.is_relative_to(root_resolved):
                raise HTTPException(status_code=400, detail="Invalid phone pack path")
            if target.is_file():
                media = "application/gzip" if safe_name.endswith(".gz") else "application/json"
                return FileResponse(str(target), media_type=media, headers={"Cache-Control": "no-cache" if safe_name == "manifest.json" else "public, max-age=3600"})
        raise HTTPException(status_code=404, detail=f"Phone pack file not found: {safe_city}/{safe_name}")

    @app.get("/tiles/{city_id}.pmtiles")
    def get_pmtiles(city_id: str, request: Request) -> Response:
        safe_city = Path(city_id).name
        if safe_city != city_id or not all(ch.isalnum() or ch in ("_", "-") for ch in safe_city):
            raise HTTPException(status_code=400, detail="Invalid city id")
        root_resolved = BASEMAP_DIR.resolve()
        candidate = (BASEMAP_DIR / f"{safe_city}.pmtiles").resolve()
        if not candidate.is_relative_to(root_resolved) or not candidate.is_file():
            candidate = (BASEMAP_DIR / "city.pmtiles").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise HTTPException(status_code=400, detail="Invalid tile path")
        return serve_pmtiles(candidate, request.headers.get("range"))

    # Static offline MapLibre font glyphs & sprites (T04)
    public_dir = REPO_ROOT / "frontend" / "public"
    for sub in ("fonts", "sprites"):
        sub_dir = public_dir / sub
        if sub_dir.is_dir():
            app.mount(f"/{sub}", StaticFiles(directory=str(sub_dir)), name=sub)

    # Static SPA & offline PWA mount (zero external URLs)
    if FRONTEND_DIST_DIR.is_dir():
        assets_dir = FRONTEND_DIST_DIR / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        for static_name, media in (
            ("styles.css", "text/css; charset=utf-8"),
            ("app.js", "application/javascript; charset=utf-8"),
            ("worker_router.js", "application/javascript; charset=utf-8"),
            ("sw.js", "application/javascript; charset=utf-8"),
            ("manifest.webmanifest", "application/manifest+json; charset=utf-8"),
            ("icon.svg", "image/svg+xml"),
        ):
            fp = FRONTEND_DIST_DIR / static_name
            if fp.is_file():
                def _make_static(path: Path = fp, mt: str = media):
                    def _serve() -> Response:
                        return FileResponse(str(path), media_type=mt)
                    return _serve
                app.add_api_route(f"/{static_name}", _make_static(), methods=["GET"], include_in_schema=False)

        @app.get("/", include_in_schema=False)
        @app.get("/admin", include_in_schema=False)
        def spa_index() -> Response:
            index = FRONTEND_DIST_DIR / "index.html"
            if index.is_file():
                return FileResponse(str(index))
            return JSONResponse({"message": "Frontend build not found"})

    return app


app = create_app()
