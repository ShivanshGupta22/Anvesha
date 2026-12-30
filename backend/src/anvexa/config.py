"""T06: City-agnostic config & assumptions schema (Rule A2.7: zero hardcoded city names)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

SourceKind = Literal["assumption", "agency", "literature", "unsourced"]
VALID_SOURCES: frozenset[str] = frozenset({"assumption", "agency", "literature", "unsourced"})


def _check_finite_number(v: Any, label: str = "value") -> int | float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{label} must be a finite numeric value (not bool), got {v!r}")
    if not math.isfinite(float(v)):
        raise ValueError(f"{label} must be finite, got {v!r}")
    return v


class SourcedValue(BaseModel):
    value: float | int
    source: SourceKind
    note: str = ""

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, v: Any) -> Any:
        return _check_finite_number(v, "value")


class SourcedOptionalInt(BaseModel):
    value: int | None = None
    source: SourceKind
    note: str = ""

    @field_validator("value", mode="before")
    @classmethod
    def _validate_optional_int(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"value must be an int or None (not bool), got {v!r}")
        if v < 0:
            raise ValueError(f"value must be >= 0 or None, got {v!r}")
        return v


class SourcedBool(BaseModel):
    value: bool
    source: SourceKind
    note: str = ""


class ConnectLimitConfig(BaseModel):
    hospital: int
    school: int
    market: int
    source: SourceKind
    note: str = ""

    @field_validator("hospital", "school", "market", mode="before")
    @classmethod
    def _validate_positive_int(cls, v: Any) -> Any:
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise ValueError(f"connect_limit_s entry must be a positive int (not bool), got {v!r}")
        return v


class SafetyProxyWeightsConfig(BaseModel):
    primary_to_tertiary: float
    residential_local: float
    isolated_stretch: float
    source: SourceKind
    note: str = ""

    @field_validator("primary_to_tertiary", "residential_local", "isolated_stretch", mode="before")
    @classmethod
    def _validate_positive_weight(cls, v: Any) -> Any:
        val = _check_finite_number(v, "safety_proxy_weights entry")
        if float(val) <= 0.0:
            raise ValueError(f"safety_proxy_weights entry must be > 0, got {v!r}")
        return val


class AssumptionsConfig(BaseModel):
    seed: SourcedValue
    min_w_s: SourcedValue
    hospital_limit_s: SourcedValue
    school_limit_s: SourcedValue
    market_limit_s: SourcedValue
    connect_limit_s: ConnectLimitConfig
    search_limit_s: SourcedValue
    walk_speed_mps: SourcedValue
    slope_cap_pct: SourcedValue
    steps_multiplier: SourcedValue
    safety_lit_factor: SourcedValue
    safety_unknown_factor: SourcedValue
    safety_unlit_factor: SourcedValue
    safety_proxy_weights: SafetyProxyWeightsConfig
    transfer_max_m: SourcedValue
    bridge_river_buffer_m: SourcedValue
    shuttle_speed_mps: SourcedValue
    shuttle_wait_s: SourcedValue
    short_turn_max_detour_m: SourcedValue
    short_turn_apply_cap: SourcedOptionalInt
    depth_speed_enabled: SourcedBool
    congestion_factor: SourcedValue
    essential_trip_rate: SourcedValue
    share_using_transit: SourcedValue
    background_occupancy: SourcedValue
    bus_vehicle_capacity: SourcedValue
    metro_vehicle_capacity: SourcedValue
    crowding_amber: SourcedValue
    crowding_red: SourcedValue
    crowding_pctile: SourcedValue
    max_celf_candidates: SourcedValue
    vehicle_speed_mps: dict[str, float | str] = Field(default_factory=dict)

    @field_validator(
        "min_w_s",
        "hospital_limit_s",
        "school_limit_s",
        "market_limit_s",
        "search_limit_s",
        "walk_speed_mps",
        "slope_cap_pct",
        "steps_multiplier",
        "safety_lit_factor",
        "safety_unknown_factor",
        "safety_unlit_factor",
        "transfer_max_m",
        "bridge_river_buffer_m",
        "shuttle_speed_mps",
        "short_turn_max_detour_m",
        "bus_vehicle_capacity",
        "metro_vehicle_capacity",
        "crowding_amber",
        "crowding_red",
        "max_celf_candidates",
    )
    @classmethod
    def _validate_strictly_positive(cls, v: SourcedValue) -> SourcedValue:
        if float(v.value) <= 0.0:
            raise ValueError(f"Expected strictly positive (> 0) assumption value, got {v.value!r}")
        return v

    @field_validator("shuttle_wait_s")
    @classmethod
    def _validate_nonnegative(cls, v: SourcedValue) -> SourcedValue:
        if float(v.value) < 0.0:
            raise ValueError(f"shuttle_wait_s must be >= 0, got {v.value!r}")
        return v

    @field_validator("congestion_factor")
    @classmethod
    def _validate_congestion(cls, v: SourcedValue) -> SourcedValue:
        if float(v.value) < 1.0:
            raise ValueError(f"congestion_factor must be >= 1.0, got {v.value!r}")
        return v

    @field_validator("essential_trip_rate", "share_using_transit", "background_occupancy")
    @classmethod
    def _validate_unit_interval(cls, v: SourcedValue) -> SourcedValue:
        if not (0.0 <= float(v.value) <= 1.0):
            raise ValueError(f"Share/ratio assumption must be in [0, 1], got {v.value!r}")
        return v

    @field_validator("crowding_pctile")
    @classmethod
    def _validate_pctile(cls, v: SourcedValue) -> SourcedValue:
        if not (0.0 <= float(v.value) <= 100.0):
            raise ValueError(f"crowding_pctile must be in [0, 100], got {v.value!r}")
        return v

    @field_validator("vehicle_speed_mps", mode="before")
    @classmethod
    def _validate_vehicle_speed_mps(cls, v: Any) -> Any:
        if not isinstance(v, dict):
            raise ValueError(f"vehicle_speed_mps must be a dict, got {type(v).__name__}")
        for key, val in v.items():
            if key == "source":
                if not isinstance(val, str) or val not in VALID_SOURCES:
                    raise ValueError(
                        f"vehicle_speed_mps.source must be one of {sorted(VALID_SOURCES)}, got {val!r}"
                    )
            elif key == "note":
                if not isinstance(val, str):
                    raise ValueError(f"vehicle_speed_mps.note must be a str, got {type(val).__name__}")
            elif isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"vehicle_speed_mps[{key!r}] must be a numeric speed, got {val!r}")
            elif not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(
                    f"vehicle_speed_mps[{key!r}] must be finite and > 0, got {val!r}"
                )
        return v

    def config_hash(self) -> str:
        payload = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class LadderRung(BaseModel):
    discharge_cusecs: int
    locality: str
    lon: float
    lat: float
    source: str


class AssetThreshold(BaseModel):
    name: str
    discharge_cusecs: int
    source: str


class BridgeSelectorSpec(BaseModel):
    source: str
    top_k: int = Field(ge=1)


class PresetSpec(BaseModel):
    id: str
    label: str
    description: str = ""
    discharge_cusecs: int | None = None
    blocked_bridge_ids: list[str] = Field(default_factory=list)
    blocked_station_ids: list[str] = Field(default_factory=list)
    blocked_route_pattern_ids: list[int] = Field(default_factory=list)
    use_derived_critical_bridges: bool = False
    bridge_selector: BridgeSelectorSpec | None = None
    expected_note: str = ""


class CityProfile(BaseModel):
    id: str
    name: str
    bbox_full: tuple[float, float, float, float]       # (min_lon, min_lat, max_lon, max_lat)
    bbox_corridor: tuple[float, float, float, float]   # (min_lon, min_lat, max_lon, max_lat)
    named_rivers: list[str] = Field(default_factory=list)
    underground_metro_stations: list[str] = Field(default_factory=list)
    flood_ladder: list[LadderRung] = Field(default_factory=list)
    asset_thresholds: list[AssetThreshold] = Field(default_factory=list)
    presets: list[PresetSpec] = Field(default_factory=list)
    population_source: str = "WorldPop"
    population_year: int = 2020
    showcase_event: str = ""
    raw_files: dict[str, Any] = Field(default_factory=dict)

    @field_validator("bbox_full", "bbox_corridor")
    @classmethod
    def _validate_bbox_ordering(cls, v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        min_lon, min_lat, max_lon, max_lat = v
        if not all(math.isfinite(float(c)) for c in v):
            raise ValueError(f"bbox coordinates must be finite, got {v!r}")
        if min_lon >= max_lon or min_lat >= max_lat:
            raise ValueError(
                f"bbox must satisfy min_lon < max_lon and min_lat < max_lat, got {v!r}"
            )
        return v


def load_assumptions(path: Path) -> AssumptionsConfig:
    return AssumptionsConfig.model_validate(json.loads(path.read_text(encoding="utf-8")))


def save_assumptions(cfg: AssumptionsConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg.model_dump(), indent=2, sort_keys=True), encoding="utf-8")


def load_city_profile(path: Path) -> CityProfile:
    return CityProfile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def save_city_profile(profile: CityProfile, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(profile.model_dump(), sort_keys=True), encoding="utf-8")
