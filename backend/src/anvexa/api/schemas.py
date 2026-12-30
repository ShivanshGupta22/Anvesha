"""T27: Pydantic schemas for the Anvexa canonical FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DataMode = Literal["live", "prebaked", "toy"]
FacilityType = Literal["hospital", "school", "market", "shelter"]
FacilityQuery = Literal["hospital", "school", "market", "shelter", "all"]
CrowdingLevel = Literal["green", "amber", "red"]
CalibrationStatus = Literal["calibrated", "uncalibrated"]


class CitySummary(BaseModel):
    id: str
    name: str
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]
    population_source: str
    population_year: int
    showcase_event: str
    data_mode: DataMode
    is_synthetic: bool


class BridgeItem(BaseModel):
    id: str
    name: str
    kind: Literal["river_bridge", "dry_flyover", "underpass", "arterial"]
    lon: float
    lat: float
    discharge_threshold: int
    baseline_cut_off_pct: float
    coordinates: list[tuple[float, float]] = Field(default_factory=list)


class FacilityItem(BaseModel):
    id: str
    name: str
    type: FacilityType
    lon: float
    lat: float
    open: bool = True
    crowding_ratio: float = 0.0
    crowding_level: CrowdingLevel = "green"
    well_lit_access: bool = True
    step_free_access: bool = True


class HexZone(BaseModel):
    hex_id: str
    ward: str
    population: float
    center: tuple[float, float]
    polygon: list[tuple[float, float]]
    side: Literal["north", "south"]
    elevation_rank: int


class BaseResponse(BaseModel):
    city: CitySummary
    data_mode: DataMode
    is_synthetic: bool
    data_year: int
    assumptions_hash: str
    assumptions: dict[str, Any]
    schedule_label: str
    sms_gateway_number: str | None = None
    river_line: list[tuple[float, float]]
    bridges: list[BridgeItem]
    facilities: list[FacilityItem]
    hexes: list[HexZone]
    tag_coverage: dict[str, Any] = Field(default_factory=dict)
    flood_ladder: list[dict[str, Any]] = Field(default_factory=list)
    rivers_geojson: dict[str, Any] | None = None
    underground_metro_closed: list[str] = Field(default_factory=list)


class _ScenarioRequestBase(BaseModel):
    discharge_cusecs: int | None = Field(default=None, ge=0, le=200000)
    stage_m: float | None = Field(default=None, ge=0.0, le=25.0)
    blocked_bridge_ids: list[str] = Field(default_factory=list, max_length=1000)
    override_open_bridge_ids: list[str] = Field(default_factory=list, max_length=1000)
    blocked_edge_ids: list[str] = Field(default_factory=list, max_length=1000)
    blocked_route_pattern_ids: list[str] = Field(default_factory=list, max_length=500)
    blocked_station_ids: list[str] = Field(default_factory=list, max_length=200)
    preset_id: str | None = None
    facility_type: FacilityQuery = "hospital"


class EvaluateRequest(_ScenarioRequestBase):
    well_lit_safe: bool = False
    step_free: bool = False
    mode: Literal["live", "prebaked"] = "live"
    limit_s: int = Field(default=3600, ge=60, le=14400)
    search_limit_s: int | None = Field(default=None, ge=60, le=28800)
    connect_limit_s: int | None = Field(default=None, ge=60, le=14400)


class KPIMetrics(BaseModel):
    pct_cut_off: float
    cut_off_people: float
    total_people: float
    baseline_mean_s: float
    reachable_only_mean_s: float
    fixed_cohort_delta_s: float
    median_time_s: float
    worst_ward_name: str
    worst_ward_cut_off_pct: float
    unreachable_facilities_count: int
    p90_base_s: float = 0.0
    p90_scenario_fixed_s: float = 0.0
    pct_all_three: float | None = None
    isolated_neighbourhoods_count: int = 0
    transit_only_cut_off_pct: float | None = None
    excess_time_p90_s: float | None = None
    person_minutes_lost: float | None = None
    share_delayed_gt_600s: float | None = None
    baseline_connected_pct: float | None = None
    base_pct_all_three: float | None = None
    all_three_loss_pp: float | None = None
    all_three_share_of_base_connected: float | None = None


class SensitivityPoint(BaseModel):
    threshold_min: int
    pct_cut_off: float
    cut_off_people: float


class HexEvalStatus(BaseModel):
    hex_id: str
    ward: str
    population: float
    cut_off: bool
    time_s: float | None
    delta_s: float | None
    nearest_facility_id: str | None = None
    nearest_facility_name: str | None = None


class UnreachableFacility(BaseModel):
    facility_id: str
    name: str
    type: FacilityType
    reason: str


class CrowdingCorridorItem(BaseModel):
    pattern_id: str
    route_name: str
    mode: Literal["bus", "metro", "shuttle"] = "bus"
    headway_min: float | None = None
    headway_source: str = "gtfs"
    vehicle_capacity: float = 60.0
    background_occupancy: float = 0.6
    base_ratio: float = 0.0
    scen_ratio: float = 0.0
    max_segment_ratio: float = 0.0
    p95_segment_ratio: float = 0.0
    delta_segment_load: float = 0.0
    crowding_flag: CrowdingLevel = "green"
    base_crowding_flag: CrowdingLevel = "green"
    calibration_status: CalibrationStatus = "uncalibrated"
    displaced_riders: float = 0.0
    busiest_edge_id: int | None = None
    coords: list[tuple[float, float]] = Field(default_factory=list)


class EvaluateResponse(BaseModel):
    city_id: str
    data_mode: DataMode
    is_synthetic: bool
    timing_ms: float
    assumptions_hash: str
    data_year: int
    scenario_label: str
    discharge_cusecs: int
    stage_m: float
    blocked_bridge_ids: list[str]
    blocked_edge_ids: list[str]
    blocked_route_pattern_ids: list[str] = Field(default_factory=list)
    blocked_station_ids: list[str] = Field(default_factory=list)
    preset_id: str | None = None
    search_limit_s: int | None = None
    connect_limit_s: int | None = None
    kpis: KPIMetrics
    cut_off_hexes: list[HexEvalStatus]
    all_hexes: list[HexEvalStatus]
    unreachable_facilities: list[UnreachableFacility]
    sensitivity_sweep: list[SensitivityPoint]
    underground_metro_closed: list[str] = Field(default_factory=list)
    crowded_corridors: list[CrowdingCorridorItem] = Field(default_factory=list)
    n_amber_routes: int = 0
    n_red_routes: int = 0
    baseline_red_share: float = 0.0
    calibration_status: CalibrationStatus = "uncalibrated"


class RecoverRequest(_ScenarioRequestBase):
    shuttle_k: int = Field(default=3, ge=0, le=12)
    mode: Literal["live", "prebaked"] = "live"
    search_limit_s: int | None = Field(default=None, ge=60, le=28800)
    connect_limit_s: int | None = Field(default=None, ge=60, le=14400)
    background_occupancy: float | None = Field(default=None, ge=0.0, le=1.0)
    capacity_aware: bool = False


class ShuttlePlacement(BaseModel):
    shuttle_id: str
    name: str
    corridor: str
    lon: float
    lat: float
    people_restored: float
    marginal_gain: float
    load_ratio: float
    crowding_flag: CrowdingLevel
    covered_hex_ids: list[str] = Field(max_length=5000)
    people_restored_capped: float = 0.0
    needs_rescue_access: bool = False
    route_coords: list[tuple[float, float]] = Field(default_factory=list, max_length=2000)
    redundant_hub: bool = False
    short_turn_detour_coords: list[tuple[float, float]] = Field(default_factory=list, max_length=2000)
    max_segment_ratio: float | None = None
    p95_segment_ratio: float | None = None


class PlanComparison(BaseModel):
    plan_id: Literal["A", "B", "C"]
    name: str
    description: str
    pct_cut_off: float
    people_restored: float
    mean_time_s: float
    crowding_max_ratio: float
    crowding_flag: CrowdingLevel
    shuttle_count: int
    shuttles: list[ShuttlePlacement]
    people_restored_capped: float = 0.0
    needs_rescue_hex_count: int = 0
    short_turn_extensions_count: int = 0
    short_turns_feasible_total: int = 0
    short_turns_applied_count: int = 0
    fleet_needed_patterns: int = 0
    fleet_needed_buses: int = 0
    fleet_needed_formula: str = ""
    people_restored_by_short_turns: float = 0.0
    people_restored_by_shuttles: float = 0.0
    background_occupancy: float | None = None
    max_segment_ratio: float | None = None
    p95_segment_ratio: float | None = None
    crowding_corridors: list[CrowdingCorridorItem] = Field(default_factory=list)


class RecoverResponse(BaseModel):
    city_id: str
    data_mode: DataMode
    is_synthetic: bool
    timing_ms: float
    assumptions_hash: str
    data_year: int
    shuttle_k: int
    plans: list[PlanComparison]
    selected_shuttles: list[ShuttlePlacement]
    crowding_flags: dict[str, CrowdingLevel]
    blocked_route_pattern_ids: list[str] = Field(default_factory=list)
    blocked_station_ids: list[str] = Field(default_factory=list)
    preset_id: str | None = None
    short_turns_feasible_total: int = 0
    short_turns_applied_count: int = 0
    fleet_needed_patterns: int = 0
    fleet_needed_buses: int = 0
    people_restored_by_short_turns: float = 0.0
    people_restored_by_shuttles: float = 0.0
    background_occupancy: float | None = None
    calibration_status: CalibrationStatus = "uncalibrated"
    crowded_corridors: list[CrowdingCorridorItem] = Field(default_factory=list)
    n_amber_routes: int = 0
    n_red_routes: int = 0
    baseline_red_share: float = 0.0
    short_turn_detour_coords: list[list[tuple[float, float]]] = Field(default_factory=list)
    capacity_aware: bool = False
    capacity_aware_note: str | None = None


class CriticalityItem(BaseModel):
    rank: int
    bridge_id: str
    name: str
    kind: Literal["river_bridge", "dry_flyover", "underpass", "arterial", "transit_pattern"]
    discharge_threshold: int
    cut_off_pct_if_closed: float
    people_affected: float
    mean_delta_s: float
    lon: float
    lat: float


class CriticalityResponse(BaseModel):
    city_id: str
    data_mode: DataMode
    is_synthetic: bool
    assumptions_hash: str
    data_year: int
    bridges: list[CriticalityItem]
    arterials: list[CriticalityItem] = Field(default_factory=list)
    transit_patterns: list[CriticalityItem] = Field(default_factory=list)
    kendall_tau_b: float | None = None


class AssumptionsResponse(BaseModel):
    city_id: str
    assumptions_hash: str
    data_year: int
    assumptions: dict[str, Any]


class PublishRequest(BaseModel):
    discharge_cusecs: int = Field(default=0, ge=0, le=200000)
    stage_m: float = Field(default=0.0, ge=0.0, le=25.0)
    blocked_bridge_ids: list[str] = Field(default_factory=list, max_length=1000)
    override_open_bridge_ids: list[str] = Field(default_factory=list, max_length=1000)
    blocked_edge_ids: list[str] = Field(default_factory=list, max_length=1000)
    blocked_route_pattern_ids: list[str] = Field(default_factory=list, max_length=500)
    blocked_station_ids: list[str] = Field(default_factory=list, max_length=200)
    preset_id: str | None = None
    approved_shuttles: list[ShuttlePlacement] = Field(default_factory=list, max_length=50)
    advisory_note: str = Field(default="", max_length=400)
    cut_off_hex_ids: list[str] = Field(default_factory=list, max_length=5000)
    cut_off_wards: list[str] = Field(default_factory=list, max_length=500)


class PublishResponse(BaseModel):
    city_id: str
    published_at: str
    assumptions_hash: str
    closure_count: int
    shuttle_count: int
    advisory_note: str


class CitizenClosuresResponse(BaseModel):
    city_id: str
    published_at: str | None
    has_published_alert: bool
    advisory_note: str
    schedule_label: str
    data_mode: DataMode
    is_synthetic: bool
    data_year: int
    assumptions_hash: str
    closed_bridge_ids: list[str]
    override_open_bridge_ids: list[str] = Field(default_factory=list)
    closed_edge_ids: list[str]
    blocked_route_pattern_ids: list[str] = Field(default_factory=list)
    blocked_station_ids: list[str] = Field(default_factory=list)
    preset_id: str | None = None
    discharge_cusecs: int
    stage_m: float
    approved_shuttles: list[ShuttlePlacement]
    open_facilities: list[FacilityItem]
    underground_metro_closed: list[str] = Field(default_factory=list)
    crowding_by_pattern: dict[str, CrowdingLevel] = Field(default_factory=dict)
    cut_off_hex_ids: list[str] = Field(default_factory=list)
    cut_off_wards: list[str] = Field(default_factory=list)
    emergency_number: str = "112"


class TransitStationItem(BaseModel):
    id: str
    name: str
    lon: float
    lat: float
    underground: bool = False


class TransitBusPatternItem(BaseModel):
    route_pattern_id: str
    label: str
    edge_count: int
    coords: list[tuple[float, float]] = Field(default_factory=list)


class TransitResponse(BaseModel):
    city_id: str
    data_mode: DataMode
    is_synthetic: bool
    metro_stations: list[TransitStationItem] = Field(default_factory=list)
    bus_patterns: list[TransitBusPatternItem] = Field(default_factory=list)


class CitizenReportItem(BaseModel):
    id: str
    city_id: str
    sender_hash: str
    source: str = "httpsms"
    lat: float
    lon: float
    profile: str
    kind: Literal["assist", "blocked", "crowded", "dark", "safe", "transport", "emergency"]
    note: str = ""
    status: Literal["open", "acknowledged", "dismissed"] = "open"
    received_at: str
    resolved_at: str | None = None


class CitizenHelpRequest(BaseModel):
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    profile: str = Field(default="fastest", max_length=32)
    kind: Literal["safe", "transport", "emergency"]
    note: str = Field(default="", max_length=120)
    device_id: str = Field(default="anon", max_length=64)


class CitizenReportsResponse(BaseModel):
    city_id: str
    count: int
    open_count: int
    total_count: int | None = None
    offset: int = 0
    limit: int = 50
    has_more: bool = False
    reports: list[CitizenReportItem] = Field(default_factory=list)


class ResolveReportRequest(BaseModel):
    status: Literal["open", "acknowledged", "dismissed"]


PlaceKind = Literal["facility", "bridge", "metro", "ward", "place"]
TravelMode = Literal["walk_transit", "vehicle"]
RouteProfileKind = Literal[
    "fastest",
    "woman",
    "senior",
    "pregnant",
    "child",
    "wheelchair",
    "step_free",
    "safety_proxy",
]
RedZoneTrigger = Literal[
    "dest_red_zone",
    "dest_closed_or_flooded",
    "path_enters_red_zone",
]
CitizenPointRouteStatus = Literal[
    "ok",
    "confirm_red_zone",
    "partial",
    "unreachable",
]


class RouteLeg(BaseModel):
    mode: Literal["walk", "vehicle", "bus", "metro", "transfer"]
    timeS: float
    edgeCount: int
    routePatternId: int | None = None
    routeLabel: str | None = None
    slopeUnknownEdges: int = 0
    stepsCount: int = 0
    crowding: CrowdingLevel | None = None
    coords: list[tuple[float, float]] | None = None


class PlaceSearchResult(BaseModel):
    id: str
    name: str
    subtitle: str
    kind: PlaceKind
    lat: float
    lon: float
    source: Literal["local", "osm"]
    in_red_zone: bool = False
    is_closed_or_flooded: bool = False
    status_reason: str | None = None
    ward: str | None = None


class PlaceSearchResponse(BaseModel):
    city_id: str
    query: str
    external_status: Literal["ok", "skipped", "unavailable", "rate_limited"]
    results: list[PlaceSearchResult] = Field(default_factory=list)


class CitizenPointRouteRequest(BaseModel):
    origin_lat: float = Field(ge=-90.0, le=90.0, allow_inf_nan=False)
    origin_lon: float = Field(ge=-180.0, le=180.0, allow_inf_nan=False)
    dest_lat: float = Field(ge=-90.0, le=90.0, allow_inf_nan=False)
    dest_lon: float = Field(ge=-180.0, le=180.0, allow_inf_nan=False)
    profile: RouteProfileKind = "fastest"
    travel_mode: TravelMode = "walk_transit"
    local_closed_way_ids: list[int] = Field(default_factory=list, max_length=200)
    local_crowded_way_ids: list[int] = Field(default_factory=list, max_length=200)
    local_dark_way_ids: list[int] = Field(default_factory=list, max_length=200)
    allow_red_zone: bool = False


class RedZoneContext(BaseModel):
    trigger: RedZoneTrigger
    ward: str | None = None
    hex_id: str | None = None
    stage_m: float = 0.0
    discharge_cusecs: int = 0
    closed_bridge_count: int = 0
    metro_closed: list[str] = Field(default_factory=list)
    bus_routes_suspended: int = 0
    status_reason: str | None = None
    is_dest_flooded_or_isolated: bool = False


class CitizenPointRouteResponse(BaseModel):
    status: CitizenPointRouteStatus
    found: bool
    requires_confirmation: bool = False
    reached_destination: bool = False
    travel_mode: TravelMode
    profile: RouteProfileKind
    time_s: float | None = None
    distance_m: float | None = None
    origin_snap_m: float | None = None
    dest_snap_m: float | None = None
    path: list[tuple[float, float]] = Field(default_factory=list)
    legs: list[RouteLeg] = Field(default_factory=list)
    closest_reachable_point: tuple[float, float] | None = None
    shortfall_m: float | None = None
    steps_avoided: int = 0
    slope_unknown_edges: int = 0
    origin_in_red_zone: bool = False
    dest_in_red_zone: bool = False
    path_crosses_red_zone: bool = False
    crossed_red_wards: list[str] = Field(default_factory=list)
    red_zone_context: RedZoneContext | None = None
    reason: str | None = None
    published_at: str | None = None
    stage_m: float = 0.0
    discharge_cusecs: int = 0
    closed_bridge_count: int = 0
    override_open_count: int = 0
    assumptions_hash: str = ""
    privacy_note: str
