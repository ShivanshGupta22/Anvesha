/**
 * Canonical shared TypeScript contract for Anvexa (SC1 v2).
 *
 * Source of truth alignment:
 * - Existing fields mirror `src/anvexa/api/schemas.py` and `frontend/src/types.ts` 100%.
 * - Additive v2 fields (all optional until their owning Track lands) are grouped by Track:
 *   Track 0 (Correctness & Metrics), Track 1 (Scenario Parity & Uncertainty),
 *   Track 2 (Recovery: Short-Turns & Fleet), Track 3 (Crowding & Calibration),
 *   Track 4 (Citizen Routing Profiles & Slope Provenance).
 *
 * Zero external imports so this module compiles standalone under `tsc --strict`
 * and can be imported directly by both the Admin and Citizen frontends.
 */

// ---------------------------------------------------------------------------
// Core literals & primitive aliases
// ---------------------------------------------------------------------------

export type DataMode = 'live' | 'prebaked' | 'toy'
export type FacilityType = 'hospital' | 'school' | 'market' | 'shelter'
export type FacilityQuery = FacilityType | 'all'
export type CrowdingLevel = 'green' | 'amber' | 'red'
export type TravelMode = 'walk_transit' | 'vehicle'
export type AssumptionSource = 'assumption' | 'agency' | 'literature' | 'unsourced'

/** Track 3: whether crowding ratios are calibrated against observed ridership counts. */
export type CalibrationStatus = 'calibrated' | 'uncalibrated'

/** Track 3: provenance of transit headway values used in crowding estimates. */
export type HeadwaySource =
  | 'gtfs'
  | 'gtfs_schedule'
  | 'agency'
  | 'default_assumed'
  | 'unknown'
  | (string & {})

/** Track 4: citizen routing profile selector (standard + rider icons + legacy aliases). */
export type RouteProfileKind =
  | 'fastest'
  | 'woman'
  | 'senior'
  | 'pregnant'
  | 'child'
  | 'wheelchair'
  | 'step_free'
  | 'safety_proxy'

/** Track 4: provenance of slope/incline values on route edges or legs. */
export type SlopeSource = 'osm_incline' | 'dem' | 'unknown'

/** [lon, lat] in CRS84 / WGS84 degrees. */
export type LonLat = [number, number]

// ---------------------------------------------------------------------------
// Self-contained structural GeoJSON types (RFC 7946 subset; @types/geojson compatible)
// ---------------------------------------------------------------------------

export type GeoJsonPosition = number[]

export type GeoJsonGeometry =
  | { type: 'Point'; coordinates: GeoJsonPosition }
  | { type: 'MultiPoint'; coordinates: GeoJsonPosition[] }
  | { type: 'LineString'; coordinates: GeoJsonPosition[] }
  | { type: 'MultiLineString'; coordinates: GeoJsonPosition[][] }
  | { type: 'Polygon'; coordinates: GeoJsonPosition[][] }
  | { type: 'MultiPolygon'; coordinates: GeoJsonPosition[][][] }
  | { type: 'GeometryCollection'; geometries: GeoJsonGeometry[] }

export interface GeoJsonFeature<
  G extends GeoJsonGeometry | null = GeoJsonGeometry | null,
  P = Record<string, unknown> | null,
> {
  type: 'Feature'
  id?: string | number
  geometry: G
  properties: P
}

export interface GeoJsonFeatureCollection<
  G extends GeoJsonGeometry | null = GeoJsonGeometry | null,
  P = Record<string, unknown> | null,
> {
  type: 'FeatureCollection'
  features: GeoJsonFeature<G, P>[]
}

export type GeoJsonObject =
  | GeoJsonGeometry
  | GeoJsonFeature
  | GeoJsonFeatureCollection

// ---------------------------------------------------------------------------
// Assumptions & city base metadata
// ---------------------------------------------------------------------------

export interface SourcedAssumption<T = number | boolean | string | null> {
  value: T
  source: AssumptionSource
  note: string
}

export type AssumptionsMap = Record<
  string,
  SourcedAssumption<unknown> | Record<string, number | string>
>

export interface CitySummary {
  id: string
  name: string
  bbox: [number, number, number, number]
  center: LonLat
  population_source: string
  population_year: number
  showcase_event: string
  data_mode: DataMode
  is_synthetic: boolean
}

export interface BridgeItem {
  id: string
  name: string
  kind: 'river_bridge' | 'dry_flyover' | 'underpass' | 'arterial'
  lon: number
  lat: number
  discharge_threshold: number
  baseline_cut_off_pct: number
  coordinates: LonLat[]
  /** Track 0: true when DEM/HAND estimate is unreliable (e.g. contour canal / 30 m DSM noise). */
  hand_unreliable?: boolean
}

export interface FacilityItem {
  id: string
  name: string
  type: FacilityType
  lon: number
  lat: number
  open: boolean
  crowding_ratio: number
  crowding_level: CrowdingLevel
  well_lit_access: boolean
  step_free_access: boolean
}

export interface HexZone {
  hex_id: string
  ward: string
  population: number
  center: LonLat
  polygon: LonLat[]
  side: 'north' | 'south'
  elevation_rank: number
}

export interface TagCoverage {
  tag_fraction?: {
    lit?: number
    wheelchair?: number
    surface?: number
    [key: string]: number | undefined
  }
  [key: string]: unknown
}

export interface FloodLadderStep {
  discharge_cusecs: number
  stage_m?: number
  locality: string
}

export interface BaseResponse {
  city: CitySummary
  data_mode: DataMode
  is_synthetic: boolean
  data_year: number
  assumptions_hash: string
  assumptions: AssumptionsMap
  schedule_label: string
  sms_gateway_number?: string | null
  river_line: LonLat[]
  bridges: BridgeItem[]
  facilities: FacilityItem[]
  hexes: HexZone[]
  tag_coverage?: TagCoverage
  flood_ladder?: FloodLadderStep[]
  rivers_geojson?: GeoJsonObject | null
  underground_metro_closed?: string[]
}

export interface BasemapResponse {
  wards?: GeoJsonFeatureCollection
}

// ---------------------------------------------------------------------------
// Scenario request types (matching src/anvexa/api/schemas.py)
// ---------------------------------------------------------------------------

/** Track 1: road segment degraded by speed factor / flood depth rather than fully closed. */
export interface DegradedRoadItem {
  id?: string
  way_id?: number
  edge_id?: string
  bridge_id?: string
  speed_factor: number
  depth_m?: number | null
  note?: string
}

export interface ScenarioRequestBase {
  discharge_cusecs?: number | null
  stage_m?: number | null
  blocked_bridge_ids?: string[]
  override_open_bridge_ids?: string[]
  blocked_edge_ids?: string[]
  facility_type?: FacilityQuery
  /** Track 1: transit route pattern IDs closed in this scenario. */
  blocked_route_pattern_ids?: string[]
  /** Track 1: transit stop/station IDs closed in this scenario. */
  blocked_station_ids?: string[]
  /** Track 1: named scenario preset identifier (if derived from a preset). */
  preset_id?: string | null
  /** Track 1: partial road speed degradations applied alongside hard closures. */
  degraded_roads?: DegradedRoadItem[]
}

export interface EvaluateRequest extends ScenarioRequestBase {
  well_lit_safe?: boolean
  step_free?: boolean
  mode?: 'live' | 'prebaked'
  limit_s?: number
  /** Track 0: graph search horizon limit in seconds (default from assumptions: 7200). */
  search_limit_s?: number
  /** Track 0: connectivity cutoff threshold in seconds for the queried facility type. */
  connect_limit_s?: number
}

export interface RecoverRequest extends ScenarioRequestBase {
  shuttle_k?: number
  mode?: 'live' | 'prebaked'
  /** Track 0: graph search horizon limit in seconds. */
  search_limit_s?: number
  /** Track 0: connectivity cutoff threshold in seconds. */
  connect_limit_s?: number
  /** Track 3: baseline ambient occupancy fraction (0..1) on surviving transit. */
  background_occupancy?: number
  /** Track 2/3: opt-in capacity-aware heuristic recovery mode (forces live solve). */
  capacity_aware?: boolean
}

export interface PublishRequest {
  discharge_cusecs?: number
  stage_m?: number
  blocked_bridge_ids?: string[]
  override_open_bridge_ids?: string[]
  blocked_edge_ids?: string[]
  /** Track 1: transit route pattern IDs included in published alert. */
  blocked_route_pattern_ids?: string[]
  /** Track 1: transit stop/station IDs included in published alert. */
  blocked_station_ids?: string[]
  /** Track 1: named scenario preset identifier published to citizens. */
  preset_id?: string | null
  /** Track 1: degraded roads included in published alert. */
  degraded_roads?: DegradedRoadItem[]
  approved_shuttles?: ShuttlePlacement[]
  advisory_note?: string
  cut_off_hex_ids?: string[]
  cut_off_wards?: string[]
}

export interface AssumptionsUpdateRequest {
  assumptions: Record<string, unknown>
}

// ---------------------------------------------------------------------------
// Evaluate response & KPI metrics
// ---------------------------------------------------------------------------

export interface KPIMetrics {
  pct_cut_off: number
  cut_off_people: number
  total_people: number
  baseline_mean_s: number
  reachable_only_mean_s: number
  fixed_cohort_delta_s: number
  median_time_s: number
  worst_ward_name: string
  worst_ward_cut_off_pct: number
  unreachable_facilities_count: number
  p90_base_s?: number
  p90_scenario_fixed_s?: number
  pct_all_three?: number | null
  isolated_neighbourhoods_count?: number
  transit_only_cut_off_pct?: number | null
  /** Track 0: p90 excess travel time delta (s) across fixed cohort. */
  excess_time_p90_s?: number | null
  /** Track 0: aggregate person-minutes lost relative to baseline. */
  person_minutes_lost?: number | null
  /** Track 0: fraction (or %) of baseline-connected population delayed > 600 s. */
  share_delayed_gt_600s?: number | null
  /** Track 0: percentage of population connected in baseline scenario. */
  baseline_connected_pct?: number | null
  /** Track 0: baseline percentage of population connected to all three essential services. */
  base_pct_all_three?: number | null
  /** Track 0: percentage-point loss in access to all three essential services. */
  all_three_loss_pp?: number | null
  /** Track 0: share of baseline all-three-connected population retaining all-three access. */
  all_three_share_of_base_connected?: number | null
}

export interface SensitivityPoint {
  threshold_min: number
  pct_cut_off: number
  cut_off_people: number
}

export interface HexEvalStatus {
  hex_id: string
  ward: string
  population: number
  cut_off: boolean
  time_s: number | null
  delta_s: number | null
  nearest_facility_id: string | null
  nearest_facility_name: string | null
}

export interface UnreachableFacility {
  facility_id: string
  name: string
  type: FacilityType
  reason: string
}

export interface EvaluateResponse {
  city_id: string
  data_mode: DataMode
  is_synthetic: boolean
  timing_ms: number
  assumptions_hash: string
  data_year: number
  scenario_label: string
  discharge_cusecs: number
  stage_m: number
  blocked_bridge_ids: string[]
  blocked_edge_ids: string[]
  /** Track 1: transit route pattern IDs closed in this evaluation. */
  blocked_route_pattern_ids?: string[]
  /** Track 1: transit stop/station IDs closed in this evaluation. */
  blocked_station_ids?: string[]
  /** Track 1: preset ID if evaluation matches a preset scenario. */
  preset_id?: string | null
  /** Track 1: degraded roads applied in this evaluation. */
  degraded_roads?: DegradedRoadItem[]
  /** Track 0: graph search horizon limit used (s). */
  search_limit_s?: number
  /** Track 0: connectivity cutoff threshold used (s). */
  connect_limit_s?: number
  /** Track 3: calibration status for crowding indicators in this response. */
  calibration_status?: CalibrationStatus
  kpis: KPIMetrics
  cut_off_hexes: HexEvalStatus[]
  all_hexes: HexEvalStatus[]
  unreachable_facilities: UnreachableFacility[]
  sensitivity_sweep: SensitivityPoint[]
  underground_metro_closed?: string[]
  /** Track 3: overcrowded surviving corridors sorted by severity. */
  crowded_corridors?: CrowdingCorridorItem[]
  /** Track 3: count of amber-flagged surviving routes. */
  n_amber_routes?: number
  /** Track 3: count of red-flagged surviving routes. */
  n_red_routes?: number
  /** Track 3: share of routes red-flagged at baseline. */
  baseline_red_share?: number
}

// ---------------------------------------------------------------------------
// Recovery, short-turns & crowding corridors (Tracks 2 & 3)
// ---------------------------------------------------------------------------

/** Track 3: corridor-level transit crowding diagnostic item. */
export interface CrowdingCorridorItem {
  pattern_id: string
  route_name: string
  mode?: 'bus' | 'metro' | 'shuttle' | (string & {})
  headway_min?: number | null
  headway_source?: HeadwaySource
  vehicle_capacity?: number
  background_occupancy?: number
  base_ratio?: number
  scen_ratio?: number
  max_segment_ratio: number
  p95_segment_ratio: number
  delta_segment_load?: number
  crowding_flag: CrowdingLevel
  base_crowding_flag?: CrowdingLevel
  calibration_status: CalibrationStatus
  displaced_riders?: number
  busiest_edge_id?: number | null
  peak_segment_index?: number
  coords?: LonLat[]
}

export interface ShuttlePlacement {
  shuttle_id: string
  name: string
  corridor: string
  lon: number
  lat: number
  people_restored: number
  marginal_gain: number
  load_ratio: number
  crowding_flag: CrowdingLevel
  covered_hex_ids: string[]
  people_restored_capped?: number
  needs_rescue_access?: boolean
  route_coords?: LonLat[]
  /** Track 2: true when this shuttle hub duplicates coverage of an earlier/better hub. */
  redundant_hub?: boolean
  /** Track 2: polyline coordinates for a short-turn detour extension (if applicable). */
  short_turn_detour_coords?: LonLat[]
  /** Track 3: maximum segment load/capacity ratio along this shuttle corridor. */
  max_segment_ratio?: number
  /** Track 3: p95 segment load/capacity ratio along this shuttle corridor. */
  p95_segment_ratio?: number
}

export interface PlanComparison {
  plan_id: 'A' | 'B' | 'C'
  name: string
  description: string
  pct_cut_off: number
  people_restored: number
  mean_time_s: number
  crowding_max_ratio: number
  crowding_flag: CrowdingLevel
  shuttle_count: number
  shuttles: ShuttlePlacement[]
  people_restored_capped?: number
  needs_rescue_hex_count?: number
  short_turn_extensions_count?: number
  /** Track 2: total feasible short-turn candidates identified before capping/selection. */
  short_turns_feasible_total?: number
  /** Track 2: number of short-turns actually applied in this plan. */
  short_turns_applied_count?: number
  /** Track 2: number of distinct route patterns requiring fleet assignment. */
  fleet_needed_patterns?: number
  /** Track 2: total buses/vehicles required across short-turns and shuttles. */
  fleet_needed_buses?: number
  /** Track 2: human-readable formula explaining fleet_needed_buses. */
  fleet_needed_formula?: string
  /** Track 2: population restored specifically by transit short-turns. */
  people_restored_by_short_turns?: number
  /** Track 2: population restored specifically by emergency shuttles. */
  people_restored_by_shuttles?: number
  /** Track 3: baseline ambient occupancy fraction assumed in this plan. */
  background_occupancy?: number
  /** Track 3: maximum segment crowding ratio across corridors in this plan. */
  max_segment_ratio?: number
  /** Track 3: p95 segment crowding ratio across corridors in this plan. */
  p95_segment_ratio?: number
  /** Track 3: per-corridor crowding breakdown for this plan. */
  crowding_corridors?: CrowdingCorridorItem[]
}

export interface RecoverResponse {
  city_id: string
  data_mode: DataMode
  is_synthetic: boolean
  timing_ms: number
  assumptions_hash: string
  data_year: number
  shuttle_k: number
  plans: PlanComparison[]
  selected_shuttles: ShuttlePlacement[]
  crowding_flags: Record<string, CrowdingLevel>
  /** Track 1: transit route pattern IDs closed in this recovery solve. */
  blocked_route_pattern_ids?: string[]
  /** Track 1: transit stop/station IDs closed in this recovery solve. */
  blocked_station_ids?: string[]
  /** Track 1: preset ID if recovery matches a preset scenario. */
  preset_id?: string | null
  /** Track 1: degraded roads applied in this recovery solve. */
  degraded_roads?: DegradedRoadItem[]
  /** Track 2: total feasible short-turn candidates across the network. */
  short_turns_feasible_total?: number
  /** Track 2: number of short-turns actually applied in Plan C. */
  short_turns_applied_count?: number
  /** Track 2: number of distinct route patterns requiring fleet assignment. */
  fleet_needed_patterns?: number
  /** Track 2: total buses/vehicles required across short-turns and shuttles. */
  fleet_needed_buses?: number
  /** Track 2: population restored specifically by transit short-turns. */
  people_restored_by_short_turns?: number
  /** Track 2: population restored specifically by emergency shuttles. */
  people_restored_by_shuttles?: number
  /** Track 3: ambient occupancy fraction used for crowding ratios. */
  background_occupancy?: number | null
  /** Track 3: headway data provenance used for capacity calculation. */
  headway_source?: HeadwaySource
  /** Track 3: whether crowding outputs are calibrated to observed ridership. */
  calibration_status?: CalibrationStatus
  /** Track 3: corridor-level crowding diagnostics (canonical API field name). */
  crowded_corridors?: CrowdingCorridorItem[]
  /** Track 3: legacy alias kept optional for backwards compatibility. */
  crowding_corridors?: CrowdingCorridorItem[]
  /** Track 3: count of amber-flagged surviving routes. */
  n_amber_routes?: number
  /** Track 3: count of red-flagged surviving routes. */
  n_red_routes?: number
  /** Track 3: share of routes red-flagged at baseline. */
  baseline_red_share?: number
  /** Track 2: road-following polylines for applied short-turn detours. */
  short_turn_detour_coords?: LonLat[][]
  /** Track 2/3: whether capacity-aware heuristic recovery was enabled. */
  capacity_aware?: boolean
  /** Track 2/3: explanation note when capacity-aware heuristic is enabled. */
  capacity_aware_note?: string | null
}

// ---------------------------------------------------------------------------
// Criticality & uncertainty (Track 1)
// ---------------------------------------------------------------------------

export interface CriticalityItem {
  rank: number
  bridge_id: string
  /** Legacy/optional alias fields preserved from `frontend/src/types.ts`. */
  edge_id?: string
  pattern_id?: string
  id?: string
  name: string
  label?: string
  route_name?: string
  kind: 'river_bridge' | 'dry_flyover' | 'underpass' | 'arterial' | 'transit_pattern'
  discharge_threshold: number
  cut_off_pct_if_closed: number
  cut_off_pct?: number
  people_affected: number
  mean_delta_s: number
  lon: number
  lat: number
  /** Track 0: true when DEM/HAND estimate for this asset is unreliable. */
  hand_unreliable?: boolean
  /** Track 1: Monte Carlo probability that closure cuts off >= 10,000 people. */
  p_cutoff_ge_10000?: number | null
}

export interface CriticalityResponse {
  city_id: string
  data_mode: DataMode
  is_synthetic: boolean
  assumptions_hash: string
  data_year: number
  bridges: CriticalityItem[]
  arterials?: CriticalityItem[]
  transit_patterns?: CriticalityItem[]
  /** Track 1: rank-correlation stability (Kendall's tau-b) across uncertainty samples. */
  kendall_tau_b?: number | null
}

// ---------------------------------------------------------------------------
// Assumptions, publish & citizen closures
// ---------------------------------------------------------------------------

export interface AssumptionsResponse {
  city_id: string
  assumptions_hash: string
  data_year: number
  assumptions: AssumptionsMap
}

export interface PublishResponse {
  city_id: string
  published_at: string
  assumptions_hash: string
  closure_count: number
  shuttle_count: number
  advisory_note: string
}

export interface CitizenClosuresResponse {
  city_id: string
  published_at: string | null
  has_published_alert: boolean
  advisory_note: string
  schedule_label: string
  data_mode: DataMode
  is_synthetic: boolean
  data_year: number
  assumptions_hash: string
  closed_bridge_ids: string[]
  override_open_bridge_ids?: string[]
  closed_edge_ids: string[]
  /** Track 1: transit route pattern IDs closed in published alert. */
  blocked_route_pattern_ids?: string[]
  /** Track 1: transit stop/station IDs closed in published alert. */
  blocked_station_ids?: string[]
  /** Track 1: preset ID of the published alert (if applicable). */
  preset_id?: string | null
  /** Track 1: degraded roads in the published alert. */
  degraded_roads?: DegradedRoadItem[]
  discharge_cusecs: number
  stage_m: number
  approved_shuttles: ShuttlePlacement[]
  open_facilities: FacilityItem[]
  underground_metro_closed?: string[]
  /** Track 3: published crowding flag per transit route pattern ID. */
  crowding_by_pattern?: Record<string, CrowdingLevel>
  cut_off_hex_ids?: string[]
  cut_off_wards?: string[]
  emergency_number: string
}

// ---------------------------------------------------------------------------
// Transit inventory (Admin map click-pickers)
// ---------------------------------------------------------------------------

export interface TransitStationItem {
  id: string
  name: string
  lon: number
  lat: number
  underground: boolean
}

export interface TransitBusPatternItem {
  route_pattern_id: string
  label: string
  edge_count: number
  coords: LonLat[]
}

export interface TransitResponse {
  city_id: string
  data_mode: DataMode
  is_synthetic: boolean
  metro_stations: TransitStationItem[]
  bus_patterns: TransitBusPatternItem[]
}

// ---------------------------------------------------------------------------
// Offline Worker pack summary & Citizen routing (Track 4)
// ---------------------------------------------------------------------------

export interface WorkerPackInfo {
  cityId: string
  version: string
  schemaVersion: string
  hasSlope?: boolean
  hasVehicle?: boolean
  hasRouteMeta?: boolean
  shaVerified?: boolean
  nodes: number
  edges: number
  facilities: number
  totalMb: number | string
  source?: string
  updated?: boolean
  upToDate?: boolean
  updateFailed?: boolean
  warning?: string
}

/** Track 4: collapsed leg emitted by `frontend/public/worker_router.js`. */
export interface RouteLeg {
  mode: 'walk' | 'vehicle' | 'bus' | 'metro' | 'transfer'
  timeS: number
  edgeCount: number
  routePatternId: number | null
  routeLabel: string | null
  slopeUnknownEdges: number
  stepsCount: number
  crowding?: CrowdingLevel
  coords?: LonLat[]
}

export interface CitizenRouteResult {
  found: boolean
  travel_mode?: TravelMode
  time_s?: number | null
  timeS?: number | null
  facility?: {
    id?: string
    name: string
    type?: FacilityType
    lon: number
    lat: number
  }
  path?: LonLat[]
  nodePath?: number[]
  reason?: string
  /** Track 4: routing profile used to compute this route. */
  profile?: RouteProfileKind
  /** Track 4: ordered route legs emitted by `worker_router.js`. */
  legs?: RouteLeg[]
  slopeUnknownEdges?: number
  stepsAvoided?: number
  mainRoadShare?: number | null
  privacyNote?: string
  /** Track 4: provenance of slope data used for step-free checks. */
  slope_source?: SlopeSource
  distance_m?: number
  max_slope_pct?: number | null
  unlit_fraction?: number | null
  transfer_count?: number
  warnings?: string[]
}

// ---------------------------------------------------------------------------
// UI shared state helpers
// ---------------------------------------------------------------------------

export interface FocusTarget {
  lon: number
  lat: number
  zoom?: number
  ts: number
}

export interface LayerVisibility {
  streets: boolean
  wards: boolean
  hexes: boolean
  facilities: boolean
}

// ---------------------------------------------------------------------------
// Citizen place search & custom point-to-point routing
// ---------------------------------------------------------------------------

export type PlaceKind = 'facility' | 'bridge' | 'metro' | 'ward' | 'place'

export interface PlaceSearchResult {
  id: string
  name: string
  subtitle: string
  kind: PlaceKind
  lat: number
  lon: number
  source: 'local' | 'osm'
  in_red_zone: boolean
  is_closed_or_flooded: boolean
  status_reason: string | null
  ward: string | null
}

export interface PlaceSearchResponse {
  city_id: string
  query: string
  external_status: 'ok' | 'skipped' | 'unavailable' | 'rate_limited'
  results: PlaceSearchResult[]
}

export interface CitizenPointRouteRequest {
  origin_lat: number
  origin_lon: number
  dest_lat: number
  dest_lon: number
  profile?: RouteProfileKind
  travel_mode?: TravelMode
  local_closed_way_ids?: number[]
  local_crowded_way_ids?: number[]
  local_dark_way_ids?: number[]
  allow_red_zone?: boolean
}

export type RedZoneTrigger =
  | 'dest_red_zone'
  | 'dest_closed_or_flooded'
  | 'path_enters_red_zone'

export interface RedZoneContext {
  trigger: RedZoneTrigger
  ward: string | null
  hex_id: string | null
  stage_m: number
  discharge_cusecs: number
  closed_bridge_count: number
  metro_closed: string[]
  bus_routes_suspended: number
  status_reason: string | null
  is_dest_flooded_or_isolated: boolean
}

export type CitizenPointRouteStatus =
  | 'ok'
  | 'confirm_red_zone'
  | 'partial'
  | 'unreachable'

export interface CitizenPointRouteResponse {
  status: CitizenPointRouteStatus
  found: boolean
  requires_confirmation: boolean
  reached_destination: boolean
  travel_mode: TravelMode
  profile: RouteProfileKind
  time_s: number | null
  distance_m: number | null
  origin_snap_m: number | null
  dest_snap_m: number | null
  path: LonLat[]
  legs: RouteLeg[]
  closest_reachable_point: LonLat | null
  shortfall_m: number | null
  steps_avoided: number
  slope_unknown_edges: number
  origin_in_red_zone: boolean
  dest_in_red_zone: boolean
  path_crosses_red_zone: boolean
  crossed_red_wards: string[]
  red_zone_context: RedZoneContext | null
  reason: string | null
  published_at: string | null
  stage_m: number
  discharge_cusecs: number
  closed_bridge_count: number
  override_open_count: number
  assumptions_hash: string
  privacy_note: string
}
