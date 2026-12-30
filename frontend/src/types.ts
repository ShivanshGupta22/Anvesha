/**
 * Frontend SC1 v2 types aligned directly with `contracts/types.ts` and
 * `src/anvexa/api/schemas.py`.
 *
 * Canonical types are re-exported from `../../contracts/types` so drift is
 * caught at compile time; frontend-only preset/extras types live below.
 */

export type {
  AssumptionSource,
  AssumptionsMap,
  AssumptionsResponse,
  AssumptionsUpdateRequest,
  BaseResponse,
  BasemapResponse,
  BridgeItem,
  CalibrationStatus,
  CitizenClosuresResponse,
  CitizenPointRouteRequest,
  CitizenPointRouteResponse,
  CitizenPointRouteStatus,
  CitizenRouteResult,
  CitySummary,
  CriticalityItem,
  CriticalityResponse,
  CrowdingCorridorItem,
  CrowdingLevel,
  DataMode,
  DegradedRoadItem,
  EvaluateRequest,
  EvaluateResponse,
  FacilityItem,
  FacilityQuery,
  FacilityType,
  FloodLadderStep,
  FocusTarget,
  GeoJsonFeature,
  GeoJsonFeatureCollection,
  GeoJsonGeometry,
  GeoJsonObject,
  GeoJsonPosition,
  HeadwaySource,
  HexEvalStatus,
  HexZone,
  KPIMetrics,
  LayerVisibility,
  LonLat,
  PlaceKind,
  PlaceSearchResponse,
  PlaceSearchResult,
  PlanComparison,
  PublishRequest,
  PublishResponse,
  RecoverRequest,
  RecoverResponse,
  RedZoneContext,
  RedZoneTrigger,
  RouteLeg,
  RouteProfileKind,
  ScenarioRequestBase,
  SensitivityPoint,
  ShuttlePlacement,
  SlopeSource,
  SourcedAssumption,
  TagCoverage,
  TransitBusPatternItem,
  TransitResponse,
  TransitStationItem,
  TravelMode,
  UnreachableFacility,
  WorkerPackInfo,
} from '../../contracts/types'

/** Named scenario presets served by `GET /api/city/{id}/presets`. */
export type AdminPresetId =
  | 'flood_40k'
  | 'critical_bridges'
  | 'metro_outage'
  | 'combined_hub_bridge'
  | (string & {})

export interface PresetIndexItem {
  id: AdminPresetId
  label: string
  description: string
  file: string
  discharge_cusecs: number
  stage_m: number
  blocked_bridge_ids: string[]
  blocked_station_ids: string[]
  blocked_route_pattern_ids: string[]
  facility_type: string
  shuttle_k: number
  recovery_ks?: number[]
  limit_s?: number
  pct_cut_off?: number
  cut_off_people?: number
  pct_all_three?: number | null
  closed_crossings?: number
  short_turns_feasible_total?: number
  short_turns_applied_count?: number
  calibration_status?: 'calibrated' | 'uncalibrated'
  bake_ms?: number
}

export interface PresetsResponse {
  city_id: string
  scope?: string
  data_mode?: string
  is_synthetic?: boolean
  assumptions_hash?: string
  snapshot_manifest_hash?: string
  data_year?: number
  recovery_ks?: number[]
  total_bake_s?: number
  criticality_file?: string
  presets: PresetIndexItem[]
}

/** Resilience analytics served by `GET /api/city/{id}/criticality/extras`. */
export interface KendallTauSummary {
  tau: number
  p: number
  ci_95_low: number
  ci_95_high: number
  n_bridges: number
  n_boot?: number
  n_boot_valid?: number
  seed?: number
  degenerate?: boolean
  n_unique_x?: number
  n_unique_y?: number
  note?: string
}

export interface RobustNetworkSummary {
  n_river_bridges: number
  n_nonzero_cutoff_bridges: number
  n_nonzero_delay_bridges: number
  n_nonzero_betweenness_bridges?: number
  max_single_bridge_id?: string
  max_single_bridge_name?: string
  max_single_bridge_cutoff_people?: number
  max_single_bridge_pct_cutoff?: number
  max_pair_id?: string
  max_pair_cutoff_people?: number
  max_pair_pct_cutoff?: number
  mc_n_samples?: number
  mc_mean_cutoff_people?: number
  mc_max_cutoff_people?: number
  mc_ci_90_high_people?: number
  p_cutoff_ge_10000: number
  count_ge_10000: number
  statement: string
}

export interface MonteCarloStat {
  mean: number
  std?: number
  max?: number
  ci_90_low: number
  ci_90_high: number
}

export interface MonteCarloBridgeItem {
  bridge_id: string
  name: string
  disruption_rank?: number
  n_failed: number
  n_open: number
  mean_marginal_cut_off_people: number
  ci_90_low_people: number
  ci_90_high_people: number
}

export interface MonteCarloSummary {
  n_samples: number
  fail_prob: number
  seed?: number
  threshold_people: number
  p_cutoff_ge_10000: number
  count_ge_10000: number
  scenario_cut_off_people?: MonteCarloStat
  scenario_cut_off_pct?: MonteCarloStat
  scenario_fixed_cohort_delta_s?: MonteCarloStat
  per_bridge_conditional_contribution?: MonteCarloBridgeItem[]
}

export interface ResolvedBridgeNameItem {
  rank: number
  bridge_id: string
  name: string
  raw_name?: string
  name_source?: string
  nearby_road_name?: string
  ward_name?: string
  people_affected: number
  mean_delta_s: number
  betweenness_rank?: number
  betweenness?: number
}

export interface CriticalityExtrasResponse {
  city_id: string
  scope?: string
  is_synthetic?: boolean
  assumptions_hash?: string
  data_year?: number
  seed?: number
  kendall_tau_b?: KendallTauSummary
  p_cutoff_ge_10000: number
  robust_network_summary?: RobustNetworkSummary
  resolved_top15_names?: ResolvedBridgeNameItem[]
  critical_bridges_preset?: {
    preset_id: string
    label: string
    k: number
    blocked_bridge_ids: string[]
    blocked_edge_ids?: number[]
    bridges?: Array<{
      rank: number
      bridge_id: string
      name: string
      people_affected: number
      cut_off_pct_if_closed: number
      mean_delta_s: number
    }>
    generated_from?: string
  }
  name_resolution_counts?: Record<string, number>
  monte_carlo?: MonteCarloSummary
}

/** Privacy-safe citizen SMS report received via httpSMS CloudEvents webhook. */
export interface CitizenReportItem {
  id: string
  city_id: string
  sender_hash: string
  source: string
  lat: number
  lon: number
  profile: string
  kind: 'assist' | 'blocked' | 'crowded' | 'dark' | 'safe' | 'transport' | 'emergency'
  note: string
  status: 'open' | 'acknowledged' | 'dismissed'
  received_at: string
  resolved_at?: string | null
}

export interface CitizenReportsResponse {
  city_id: string
  count: number
  open_count: number
  total_count?: number | null
  offset?: number
  limit?: number
  has_more?: boolean
  reports: CitizenReportItem[]
}
