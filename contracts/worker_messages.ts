/**
 * Canonical Web Worker message contracts for Anvexa offline routing (`worker_router.js`).
 *
 * Defines:
 * 1. Canonical v2 discriminated unions (`WorkerRequest` / `WorkerResponse`) keyed by `type`:
 *    - `loadPack`
 *    - `route`
 *    - `routeCompare`
 *    - `progress` (worker -> main stream notification)
 *    - `error` (worker -> main failure envelope)
 * 2. Live wire types matching the current `frontend/public/worker_router.js`
 *    implementation (`action: 'load' | 'route'`, `{ id, ok, result | error }`).
 *    `result` for `'load'` includes `hasRouteMeta` and `shaVerified` (false with
 *    a warning if `crypto.subtle` is unavailable on plain HTTP LAN).
 *    `result` for `'route'` emits camelCase `timeS`, `nodePath`, `legs`,
 *    `slopeUnknownEdges`, `stepsAvoided`, `mainRoadShare`, and `privacyNote`.
 */

import type {
  CitizenRouteResult,
  FacilityQuery,
  RouteProfileKind,
  TravelMode,
  WorkerPackInfo,
} from './types'

// ---------------------------------------------------------------------------
// Shared request payloads
// ---------------------------------------------------------------------------

export interface LoadPackPayload {
  cityId: string
  checkUpdate?: boolean
}

export interface RoutePayload {
  originLon: number
  originLat: number
  startNode?: number
  facilityType?: FacilityQuery
  stageM?: number
  closedWayIds?: number[]
  localClosedWayIds?: number[]
  wellLitSafe?: boolean
  stepFree?: boolean
  maxSlopePct?: number
  travelMode?: TravelMode
  allowVehicle?: boolean
  limitS?: number
  /** Track 0: explicit graph search horizon limit (s). */
  searchLimitS?: number
  /** Track 0: explicit connectivity cutoff threshold (s). */
  connectLimitS?: number
  /** Track 1: transit route pattern IDs closed offline. */
  blockedRoutePatternIds?: string[]
  /** Track 1: transit station/stop IDs closed offline. */
  blockedStationIds?: string[]
  /** Track 4: selected citizen routing profile. */
  profile?: RouteProfileKind
}

export interface RouteComparePayload extends Omit<RoutePayload, 'profile'> {
  /** Profiles to evaluate side-by-side in a single worker round-trip. */
  profiles: RouteProfileKind[]
}

export interface RouteCompareResult {
  requested_profiles: RouteProfileKind[]
  profiles: Partial<Record<RouteProfileKind, CitizenRouteResult>>
  fastest_time_s?: number | null
  comparison_notes?: string[]
}

// ---------------------------------------------------------------------------
// Canonical v2 discriminated unions (main -> worker)
// ---------------------------------------------------------------------------

export interface LoadPackRequest {
  id: number
  type: 'loadPack'
  payload: LoadPackPayload
}

export interface RouteRequest {
  id: number
  type: 'route'
  payload: RoutePayload
}

export interface RouteCompareRequest {
  id: number
  type: 'routeCompare'
  payload: RouteComparePayload
}

export type WorkerRequest = LoadPackRequest | RouteRequest | RouteCompareRequest

// ---------------------------------------------------------------------------
// Canonical v2 discriminated unions (worker -> main)
// ---------------------------------------------------------------------------

export type WorkerProgressStage =
  | 'manifest'
  | 'download'
  | 'verify'
  | 'decode'
  | 'build_graph'
  | 'commit_cache'
  | 'routing'

export type WorkerErrorCode =
  | 'PACK_NOT_LOADED'
  | 'PACK_UNAVAILABLE'
  | 'SHA256_MISMATCH'
  | 'DECOMPRESSION_UNSUPPORTED'
  | 'ORIGIN_SNAP_FAILED'
  | 'UNKNOWN_MESSAGE_TYPE'
  | 'INVALID_PAYLOAD'
  | 'INTERNAL_ERROR'

export interface LoadPackResponse {
  id: number
  type: 'loadPack'
  ok: true
  result: WorkerPackInfo
}

export interface RouteResponse {
  id: number
  type: 'route'
  ok: true
  result: CitizenRouteResult
}

export interface RouteCompareResponse {
  id: number
  type: 'routeCompare'
  ok: true
  result: RouteCompareResult
}

export interface WorkerProgressMessage {
  id: number
  type: 'progress'
  stage: WorkerProgressStage
  file?: string
  completed?: number
  total?: number
  pct?: number
  message?: string
}

export interface WorkerErrorMessage {
  id: number
  type: 'error'
  ok: false
  error: string
  code?: WorkerErrorCode
  recoverable?: boolean
}

export type WorkerResponse =
  | LoadPackResponse
  | RouteResponse
  | RouteCompareResponse
  | WorkerProgressMessage
  | WorkerErrorMessage

/** Subset of worker responses that settle a pending RPC promise. */
export type WorkerTerminalResponse =
  | LoadPackResponse
  | RouteResponse
  | RouteCompareResponse
  | WorkerErrorMessage

// ---------------------------------------------------------------------------
// Legacy v1 wire contract (matches current frontend/public/worker_router.js)
// ---------------------------------------------------------------------------

export type LegacyWorkerRequest =
  | { id: number; action: 'load'; payload: LoadPackPayload }
  | { id: number; action: 'route'; payload: RoutePayload }

export type LegacyWorkerResponse =
  | { id: number; ok: true; result: WorkerPackInfo | CitizenRouteResult }
  | { id: number; ok: false; error: string }
