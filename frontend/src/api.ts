import type {
  AssumptionsResponse,
  BasemapResponse,
  BaseResponse,
  CitizenClosuresResponse,
  CitizenPointRouteRequest,
  CitizenPointRouteResponse,
  CitizenReportsResponse,
  CitySummary,
  CriticalityExtrasResponse,
  CriticalityResponse,
  EvaluateResponse,
  FacilityQuery,
  PlaceSearchResponse,
  PresetsResponse,
  PublishResponse,
  RecoverResponse,
  ShuttlePlacement,
  TransitResponse,
} from './types'

const DEFAULT_TIMEOUT_MS = 55_000
const COMPUTE_TIMEOUT_MS = 65_000
const CB_FAIL_THRESHOLD = 4
const CB_COOLDOWN_MS = 15_000

let cbConsecutiveFailures = 0
let cbOpenUntil = 0

if (typeof window !== 'undefined') {
  window.addEventListener('online', () => {
    cbConsecutiveFailures = 0
    cbOpenUntil = 0
  })
}

export function resetApiCircuitBreaker(): void {
  cbConsecutiveFailures = 0
  cbOpenUntil = 0
}

function mergeSignals(caller?: AbortSignal, timeoutMs = DEFAULT_TIMEOUT_MS): {
  signal: AbortSignal
  cleanup: () => void
  didTimeout: () => boolean
} {
  const ctrl = new AbortController()
  let timedOut = false
  const timer = window.setTimeout(() => {
    timedOut = true
    ctrl.abort()
  }, timeoutMs)
  const onCallerAbort = () => ctrl.abort()
  if (caller) {
    if (caller.aborted) {
      ctrl.abort()
    } else {
      caller.addEventListener('abort', onCallerAbort, { once: true })
    }
  }
  return {
    signal: ctrl.signal,
    didTimeout: () => timedOut,
    cleanup: () => {
      window.clearTimeout(timer)
      if (caller) caller.removeEventListener('abort', onCallerAbort)
    },
  }
}

async function requestJson<T>(
  url: string,
  init?: RequestInit,
  timeoutMs = DEFAULT_TIMEOUT_MS,
): Promise<T> {
  if (Date.now() < cbOpenUntil) {
    const waitS = Math.max(1, Math.ceil((cbOpenUntil - Date.now()) / 1000))
    throw new Error(`Service temporarily paused after repeated errors — retrying in ${waitS}s`)
  }
  const merged = mergeSignals(init?.signal ?? undefined, timeoutMs)
  try {
    const res = await fetch(url, { ...init, signal: merged.signal })
    if (!res.ok) {
      let detail = `HTTP ${res.status}`
      try {
        const data = (await res.json()) as { detail?: string }
        if (data.detail) detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
      } catch {
        // keep default status text
      }
      // Only trip circuit breaker on upstream 5xx errors (never on 4xx validation/auth/429)
      if (res.status >= 500) {
        cbConsecutiveFailures += 1
        if (cbConsecutiveFailures >= CB_FAIL_THRESHOLD) {
          cbOpenUntil = Date.now() + CB_COOLDOWN_MS
        }
      }
      throw new Error(detail)
    }
    cbConsecutiveFailures = 0
    cbOpenUntil = 0
    return (await res.json()) as T
  } catch (err: unknown) {
    if (merged.didTimeout()) {
      cbConsecutiveFailures += 1
      if (cbConsecutiveFailures >= CB_FAIL_THRESHOLD) {
        cbOpenUntil = Date.now() + CB_COOLDOWN_MS
      }
      throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s`)
    }
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err
    }
    if (err instanceof TypeError) {
      // Network disconnect / refused connection
      cbConsecutiveFailures += 1
      if (cbConsecutiveFailures >= CB_FAIL_THRESHOLD) {
        cbOpenUntil = Date.now() + CB_COOLDOWN_MS
      }
    }
    throw err
  } finally {
    merged.cleanup()
  }
}

export function fetchCities(signal?: AbortSignal): Promise<CitySummary[]> {
  return requestJson<CitySummary[]>('/api/cities', { signal })
}

export function fetchCityBase(cityId: string, signal?: AbortSignal): Promise<BaseResponse> {
  return requestJson<BaseResponse>(`/api/city/${encodeURIComponent(cityId)}/base`, { signal })
}

export function fetchCityBasemap(cityId: string, signal?: AbortSignal): Promise<BasemapResponse> {
  return requestJson<BasemapResponse>(`/api/city/${encodeURIComponent(cityId)}/basemap`, { signal })
}

export function fetchPresets(cityId: string, signal?: AbortSignal): Promise<PresetsResponse> {
  return requestJson<PresetsResponse>(`/api/city/${encodeURIComponent(cityId)}/presets`, { signal })
}

export function fetchCriticalityExtras(
  cityId: string,
  signal?: AbortSignal,
): Promise<CriticalityExtrasResponse> {
  return requestJson<CriticalityExtrasResponse>(
    `/api/city/${encodeURIComponent(cityId)}/criticality/extras`,
    { signal },
  )
}

export function evaluateCity(
  cityId: string,
  payload: {
    discharge_cusecs: number
    blocked_bridge_ids: string[]
    override_open_bridge_ids?: string[]
    blocked_route_pattern_ids?: string[]
    blocked_station_ids?: string[]
    preset_id?: string | null
    well_lit_safe: boolean
    step_free: boolean
    facility_type: FacilityQuery
    mode: 'live' | 'prebaked'
    limit_s?: number
    search_limit_s?: number
    connect_limit_s?: number
  },
  signal?: AbortSignal,
): Promise<EvaluateResponse> {
  return requestJson<EvaluateResponse>(
    `/api/city/${encodeURIComponent(cityId)}/evaluate`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...payload,
        limit_s: payload.limit_s ?? 3600,
        override_open_bridge_ids: payload.override_open_bridge_ids ?? [],
        blocked_route_pattern_ids: payload.blocked_route_pattern_ids ?? [],
        blocked_station_ids: payload.blocked_station_ids ?? [],
      }),
      signal,
    },
    COMPUTE_TIMEOUT_MS,
  )
}

export function recoverCity(
  cityId: string,
  payload: {
    discharge_cusecs: number
    blocked_bridge_ids: string[]
    override_open_bridge_ids?: string[]
    blocked_route_pattern_ids?: string[]
    blocked_station_ids?: string[]
    preset_id?: string | null
    shuttle_k: number
    facility_type: FacilityQuery
    mode: 'live' | 'prebaked'
    search_limit_s?: number
    connect_limit_s?: number
    background_occupancy?: number
    capacity_aware?: boolean
  },
  signal?: AbortSignal,
): Promise<RecoverResponse> {
  return requestJson<RecoverResponse>(
    `/api/city/${encodeURIComponent(cityId)}/recover`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...payload,
        override_open_bridge_ids: payload.override_open_bridge_ids ?? [],
        blocked_route_pattern_ids: payload.blocked_route_pattern_ids ?? [],
        blocked_station_ids: payload.blocked_station_ids ?? [],
      }),
      signal,
    },
    COMPUTE_TIMEOUT_MS,
  )
}

export function fetchTransit(
  cityId: string,
  limit = 80,
  signal?: AbortSignal,
): Promise<TransitResponse> {
  return requestJson<TransitResponse>(
    `/api/city/${encodeURIComponent(cityId)}/transit?limit=${encodeURIComponent(String(limit))}`,
    { signal },
  )
}

export function fetchCriticality(
  cityId: string,
  mode: 'live' | 'prebaked' = 'prebaked',
  signal?: AbortSignal,
): Promise<CriticalityResponse> {
  return requestJson<CriticalityResponse>(
    `/api/city/${encodeURIComponent(cityId)}/criticality?mode=${encodeURIComponent(mode)}`,
    { signal },
  )
}

export function updateAssumptions(
  cityId: string,
  assumptions: Record<string, unknown>,
  adminToken?: string,
): Promise<AssumptionsResponse> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (adminToken && adminToken.trim()) {
    headers['X-Admin-Token'] = adminToken.trim()
  }
  return requestJson<AssumptionsResponse>(`/api/city/${encodeURIComponent(cityId)}/assumptions`, {
    method: 'POST',
    headers,
    body: JSON.stringify({ assumptions }),
  })
}

export function publishClosures(
  cityId: string,
  payload: {
    discharge_cusecs: number
    stage_m: number
    blocked_bridge_ids: string[]
    override_open_bridge_ids?: string[]
    blocked_edge_ids?: string[]
    blocked_route_pattern_ids?: string[]
    blocked_station_ids?: string[]
    preset_id?: string | null
    approved_shuttles: ShuttlePlacement[]
    advisory_note: string
    cut_off_hex_ids?: string[]
    cut_off_wards?: string[]
  },
  adminToken?: string,
): Promise<PublishResponse> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (adminToken && adminToken.trim()) {
    headers['X-Admin-Token'] = adminToken.trim()
  }
  return requestJson<PublishResponse>(`/api/city/${encodeURIComponent(cityId)}/publish`, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      ...payload,
      override_open_bridge_ids: payload.override_open_bridge_ids ?? [],
      blocked_edge_ids: payload.blocked_edge_ids ?? [],
      blocked_route_pattern_ids: payload.blocked_route_pattern_ids ?? [],
      blocked_station_ids: payload.blocked_station_ids ?? [],
      cut_off_hex_ids: payload.cut_off_hex_ids ?? [],
      cut_off_wards: payload.cut_off_wards ?? [],
    }),
  })
}

export function fetchCitizenClosures(
  cityId: string,
  signal?: AbortSignal,
): Promise<CitizenClosuresResponse> {
  return requestJson<CitizenClosuresResponse>(
    `/api/city/${encodeURIComponent(cityId)}/citizen/closures`,
    { signal, cache: 'no-store' },
  )
}

export function getReportCsvUrl(
  cityId: string,
  dischargeCusecs: number,
  facilityType: FacilityQuery,
  shuttleK: number,
): string {
  return `/api/city/${encodeURIComponent(cityId)}/report.csv?discharge_cusecs=${dischargeCusecs}&facility_type=${facilityType}&shuttle_k=${shuttleK}`
}

export function fetchCityReports(
  cityId: string,
  adminToken?: string,
  signal?: AbortSignal,
  opts?: { limit?: number; offset?: number },
): Promise<CitizenReportsResponse> {
  const headers: Record<string, string> = {}
  if (adminToken && adminToken.trim()) {
    headers['X-Admin-Token'] = adminToken.trim()
  }
  const params = new URLSearchParams()
  if (opts?.limit !== undefined) params.set('limit', String(opts.limit))
  if (opts?.offset !== undefined) params.set('offset', String(opts.offset))
  const qs = params.toString()
  return requestJson<CitizenReportsResponse>(
    `/api/city/${encodeURIComponent(cityId)}/reports${qs ? `?${qs}` : ''}`,
    { headers, signal },
  )
}

export function submitCitizenHelpRequest(
  cityId: string,
  payload: {
    lat: number
    lon: number
    profile: string
    kind: 'safe' | 'transport' | 'emergency'
    note?: string
    device_id?: string
  },
): Promise<{
  accepted: boolean
  report_id: string
  city_id: string
  kind: string
  profile: string
  received_at: string
}> {
  return requestJson(`/api/city/${encodeURIComponent(cityId)}/help-request`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function resolveCityReport(
  cityId: string,
  reportId: string,
  status: 'open' | 'acknowledged' | 'dismissed',
  adminToken?: string,
): Promise<{ id: string; status: string }> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (adminToken && adminToken.trim()) {
    headers['X-Admin-Token'] = adminToken.trim()
  }
  return requestJson<{ id: string; status: string }>(
    `/api/city/${encodeURIComponent(cityId)}/reports/${encodeURIComponent(reportId)}/resolve`,
    {
      method: 'POST',
      headers,
      body: JSON.stringify({ status }),
    },
  )
}

export function searchCityPlaces(
  cityId: string,
  q: string,
  limit?: number,
  signal?: AbortSignal,
): Promise<PlaceSearchResponse> {
  return requestJson<PlaceSearchResponse>(
    `/api/city/${encodeURIComponent(cityId)}/places/search?q=${encodeURIComponent(q)}&limit=${encodeURIComponent(String(limit ?? 8))}`,
    { signal },
    DEFAULT_TIMEOUT_MS,
  )
}

export function requestCitizenPointRoute(
  cityId: string,
  body: CitizenPointRouteRequest,
  signal?: AbortSignal,
): Promise<CitizenPointRouteResponse> {
  return requestJson<CitizenPointRouteResponse>(
    `/api/city/${encodeURIComponent(cityId)}/citizen/route`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    },
    COMPUTE_TIMEOUT_MS,
  )
}
