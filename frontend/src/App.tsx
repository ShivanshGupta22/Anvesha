import { useCallback, useEffect, useRef, useState } from 'react'
import {
  evaluateCity,
  fetchCities,
  fetchCitizenClosures,
  fetchCityBase,
  fetchCityBasemap,
  fetchCriticality,
  fetchTransit,
  publishClosures,
  recoverCity,
  requestCitizenPointRoute,
  resetApiCircuitBreaker,
  submitCitizenHelpRequest,
  updateAssumptions,
} from './api'
import { AdminPanel } from './components/AdminPanel'
import {
  buildCitizenSmsPayload,
  CitizenPanel,
  CitizenRouteTicket,
  getRiderMeta,
  type CitizenConditionKind,
  type CitizenProfileId,
  type SmsHelpKind,
  type WorkerRouteView,
} from './components/CitizenPanel'
import { CivicModal } from './components/CivicModal'
import { FooterBar } from './components/FooterBar'
import { MapView } from './components/MapView'
import { RedZoneConfirmModal } from './components/RedZoneConfirmModal'
import { StartupLoadingScreen } from './components/StartupLoadingScreen'
import { CivicIcon } from './components/RiderIcons'
import type { SelectedPlace } from './components/RouteSearchCard'
import { type Language, tr } from './i18n'
import type {
  AdminPresetId,
  BasemapResponse,
  BaseResponse,
  CitizenClosuresResponse,
  CitizenPointRouteResponse,
  CitizenReportItem,
  CitySummary,
  CriticalityResponse,
  EvaluateResponse,
  FacilityQuery,
  FacilityType,
  FocusTarget,
  PresetIndexItem,
  RecoverResponse,
  RedZoneContext,
  TransitResponse,
  TravelMode,
  WorkerPackInfo,
} from './types'
import {
  cleanScheduleLabel,
  extractEdgeIds,
  extractPatternIds,
  extractWayIds,
  fmtPctFrac,
  fmtPctShare,
  hasValidCoords,
  isPointInPolygon,
  loadLocalBlocks,
  saveLocalBlocks,
} from './utils'

type AppMode = 'citizen' | 'admin'

interface PendingHelpItem {
  id: string
  lat: number
  lon: number
  profile: string
  kind: CitizenConditionKind
  note: string
  device_id: string
  created_at: string
}

const PANEL_MIN_PX = 280
const PANEL_MAX_PX = 620
const PANEL_DEFAULT_PX = 384
const SYNC_CHANNEL_NAME = 'anvexa-sync'
const CITIZEN_POLL_MS = 4000

function readSavedAutoSync(): boolean {
  try {
    const raw = window.localStorage.getItem('anvexa_auto_sync')
    if (raw === '0' || raw === 'false') return false
    if (raw === '1' || raw === 'true') return true
    const host = window.location.hostname
    const hasToken = Boolean(window.sessionStorage.getItem('anvexa_admin_token')?.trim())
    return hasToken || host === 'localhost' || host === '127.0.0.1'
  } catch {
    return false
  }
}

function readSavedAdminToken(): string {
  try {
    return window.sessionStorage.getItem('anvexa_admin_token') ?? ''
  } catch {
    return ''
  }
}

function buildScenarioSignature(opts: {
  discharge_cusecs: number
  blocked_bridge_ids?: string[]
  override_open_bridge_ids?: string[]
  blocked_station_ids?: string[]
  blocked_route_pattern_ids?: string[]
  shuttle_ids?: string[]
  cut_off_hex_ids?: string[]
  preset_id?: string | null
  assumptions_hash?: string | null
}): string {
  const s = (arr?: string[]) => [...new Set(arr ?? [])].sort().join(',')
  return JSON.stringify([
    Math.round(opts.discharge_cusecs),
    s(opts.blocked_bridge_ids),
    s(opts.override_open_bridge_ids),
    s(opts.blocked_station_ids),
    s(opts.blocked_route_pattern_ids),
    s(opts.shuttle_ids),
    s(opts.cut_off_hex_ids),
    opts.preset_id ?? '',
    opts.assumptions_hash ?? '',
  ])
}

function fmtClockLocal(iso?: string | null): string | null {
  if (!iso) return null
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso.slice(11, 19)
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false })
}

function readSavedPanelWidth(): number {
  try {
    const raw = window.localStorage.getItem('anvexa_panel_width')
    const n = raw ? Number(raw) : NaN
    if (Number.isFinite(n)) return Math.min(PANEL_MAX_PX, Math.max(PANEL_MIN_PX, Math.round(n)))
  } catch {
    // ignore storage errors
  }
  return PANEL_DEFAULT_PX
}

function getOrCreateDeviceId(): string {
  try {
    const key = 'anvexa_device_id'
    const existing = window.localStorage.getItem(key)
    if (existing) return existing
    const next = `dev-${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`
    window.localStorage.setItem(key, next)
    return next
  } catch {
    return 'anon-session'
  }
}

function loadPendingHelp(cid: string): PendingHelpItem[] {
  if (!cid) return []
  try {
    const raw = window.localStorage.getItem(`anvexa_pending_help_${cid}`)
    const parsed = raw ? (JSON.parse(raw) as unknown) : []
    return Array.isArray(parsed) ? (parsed as PendingHelpItem[]) : []
  } catch {
    return []
  }
}

function savePendingHelp(cid: string, items: PendingHelpItem[]): void {
  if (!cid) return
  try {
    window.localStorage.setItem(`anvexa_pending_help_${cid}`, JSON.stringify(items))
  } catch {
    // ignore storage quota errors
  }
}

function readModeFromPath(): AppMode {
  return window.location.pathname.startsWith('/admin') ? 'admin' : 'citizen'
}

function destKey(place: { lat: number; lon: number }): string {
  return `${place.lat.toFixed(4)},${place.lon.toFixed(4)}`
}

export default function App() {
  const [mode, setMode] = useState<AppMode>(readModeFromPath)
  const [lang, setLang] = useState<Language>('en')
  const [cities, setCities] = useState<CitySummary[]>([])
  const [cityId, setCityId] = useState<string>('')
  const [base, setBase] = useState<BaseResponse | null>(null)
  const [basemap, setBasemap] = useState<BasemapResponse | null>(null)
  const [closures, setClosures] = useState<CitizenClosuresResponse | null>(null)
  const [criticality, setCriticality] = useState<CriticalityResponse | null>(null)
  const [evaluation, setEvaluation] = useState<EvaluateResponse | null>(null)
  const [recovery, setRecovery] = useState<RecoverResponse | null>(null)

  // Citizen state
  const [citizenFacType, setCitizenFacType] = useState<FacilityType>('hospital')
  const [citizenWellLit, setCitizenWellLit] = useState(false)
  const [citizenStepFree, setCitizenStepFree] = useState(false)
  const [activeProfile, setActiveProfile] = useState<CitizenProfileId>('fastest')
  const [travelMode, setTravelMode] = useState<TravelMode>('walk_transit')
  const [citizenOrigin, setCitizenOrigin] = useState<[number, number] | null>(null)
  const [citizenOriginSource, setCitizenOriginSource] = useState<'tap' | 'gps'>('tap')
  const [citizenRoute, setCitizenRoute] = useState<WorkerRouteView | null>(null)
  const [citizenRouteFastest, setCitizenRouteFastest] = useState<WorkerRouteView | null>(null)
  const [citizenRouteStepFree, setCitizenRouteStepFree] = useState<WorkerRouteView | null>(null)
  const [citizenRouteSafetyProxy, setCitizenRouteSafetyProxy] = useState<WorkerRouteView | null>(null)
  const [customFrom, setCustomFrom] = useState<SelectedPlace | null>(null)
  const [customTo, setCustomTo] = useState<SelectedPlace | null>(null)
  const [mapTapTarget, setMapTapTarget] = useState<null | 'from' | 'to'>(null)
  const [customRoute, setCustomRoute] = useState<CitizenPointRouteResponse | null>(null)
  const [customRouteBusy, setCustomRouteBusy] = useState(false)
  const [customRouteError, setCustomRouteError] = useState('')
  const [pendingRedZoneConfirm, setPendingRedZoneConfirm] = useState<{
    context: RedZoneContext
    destName: string
  } | null>(null)
  const [confirmedDestKey, setConfirmedDestKey] = useState<string | null>(null)
  const [markBlockMode, setMarkBlockMode] = useState(false)
  const [markReportMode, setMarkReportMode] = useState<'block' | 'crowded' | 'dark'>('block')
  const [localBlockedIds, setLocalBlockedIds] = useState<string[]>([])
  const [localCrowdedIds, setLocalCrowdedIds] = useState<string[]>([])
  const [localDarkIds, setLocalDarkIds] = useState<string[]>([])
  const [gpsBusy, setGpsBusy] = useState(false)
  const [packStatus, setPackStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle')
  const [packInfo, setPackInfo] = useState<WorkerPackInfo | null>(null)
  const [packError, setPackError] = useState('')
  const [focusTarget, setFocusTarget] = useState<FocusTarget | null>(null)

  // Admin state
  const [adminFacType, setAdminFacType] = useState<FacilityQuery>('hospital')
  const [discharge, setDischarge] = useState<number>(40000)
  const [shuttleK, setShuttleK] = useState<number>(3)
  const [blockedBridgeIds, setBlockedBridgeIds] = useState<string[]>([])
  const [overrideOpenBridgeIds, setOverrideOpenBridgeIds] = useState<string[]>([])
  const [pendingBridgeId, setPendingBridgeId] = useState<string | null>(null)
  const [blockedStationIds, setBlockedStationIds] = useState<string[]>([])
  const [blockedRoutePatternIds, setBlockedRoutePatternIds] = useState<string[]>([])
  const [activePresetId, setActivePresetId] = useState<AdminPresetId | null>(null)
  const [capacityAware, setCapacityAware] = useState(false)
  const [transitData, setTransitData] = useState<TransitResponse | null>(null)
  const [liveMode, setLiveMode] = useState<'live' | 'prebaked'>('prebaked')
  const [adminWellLit, setAdminWellLit] = useState(false)
  const [adminStepFree, setAdminStepFree] = useState(false)

  // Citizen 3-stage condition + offline queue state
  const [citizenCondition, setCitizenCondition] = useState<CitizenConditionKind>('safe')
  const [conditionStatus, setConditionStatus] = useState<{
    state: 'idle' | 'sending' | 'sent' | 'queued'
    msg: string
  }>({ state: 'idle', msg: '' })
  const [pendingHelpQueue, setPendingHelpQueue] = useState<PendingHelpItem[]>([])

  // Resizable desktop split state
  const [panelWidth, setPanelWidth] = useState<number>(readSavedPanelWidth)
  const [isResizing, setIsResizing] = useState(false)
  const [isDesktop, setIsDesktop] = useState<boolean>(() =>
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(min-width: 1024px)').matches
      : true,
  )

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [publishStatus, setPublishStatus] = useState<{ msg: string; isErr: boolean } | null>(null)
  const [autoSync, setAutoSync] = useState<boolean>(readSavedAutoSync)
  const [autoSyncing, setAutoSyncing] = useState(false)
  const [autoSyncError, setAutoSyncError] = useState<string | null>(null)
  const [isOnline, setIsOnline] = useState<boolean>(() =>
    typeof navigator === 'undefined' ? true : navigator.onLine,
  )
  const [lastSyncedAt, setLastSyncedAt] = useState<string | null>(null)
  const [toast, setToast] = useState<{ msg: string; kind: 'info' | 'ok' | 'error' } | null>(null)
  const [dockRight, setDockRight] = useState(false)
  const [panelCollapsed, setPanelCollapsed] = useState(false)
  const [modalKind, setModalKind] = useState<'' | 'pack' | 'sms' | 'notes' | 'flag' | 'advisory'>('')
  const [copiedSms, setCopiedSms] = useState(false)
  const [copySmsErr, setCopySmsErr] = useState(false)
  const [smsHelpKind, setSmsHelpKind] = useState<SmsHelpKind>('ASSIST')
  const [smsHelpNote, setSmsHelpNote] = useState('')
  const [smsReports, setSmsReports] = useState<CitizenReportItem[]>([])
  const [adminToken, setAdminToken] = useState<string>(readSavedAdminToken)
  const [retrySeq, setRetrySeq] = useState(0)

  const abortRef = useRef<AbortController | null>(null)
  const refreshAbortRef = useRef<AbortController | null>(null)
  const refreshInFlightRef = useRef(false)
  const customRouteAbortRef = useRef<AbortController | null>(null)
  const confirmedDestKeyRef = useRef<string | null>(null)
  const mainRef = useRef<HTMLElement | null>(null)
  const routeSeqRef = useRef(0)
  const conditionSeqRef = useRef(0)
  const gpsSeqRef = useRef(0)
  const flushingHelpRef = useRef(false)
  const toastTimerRef = useRef<number | null>(null)
  const lastAdminTokenRef = useRef<string>('')
  const lastAdvisoryNoteRef = useRef<string>('')
  const lastRoutedPubAtRef = useRef<string | null>(null)
  const activeCityIdRef = useRef<string>('')
  activeCityIdRef.current = cityId
  const syncChannelRef = useRef<BroadcastChannel | null>(null)
  const autoSyncBusyRef = useRef(false)
  const workerRef = useRef<Worker | null>(null)
  const workerSeqRef = useRef(0)
  const workerCallbacksRef = useRef<Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>>(new Map())

  const handleAdminTokenChange = useCallback((val: string) => {
    setAdminToken(val)
    try {
      if (val) window.sessionStorage.setItem('anvexa_admin_token', val)
      else window.sessionStorage.removeItem('anvexa_admin_token')
    } catch {
      // ignore storage errors
    }
  }, [])

  const handleFocusTarget = useCallback((lon: number, lat: number, zoom = 14.5) => {
    if (!hasValidCoords(lon, lat)) return
    setFocusTarget({ lon, lat, zoom, ts: Date.now() })
  }, [])

  const showToast = useCallback((msg: string, kind: 'info' | 'ok' | 'error' = 'info') => {
    setToast({ msg, kind })
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
    toastTimerRef.current = window.setTimeout(() => setToast(null), 4200)
  }, [])

  const rejectAllPendingWorkerCallbacks = useCallback((reason: Error) => {
    const callbacks = Array.from(workerCallbacksRef.current.values())
    workerCallbacksRef.current.clear()
    for (const cb of callbacks) {
      cb.reject(reason)
    }
  }, [])

  // Cleanup worker, custom route abort controller & toast timer on unmount
  useEffect(() => {
    return () => {
      if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
      customRouteAbortRef.current?.abort()
      workerRef.current?.terminate()
      workerRef.current = null
      rejectAllPendingWorkerCallbacks(new Error('Offline routing worker terminated'))
    }
  }, [rejectAllPendingWorkerCallbacks])

  const workerCall = useCallback(<T,>(action: string, payload: Record<string, unknown>): Promise<T> => {
    if (typeof Worker !== 'function') {
      return Promise.reject(new Error('Web Workers unavailable in this browser'))
    }
    if (!workerRef.current) {
      const w = new Worker('/worker_router.js')
      w.onmessage = (ev: MessageEvent<{ id: number; ok: boolean; result?: unknown; error?: string }>) => {
        const { id, ok, result, error: wErr } = ev.data
        const cb = workerCallbacksRef.current.get(id)
        if (!cb) return
        workerCallbacksRef.current.delete(id)
        if (ok) cb.resolve(result)
        else cb.reject(new Error(wErr || 'Worker error'))
      }
      w.onerror = (ev: ErrorEvent) => {
        const msg = ev.message || 'Offline routing worker crashed'
        workerRef.current = null
        rejectAllPendingWorkerCallbacks(new Error(msg))
      }
      w.onmessageerror = () => {
        workerRef.current = null
        rejectAllPendingWorkerCallbacks(new Error('Offline routing worker message error'))
      }
      workerRef.current = w
    }
    const id = ++workerSeqRef.current
    return new Promise<T>((resolve, reject) => {
      workerCallbacksRef.current.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
      })
      workerRef.current!.postMessage({ id, action, payload })
    })
  }, [rejectAllPendingWorkerCallbacks])

  const loadOfflinePack = useCallback(
    async (targetCityId: string, checkUpdate: boolean): Promise<boolean> => {
      if (!targetCityId) return false
      setPackStatus('loading')
      setPackError('')
      try {
        const info = await workerCall<WorkerPackInfo>('load', { cityId: targetCityId, checkUpdate })
        setPackInfo(info)
        setPackStatus('ready')
        if (info.warning) {
          setPackError(info.warning)
          showToast(info.warning, 'error')
        } else if (checkUpdate) {
          showToast(info.updated ? tr(lang, 'packUpdated') : tr(lang, 'packUpToDate'), 'ok')
        }
        return true
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err)
        setPackStatus('error')
        setPackError(msg)
        showToast(msg, 'error')
        return false
      }
    },
    [lang, showToast, workerCall],
  )

  const runCitizenRoute = useCallback(
    async (
      lon: number,
      lat: number,
      source: 'tap' | 'gps',
      opts?: {
        facType?: FacilityType
        wellLit?: boolean
        stepFree?: boolean
        profile?: CitizenProfileId
        tMode?: TravelMode
        localBlocks?: string[]
        localCrowded?: string[]
        localDark?: string[]
        ensurePack?: boolean
      },
    ) => {
      const seq = ++routeSeqRef.current
      setCitizenOrigin([lon, lat])
      setCitizenOriginSource(source)

      let ready = packStatus === 'ready' && packInfo?.cityId === cityId
      if (!ready && (opts?.ensurePack ?? true)) {
        ready = await loadOfflinePack(cityId, false)
      }
      if (!ready || seq !== routeSeqRef.current) return

      const publishedWays = extractWayIds(closures?.closed_bridge_ids)
      const overrideOpenWays = extractWayIds(closures?.override_open_bridge_ids)
      const overrideOpenEdges = extractEdgeIds(closures?.override_open_bridge_ids)
      const closedEdgeIds = [
        ...extractEdgeIds(closures?.closed_bridge_ids),
        ...extractEdgeIds(closures?.closed_edge_ids),
      ]
      const blockedPatternIds = extractPatternIds(closures?.blocked_route_pattern_ids)
      const localWays = extractWayIds(opts?.localBlocks ?? localBlockedIds)
      const localCrowdedWays = extractWayIds(opts?.localCrowded ?? localCrowdedIds)
      const localDarkWays = extractWayIds(opts?.localDark ?? localDarkIds)
      const activeMode = opts?.tMode ?? travelMode
      const useWellLit = opts?.wellLit ?? citizenWellLit
      const useStepFree = opts?.stepFree ?? citizenStepFree
      const chosenProfile: CitizenProfileId =
        opts?.profile ?? activeProfile ?? (useStepFree ? 'step_free' : useWellLit ? 'safety_proxy' : 'fastest')

      const basePayload = {
        originLon: lon,
        originLat: lat,
        facilityType: opts?.facType ?? citizenFacType,
        closedWayIds: publishedWays,
        closedEdgeIds,
        overrideOpenWayIds: overrideOpenWays,
        overrideOpenEdgeIds: overrideOpenEdges,
        blockedRoutePatternIds: blockedPatternIds,
        localClosedWayIds: localWays,
        localCrowdedWayIds: localCrowdedWays,
        localDarkWayIds: localDarkWays,
        crowdingByPattern: closures?.crowding_by_pattern ?? null,
        stageM: closures ? Number(closures.stage_m || 0) : 0,
        travelMode: activeMode,
        allowVehicle: activeMode === 'vehicle',
      }

      try {
        if (activeMode === 'vehicle') {
          const res = await workerCall<WorkerRouteView>('route', {
            ...basePayload,
            wellLitSafe: false,
            stepFree: false,
            profile: 'fastest',
          })
          if (seq !== routeSeqRef.current) return
          setCitizenRoute(res)
          setCitizenRouteFastest(null)
          setCitizenRouteStepFree(null)
          setCitizenRouteSafetyProxy(null)
          return
        }

        const wantSafety = useWellLit || chosenProfile === 'safety_proxy' || chosenProfile === 'woman'
        const fastRes = await workerCall<WorkerRouteView>('route', {
          ...basePayload,
          wellLitSafe: false,
          stepFree: false,
          profile: 'fastest',
        })
        if (seq !== routeSeqRef.current) return
        setCitizenRouteFastest(fastRes)

        const stepRes = await workerCall<WorkerRouteView>('route', {
          ...basePayload,
          wellLitSafe: false,
          stepFree: true,
          profile: 'step_free',
        })
        if (seq !== routeSeqRef.current) return
        setCitizenRouteStepFree(stepRes)

        let safetyRes: WorkerRouteView | null = null
        if (wantSafety) {
          safetyRes = await workerCall<WorkerRouteView>('route', {
            ...basePayload,
            wellLitSafe: true,
            stepFree: false,
            profile: chosenProfile === 'woman' ? 'woman' : 'safety_proxy',
          })
          if (seq !== routeSeqRef.current) return
        }
        setCitizenRouteSafetyProxy(safetyRes)

        let activeResult: WorkerRouteView
        if (chosenProfile === 'step_free') {
          activeResult = stepRes
        } else if (chosenProfile === 'safety_proxy' && safetyRes) {
          activeResult = safetyRes
        } else if (chosenProfile === 'woman' && safetyRes) {
          activeResult = safetyRes
        } else if (
          chosenProfile === 'senior' ||
          chosenProfile === 'pregnant' ||
          chosenProfile === 'child' ||
          chosenProfile === 'wheelchair'
        ) {
          activeResult = await workerCall<WorkerRouteView>('route', {
            ...basePayload,
            profile: chosenProfile,
          })
          if (seq !== routeSeqRef.current) return
        } else {
          activeResult = fastRes
        }
        setCitizenRoute(activeResult)
      } catch (err: unknown) {
        if (seq !== routeSeqRef.current) return
        setCitizenRoute({
          found: false,
          reason: err instanceof Error ? err.message : String(err),
        })
      }
    },
    [
      activeProfile,
      cityId,
      citizenFacType,
      citizenStepFree,
      citizenWellLit,
      closures,
      loadOfflinePack,
      localBlockedIds,
      localCrowdedIds,
      localDarkIds,
      packInfo?.cityId,
      packStatus,
      travelMode,
      workerCall,
    ],
  )

  useEffect(() => {
    const onPop = () => setMode(readModeFromPath())
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  useEffect(() => {
    document.title = mode === 'admin' ? 'ANVEXA · Command Planner' : 'ANVEXA · Survival Mobility'
    document.documentElement.lang = lang
  }, [lang, mode])

  const switchMode = (next: AppMode) => {
    const targetPath = next === 'admin' ? '/admin' : '/'
    if (window.location.pathname !== targetPath) {
      window.history.pushState({}, '', targetPath)
    }
    setMode(next)
    setPanelCollapsed(false)
    setMarkBlockMode(false)
  }

  useEffect(() => {
    const ctrl = new AbortController()
    fetchCities(ctrl.signal)
      .then((list) => {
        if (ctrl.signal.aborted) return
        setCities(list)
        if (list.length > 0) setCityId(list[0].id)
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
        setError(String(err))
      })
    return () => {
      ctrl.abort()
    }
  }, [])

  const refreshCitizen = useCallback(async (id: string, silent = false) => {
    if (!id) return
    if (silent && refreshInFlightRef.current) return
    refreshAbortRef.current?.abort()
    const ctrl = new AbortController()
    refreshAbortRef.current = ctrl
    refreshInFlightRef.current = true
    try {
      const data = await fetchCitizenClosures(id, ctrl.signal)
      if (ctrl.signal.aborted || activeCityIdRef.current !== id) return
      setClosures(data)
      setLastSyncedAt(data.published_at ? fmtClockLocal(data.published_at) : null)
    } catch (err: unknown) {
      if (ctrl.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
      if (!silent) {
        showToast(`Refresh failed: ${err instanceof Error ? err.message : String(err)}`, 'error')
      }
    } finally {
      if (refreshAbortRef.current === ctrl) {
        refreshInFlightRef.current = false
      }
    }
  }, [showToast])

  useEffect(() => {
    if (!cityId) return
    const ctrl = new AbortController()
    setError(null)
    setBlockedBridgeIds([])
    setOverrideOpenBridgeIds([])
    setPendingBridgeId(null)
    setBlockedStationIds([])
    setBlockedRoutePatternIds([])
    setActivePresetId(null)
    setCapacityAware(false)
    setTransitData(null)
    setSmsReports([])
    setLocalBlockedIds(loadLocalBlocks(cityId))
    setLocalCrowdedIds([])
    setLocalDarkIds([])
    setClosures(null)
    setLastSyncedAt(null)
    lastPublishedRef.current = null
    lastRoutedPubAtRef.current = null
    lastRedZoneRef.current = null
    refreshAbortRef.current?.abort()
    refreshInFlightRef.current = false
    setPendingHelpQueue(loadPendingHelp(cityId))
    setCitizenCondition('safe')
    setConditionStatus({ state: 'idle', msg: '' })
    setCitizenOrigin(null)
    setCitizenRoute(null)
    setCitizenRouteFastest(null)
    setCitizenRouteStepFree(null)
    setCitizenRouteSafetyProxy(null)
    customRouteAbortRef.current?.abort()
    setCustomFrom(null)
    setCustomTo(null)
    setMapTapTarget(null)
    setCustomRoute(null)
    setCustomRouteBusy(false)
    setCustomRouteError('')
    setPendingRedZoneConfirm(null)
    setConfirmedDestKey(null)
    confirmedDestKeyRef.current = null
    setActiveProfile('fastest')
    setMarkBlockMode(false)
    setPackStatus('idle')
    setPackInfo(null)
    setPackError('')
    setEvaluation(null)
    setRecovery(null)
    setBasemap(null)
    setPublishStatus(null)

    Promise.all([
      fetchCityBase(cityId, ctrl.signal),
      fetchCitizenClosures(cityId, ctrl.signal).catch(() => null),
    ])
      .then(([b, cl]) => {
        if (ctrl.signal.aborted) return
        setBase(b)
        if (cl) {
          setClosures(cl)
          setLastSyncedAt(cl.published_at ? fmtClockLocal(cl.published_at) : null)
        }
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
        setError(String(err))
      })

    // Optional ward polygon overlay from /basemap
    fetchCityBasemap(cityId, ctrl.signal)
      .then((bm) => {
        if (!ctrl.signal.aborted) setBasemap(bm)
      })
      .catch(() => {
        // basemap optional when Protomaps PMTiles is active
      })
    return () => {
      ctrl.abort()
    }
    // Only reset when cityId changes; liveMode refreshes criticality separately
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cityId, retrySeq])

  useEffect(() => {
    if (!cityId || mode !== 'admin') return
    const ctrl = new AbortController()
    fetchCriticality(cityId, liveMode, ctrl.signal)
      .then((crit) => {
        if (!ctrl.signal.aborted) setCriticality(crit)
      })
      .catch(() => {
        // keep prior criticality on transient error
      })
    return () => {
      ctrl.abort()
    }
  }, [cityId, liveMode, mode])

  // Load real Metro stations & bus corridors for Admin map click-pickers
  useEffect(() => {
    if (!cityId || mode !== 'admin') return
    const ctrl = new AbortController()
    fetchTransit(cityId, 80, ctrl.signal)
      .then((data) => {
        if (!ctrl.signal.aborted) setTransitData(data)
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return
        if (!ctrl.signal.aborted) setTransitData(null)
      })
    return () => {
      ctrl.abort()
    }
  }, [cityId, mode, isOnline, retrySeq])

  // Track desktop breakpoint so CSS grid splitter only applies on lg+
  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return
    const mq = window.matchMedia('(min-width: 1024px)')
    const onChange = (e: MediaQueryListEvent) => setIsDesktop(e.matches)
    setIsDesktop(mq.matches)
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [])

  // Persist user's chosen sidebar width
  useEffect(() => {
    try {
      window.localStorage.setItem('anvexa_panel_width', String(panelWidth))
    } catch {
      // ignore storage errors
    }
  }, [panelWidth])

  // Pointer-drag resizing for the desktop sidebar split
  useEffect(() => {
    if (!isResizing) return
    const onMove = (e: PointerEvent) => {
      const container = mainRef.current
      if (!container) return
      const rect = container.getBoundingClientRect()
      const maxForViewport = Math.min(PANEL_MAX_PX, Math.max(PANEL_MIN_PX, Math.floor(rect.width - 360)))
      const raw = dockRight ? rect.right - e.clientX - 16 : e.clientX - rect.left - 16
      const clamped = Math.min(maxForViewport, Math.max(PANEL_MIN_PX, Math.round(raw)))
      setPanelWidth(clamped)
    }
    const onUp = () => setIsResizing(false)
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
    document.body.style.userSelect = 'none'
    document.body.style.cursor = 'col-resize'
    return () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      document.body.style.userSelect = ''
      document.body.style.cursor = ''
    }
  }, [dockRight, isResizing])

  // Flush queued offline citizen condition requests when back online (mutex + ID-based removal)
  const flushPendingHelp = useCallback(async (cid: string) => {
    if (flushingHelpRef.current) return
    const snapshot = loadPendingHelp(cid)
    if (snapshot.length === 0) return
    flushingHelpRef.current = true
    const sentIds = new Set<string>()
    try {
      for (const item of snapshot) {
        try {
          await submitCitizenHelpRequest(cid, {
            lat: item.lat,
            lon: item.lon,
            profile: item.profile,
            kind: item.kind,
            note: item.note,
            device_id: item.device_id,
          })
          sentIds.add(item.id)
        } catch {
          // keep failed item queued
        }
      }
      const latest = loadPendingHelp(cid)
      const remaining = latest.filter((it) => !sentIds.has(it.id))
      savePendingHelp(cid, remaining)
      if (activeCityIdRef.current === cid) {
        setPendingHelpQueue(remaining)
      }
      const sentCount = sentIds.size
      if (sentCount > 0 && activeCityIdRef.current === cid) {
        const msg =
          remaining.length === 0
            ? `Synced ${sentCount} queued condition update${sentCount === 1 ? '' : 's'} to Admin.`
            : `Synced ${sentCount}; ${remaining.length} still queued offline.`
        setConditionStatus({ state: remaining.length === 0 ? 'sent' : 'queued', msg })
        showToast(msg, remaining.length === 0 ? 'ok' : 'info')
      }
    } finally {
      flushingHelpRef.current = false
    }
  }, [showToast])

  useEffect(() => {
    if (!cityId) return
    const onOnline = () => {
      void flushPendingHelp(cityId)
    }
    window.addEventListener('online', onOnline)
    if (typeof navigator !== 'undefined' && navigator.onLine && loadPendingHelp(cityId).length > 0) {
      void flushPendingHelp(cityId)
    }
    return () => window.removeEventListener('online', onOnline)
  }, [cityId, flushPendingHelp])

  // Debounced (150ms) Admin evaluate + recover with AbortController
  useEffect(() => {
    if (!cityId || mode !== 'admin') return
    const timer = window.setTimeout(() => {
      abortRef.current?.abort()
      const ctrl = new AbortController()
      abortRef.current = ctrl
      setLoading(true)
      const effMode: 'live' | 'prebaked' =
        capacityAware || overrideOpenBridgeIds.length > 0 ? 'live' : liveMode
      Promise.all([
        evaluateCity(
          cityId,
          {
            discharge_cusecs: discharge,
            blocked_bridge_ids: blockedBridgeIds,
            override_open_bridge_ids: overrideOpenBridgeIds,
            blocked_station_ids: blockedStationIds,
            blocked_route_pattern_ids: blockedRoutePatternIds,
            preset_id: activePresetId ?? undefined,
            well_lit_safe: adminWellLit,
            step_free: adminStepFree,
            facility_type: adminFacType,
            mode: effMode,
            limit_s: 3600,
          },
          ctrl.signal,
        ),
        recoverCity(
          cityId,
          {
            discharge_cusecs: discharge,
            blocked_bridge_ids: blockedBridgeIds,
            override_open_bridge_ids: overrideOpenBridgeIds,
            blocked_station_ids: blockedStationIds,
            blocked_route_pattern_ids: blockedRoutePatternIds,
            preset_id: activePresetId ?? undefined,
            shuttle_k: shuttleK,
            facility_type: adminFacType,
            mode: effMode,
            capacity_aware: capacityAware,
          },
          ctrl.signal,
        ),
      ])
        .then(([ev, rec]) => {
          if (ctrl.signal.aborted) return
          setEvaluation(ev)
          setRecovery(rec)
          setError(null)
        })
        .catch((err: unknown) => {
          if (ctrl.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
          setError(String(err))
        })
        .finally(() => {
          if (!ctrl.signal.aborted) {
            setLoading(false)
            setPendingBridgeId(null)
          }
        })
    }, 150)

    return () => {
      window.clearTimeout(timer)
      abortRef.current?.abort()
    }
  }, [
    cityId,
    mode,
    discharge,
    blockedBridgeIds,
    overrideOpenBridgeIds,
    blockedStationIds,
    blockedRoutePatternIds,
    activePresetId,
    capacityAware,
    adminWellLit,
    adminStepFree,
    adminFacType,
    liveMode,
    shuttleK,
    base?.assumptions_hash,
    retrySeq,
  ])

  // Persist auto-sync toggle
  useEffect(() => {
    try {
      window.localStorage.setItem('anvexa_auto_sync', autoSync ? '1' : '0')
    } catch {
      // ignore storage errors
    }
  }, [autoSync])

  // Track online/offline state for live sync indicator
  useEffect(() => {
    const onOnline = () => setIsOnline(true)
    const onOffline = () => setIsOnline(false)
    window.addEventListener('online', onOnline)
    window.addEventListener('offline', onOffline)
    return () => {
      window.removeEventListener('online', onOnline)
      window.removeEventListener('offline', onOffline)
    }
  }, [])

  // Cross-tab BroadcastChannel for instant 0ms Admin -> Citizen tab sync
  useEffect(() => {
    if (typeof BroadcastChannel !== 'function') return
    const ch = new BroadcastChannel(SYNC_CHANNEL_NAME)
    syncChannelRef.current = ch
    ch.onmessage = (ev: MessageEvent<{ type?: string; cityId?: string }>) => {
      if (ev.data?.type === 'closures-updated' && ev.data.cityId === cityId) {
        void refreshCitizen(cityId, true)
      }
    }
    return () => {
      ch.close()
      syncChannelRef.current = null
    }
  }, [cityId, refreshCitizen])

  // Smart multi-device polling while Citizen tab is visible & online
  useEffect(() => {
    if (!cityId || mode !== 'citizen') return
    const poll = () => {
      if (document.visibilityState === 'visible' && navigator.onLine) {
        void refreshCitizen(cityId, true)
      }
    }
    const timer = window.setInterval(poll, CITIZEN_POLL_MS)
    const onVisible = () => {
      if (document.visibilityState === 'visible' && navigator.onLine) {
        void refreshCitizen(cityId, true)
      }
    }
    const onOnline = () => {
      void refreshCitizen(cityId, true)
    }
    document.addEventListener('visibilitychange', onVisible)
    window.addEventListener('online', onOnline)
    return () => {
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisible)
      window.removeEventListener('online', onOnline)
    }
  }, [cityId, mode, refreshCitizen])

  // Refresh citizen closures whenever switching back to citizen mode
  useEffect(() => {
    if (cityId && mode === 'citizen') {
      void refreshCitizen(cityId, true)
    }
  }, [cityId, mode, refreshCitizen])

  // Auto-recompute Citizen offline route whenever Admin publishes updated closures
  const lastPublishedRef = useRef<string | null>(null)
  useEffect(() => {
    const pubKey = closures?.published_at ?? null
    if (!pubKey) return
    if (lastPublishedRef.current === null) {
      lastPublishedRef.current = pubKey
      lastRoutedPubAtRef.current = pubKey
      return
    }
    const pubChanged = lastPublishedRef.current !== pubKey
    lastPublishedRef.current = pubKey
    setLastSyncedAt(fmtClockLocal(pubKey))
    if (mode === 'citizen' && (pubChanged || lastRoutedPubAtRef.current !== pubKey)) {
      lastRoutedPubAtRef.current = pubKey
      const closedCnt = closures?.closed_bridge_ids?.length ?? 0
      const customActive = Boolean(customFrom && customTo)
      if (citizenOrigin && !customActive) {
        void runCitizenRoute(citizenOrigin[0], citizenOrigin[1], citizenOriginSource)
        if (pubChanged) {
          showToast(
            `RED ALERT from Admin · ${closedCnt} closed · route updated.`,
            closedCnt > 0 ? 'error' : 'ok',
          )
        }
      } else if (pubChanged) {
        showToast(
          closedCnt > 0
            ? `RED ALERT from Admin · ${closedCnt} crossing(s) closed.`
            : 'Live update from Admin · all routes open.',
          closedCnt > 0 ? 'error' : 'ok',
        )
      }
    }
  }, [citizenOrigin, citizenOriginSource, closures?.closed_bridge_ids?.length, closures?.published_at, customFrom, customTo, mode, runCitizenRoute, showToast])

  const handleSelectPreset = useCallback((preset: PresetIndexItem) => {
    setActivePresetId(preset.id)
    setDischarge(preset.discharge_cusecs)
    setBlockedBridgeIds(preset.blocked_bridge_ids ?? [])
    setOverrideOpenBridgeIds([])
    setBlockedStationIds(preset.blocked_station_ids ?? [])
    setBlockedRoutePatternIds(preset.blocked_route_pattern_ids ?? [])
  }, [])

  const handleDischargeChange = (value: number) => {
    setActivePresetId(null)
    setOverrideOpenBridgeIds([])
    setDischarge(value)
  }

  const handleToggleBridge = (bridgeId: string) => {
    if (mode !== 'admin') return
    setActivePresetId(null)
    setPendingBridgeId(bridgeId)
    const evalClosed = evaluation?.blocked_bridge_ids ?? []
    const isCurrentlyClosed =
      blockedBridgeIds.includes(bridgeId) ||
      (evalClosed.includes(bridgeId) && !overrideOpenBridgeIds.includes(bridgeId))
    if (isCurrentlyClosed) {
      if (blockedBridgeIds.includes(bridgeId)) {
        setBlockedBridgeIds((prev) => prev.filter((id) => id !== bridgeId))
      } else {
        setOverrideOpenBridgeIds((prev) => (prev.includes(bridgeId) ? prev : [...prev, bridgeId]))
      }
    } else {
      if (overrideOpenBridgeIds.includes(bridgeId)) {
        setOverrideOpenBridgeIds((prev) => prev.filter((id) => id !== bridgeId))
      } else {
        setBlockedBridgeIds((prev) => (prev.includes(bridgeId) ? prev : [...prev, bridgeId]))
      }
    }
  }

  const handleSelectCondition = useCallback(
    async (kind: CitizenConditionKind) => {
      if (!base || !cityId) return
      const seq = ++conditionSeqRef.current
      setCitizenCondition(kind)
      const label =
        kind === 'emergency' ? 'Emergency' : kind === 'transport' ? 'Need Transport' : 'OK'
      setConditionStatus({
        state: 'sending',
        msg:
          kind === 'safe'
            ? 'Sending "OK / I\'m safe" status to Admin…'
            : `Linking "${label}" with your location to Admin…`,
      })

      let coords: [number, number] | null = citizenOrigin
      let locTag = citizenOriginSource === 'gps' ? 'GPS' : 'map pin'
      if (citizenOriginSource !== 'gps' && typeof navigator !== 'undefined' && navigator.geolocation) {
        const gpsCoords = await new Promise<[number, number] | null>((resolve) => {
          navigator.geolocation.getCurrentPosition(
            (pos) => resolve([pos.coords.longitude, pos.coords.latitude]),
            () => resolve(null),
            { enableHighAccuracy: true, timeout: 4000, maximumAge: 30000 },
          )
        })
        if (seq !== conditionSeqRef.current) return
        if (gpsCoords) {
          coords = gpsCoords
          locTag = 'GPS'
          setCitizenOrigin(gpsCoords)
          setCitizenOriginSource('gps')
        }
      }
      if (!coords) {
        coords = [base.city.center[0], base.city.center[1]]
        locTag = 'city center (tap map or GPS for exact pin)'
      }

      const [lon, lat] = coords
      const note =
        kind === 'emergency'
          ? 'Emergency help requested from Citizen view'
          : kind === 'transport'
            ? 'Transportation support requested from Citizen view'
            : 'Marked OK / safe'
      const deviceId = getOrCreateDeviceId()

      const enqueueOffline = () => {
        const item: PendingHelpItem = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          lat,
          lon,
          profile: activeProfile,
          kind,
          note,
          device_id: deviceId,
          created_at: new Date().toISOString(),
        }
        const nextQueue = [...loadPendingHelp(cityId), item].slice(-20)
        savePendingHelp(cityId, nextQueue)
        if (seq !== conditionSeqRef.current) return
        setPendingHelpQueue(nextQueue)
        const qMsg = `Saved offline (${lat.toFixed(4)}, ${lon.toFixed(4)}) — will sync when online, or tap Send via SMS.`
        setConditionStatus({ state: 'queued', msg: qMsg })
        showToast(qMsg, 'info')
      }

      if (!isOnline || (typeof navigator !== 'undefined' && !navigator.onLine)) {
        enqueueOffline()
        return
      }

      try {
        await submitCitizenHelpRequest(cityId, {
          lat,
          lon,
          profile: activeProfile,
          kind,
          note,
          device_id: deviceId,
        })
        if (seq !== conditionSeqRef.current) return
        const okMsg =
          kind === 'safe'
            ? `OK sent to Admin (${lat.toFixed(4)}, ${lon.toFixed(4)} · ${locTag}).`
            : `${label} sent to Admin (${lat.toFixed(4)}, ${lon.toFixed(4)} · ${locTag}).`
        setConditionStatus({ state: 'sent', msg: okMsg })
        showToast(okMsg, 'ok')
      } catch {
        enqueueOffline()
      }
    },
    [activeProfile, base, citizenOrigin, citizenOriginSource, cityId, isOnline, showToast],
  )

  const handleToggleStation = (stationId: string) => {
    if (mode !== 'admin') return
    setActivePresetId(null)
    setBlockedStationIds((prev) =>
      prev.includes(stationId) ? prev.filter((id) => id !== stationId) : [...prev, stationId],
    )
  }

  const handleToggleRoutePattern = (patternId: string) => {
    if (mode !== 'admin') return
    setActivePresetId(null)
    setBlockedRoutePatternIds((prev) =>
      prev.includes(patternId) ? prev.filter((id) => id !== patternId) : [...prev, patternId],
    )
  }

  const handleToggleLocalBlock = (bridgeId: string) => {
    const id = String(bridgeId)
    if (markReportMode === 'crowded') {
      const exists = localCrowdedIds.includes(id)
      const next = exists ? localCrowdedIds.filter((x) => x !== id) : [...localCrowdedIds, id]
      setLocalCrowdedIds(next)
      showToast(exists ? 'Removed local crowded flag.' : 'Marked crowded on this phone (offline).', 'ok')
      if (citizenOrigin) {
        void runCitizenRoute(citizenOrigin[0], citizenOrigin[1], citizenOriginSource, {
          localCrowded: next,
        })
      }
      return
    }
    if (markReportMode === 'dark') {
      const exists = localDarkIds.includes(id)
      const next = exists ? localDarkIds.filter((x) => x !== id) : [...localDarkIds, id]
      setLocalDarkIds(next)
      showToast(exists ? 'Removed local dark/unsafe flag.' : 'Marked dark/unsafe on this phone (offline).', 'ok')
      if (citizenOrigin) {
        void runCitizenRoute(citizenOrigin[0], citizenOrigin[1], citizenOriginSource, {
          localDark: next,
        })
      }
      return
    }
    const exists = localBlockedIds.includes(id)
    const next = exists ? localBlockedIds.filter((x) => x !== id) : [...localBlockedIds, id]
    setLocalBlockedIds(next)
    saveLocalBlocks(cityId, next)
    showToast(exists ? tr(lang, 'localBlockRemoved') : tr(lang, 'localBlockAdded'), 'ok')
    if (citizenOrigin) {
      void runCitizenRoute(citizenOrigin[0], citizenOrigin[1], citizenOriginSource, {
        localBlocks: next,
      })
    }
  }

  const handleClearLocalBlocks = () => {
    setLocalBlockedIds([])
    saveLocalBlocks(cityId, [])
    if (citizenOrigin) {
      void runCitizenRoute(citizenOrigin[0], citizenOrigin[1], citizenOriginSource, {
        localBlocks: [],
      })
    }
  }

  const handleClearLocalReports = () => {
    setLocalCrowdedIds([])
    setLocalDarkIds([])
    if (citizenOrigin) {
      void runCitizenRoute(citizenOrigin[0], citizenOrigin[1], citizenOriginSource, {
        localCrowded: [],
        localDark: [],
      })
    }
  }

  const handleSelectProfile = (profile: CitizenProfileId) => {
    setActiveProfile(profile)
    const nextStepFree =
      profile === 'step_free' ||
      profile === 'senior' ||
      profile === 'pregnant' ||
      profile === 'child' ||
      profile === 'wheelchair'
    const nextWellLit = profile === 'safety_proxy' || profile === 'woman'
    setCitizenStepFree(nextStepFree)
    setCitizenWellLit(nextWellLit)
    if (profile === 'fastest' && citizenRouteFastest) {
      setCitizenRoute(citizenRouteFastest)
      return
    }
    if (profile === 'step_free' && citizenRouteStepFree) {
      setCitizenRoute(citizenRouteStepFree)
      return
    }
    if (profile === 'safety_proxy' && citizenRouteSafetyProxy?.profile === 'safety_proxy') {
      setCitizenRoute(citizenRouteSafetyProxy)
      return
    }
    if (citizenOrigin) {
      void runCitizenRoute(citizenOrigin[0], citizenOrigin[1], citizenOriginSource, {
        profile,
        stepFree: nextStepFree,
        wellLit: nextWellLit,
      })
    }
  }

  const handleClearCustom = useCallback(() => {
    customRouteAbortRef.current?.abort()
    customRouteAbortRef.current = null
    setCustomFrom(null)
    setCustomTo(null)
    setMapTapTarget(null)
    setCustomRoute(null)
    setCustomRouteBusy(false)
    setCustomRouteError('')
    setPendingRedZoneConfirm(null)
    setConfirmedDestKey(null)
    confirmedDestKeyRef.current = null
  }, [])

  const runCustomRoute = useCallback(
    async (
      allowRedZoneOverride?: boolean,
      overrides?: { from?: SelectedPlace | null; to?: SelectedPlace | null },
    ) => {
      const originPlace = overrides && 'from' in overrides ? overrides.from : customFrom
      const destPlace = overrides && 'to' in overrides ? overrides.to : customTo
      if (mode !== 'citizen' || !cityId || !originPlace || !destPlace || !isOnline) {
        return
      }

      customRouteAbortRef.current?.abort()
      const ctrl = new AbortController()
      customRouteAbortRef.current = ctrl

      const activeKey = destKey(destPlace)
      const allowRedZone =
        allowRedZoneOverride ??
        (confirmedDestKeyRef.current !== null && confirmedDestKeyRef.current === activeKey)

      setCustomRouteBusy(true)
      setCustomRouteError('')

      try {
        const res = await requestCitizenPointRoute(
          cityId,
          {
            origin_lat: originPlace.lat,
            origin_lon: originPlace.lon,
            dest_lat: destPlace.lat,
            dest_lon: destPlace.lon,
            profile: activeProfile,
            travel_mode: travelMode,
            local_closed_way_ids: extractWayIds(localBlockedIds),
            local_crowded_way_ids: extractWayIds(localCrowdedIds),
            local_dark_way_ids: extractWayIds(localDarkIds),
            allow_red_zone: allowRedZone,
          },
          ctrl.signal,
        )
        if (ctrl.signal.aborted) return

        if (res.status === 'confirm_red_zone') {
          // Immediately clear stale route so citizen never sees an outdated line into a newly marked Red Zone
          setCustomRoute(null)
          if (res.red_zone_context) {
            setPendingRedZoneConfirm({
              context: res.red_zone_context,
              destName: destPlace.name,
            })
          } else {
            setPendingRedZoneConfirm(null)
          }
        } else {
          setPendingRedZoneConfirm(null)
          setCustomRoute(res)
          setCustomFrom((prev) =>
            prev && prev.in_red_zone !== res.origin_in_red_zone
              ? { ...prev, in_red_zone: res.origin_in_red_zone }
              : prev,
          )
          setCustomTo((prev) =>
            prev && prev.in_red_zone !== res.dest_in_red_zone
              ? { ...prev, in_red_zone: res.dest_in_red_zone }
              : prev,
          )
        }
      } catch (err: unknown) {
        if (ctrl.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
          return
        }
        setCustomRoute(null)
        setCustomRouteError(err instanceof Error ? err.message : String(err))
      } finally {
        if (!ctrl.signal.aborted) {
          setCustomRouteBusy(false)
        }
      }
    },
    [
      activeProfile,
      cityId,
      customFrom,
      customTo,
      isOnline,
      localBlockedIds,
      localCrowdedIds,
      localDarkIds,
      mode,
      travelMode,
    ],
  )

  // Keep confirmedDestKey ref aligned with state (prevents stale closures & double-fetch on Yes)
  useEffect(() => {
    confirmedDestKeyRef.current = confirmedDestKey
  }, [confirmedDestKey])

  // Invalidate prior red-zone confirmation when routing context or published closures change
  const lastConfirmCtxRef = useRef<string>('')
  useEffect(() => {
    const ctxKey = JSON.stringify([
      closures?.published_at ?? '',
      customFrom ? `${customFrom.lat.toFixed(4)},${customFrom.lon.toFixed(4)}` : '',
      activeProfile,
      travelMode,
      [...localBlockedIds].sort().join(','),
    ])
    if (lastConfirmCtxRef.current && lastConfirmCtxRef.current !== ctxKey) {
      setConfirmedDestKey(null)
      confirmedDestKeyRef.current = null
      setPendingRedZoneConfirm(null)
    }
    lastConfirmCtxRef.current = ctxKey
  }, [closures?.published_at, customFrom, activeProfile, travelMode, localBlockedIds])

  // Clear stale custom route immediately when endpoints change
  const lastCustomPairRef = useRef<string>('')
  useEffect(() => {
    const pairKey =
      customFrom && customTo
        ? `${customFrom.lat.toFixed(5)},${customFrom.lon.toFixed(5)}->${customTo.lat.toFixed(5)},${customTo.lon.toFixed(5)}`
        : ''
    if (lastCustomPairRef.current && lastCustomPairRef.current !== pairKey) {
      setCustomRoute(null)
    }
    lastCustomPairRef.current = pairKey
  }, [customFrom, customTo])

  // Automatically evaluate/re-evaluate custom From->To route on inputs, flags, mode, profile, or published closures
  useEffect(() => {
    if (mode !== 'citizen' || !cityId || !customFrom || !customTo) {
      customRouteAbortRef.current?.abort()
      customRouteAbortRef.current = null
      setCustomRoute(null)
      setCustomRouteBusy(false)
      setCustomRouteError('')
      setPendingRedZoneConfirm(null)
      return
    }
    if (!isOnline) {
      customRouteAbortRef.current?.abort()
      customRouteAbortRef.current = null
      setCustomRoute(null)
      setCustomRouteBusy(false)
      return
    }
    void runCustomRoute()
  }, [
    mode,
    cityId,
    customFrom,
    customTo,
    activeProfile,
    travelMode,
    localBlockedIds,
    localCrowdedIds,
    localDarkIds,
    closures?.published_at,
    isOnline,
    runCustomRoute,
  ])

  const handleSelectCustomFrom = useCallback((place: SelectedPlace | null) => {
    setMapTapTarget(null)
    setCustomFrom(place)
    if (!place) {
      customRouteAbortRef.current?.abort()
      setCustomRoute(null)
      setCustomRouteError('')
      setPendingRedZoneConfirm(null)
    }
  }, [])

  const handleSelectCustomTo = useCallback((place: SelectedPlace | null) => {
    setMapTapTarget(null)
    setCustomTo(place)
    setConfirmedDestKey(null)
    confirmedDestKeyRef.current = null
    setPendingRedZoneConfirm(null)
    if (!place) {
      customRouteAbortRef.current?.abort()
      setCustomRoute(null)
      setCustomRouteError('')
    }
  }, [])

  const handleSwapCustom = useCallback(() => {
    setMapTapTarget(null)
    const prevFrom = customFrom
    const prevTo = customTo
    setCustomFrom(prevTo)
    setCustomTo(prevFrom)
    setConfirmedDestKey(null)
    confirmedDestKeyRef.current = null
    setPendingRedZoneConfirm(null)
  }, [customFrom, customTo])

  const handleUseGpsFrom = useCallback(() => {
    if (!navigator.geolocation) {
      showToast(tr(lang, 'gpsUnavailable'), 'error')
      return
    }
    setMapTapTarget(null)
    const reqId = ++gpsSeqRef.current
    setGpsBusy(true)
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        if (reqId !== gpsSeqRef.current) return
        setGpsBusy(false)
        const { longitude: lon, latitude: lat, accuracy } = pos.coords
        setCustomFrom({
          name: 'My GPS location',
          lat,
          lon,
          source: 'gps',
        })
        handleFocusTarget(lon, lat, 14)
        showToast(`GPS locked (±${Math.round(accuracy || 0)} m).`, 'ok')
      },
      (err) => {
        if (reqId !== gpsSeqRef.current) return
        setGpsBusy(false)
        if (err.code === 1) showToast(tr(lang, 'gpsDenied'), 'error')
        else if (err.code === 3) showToast(tr(lang, 'gpsTimeout'), 'error')
        else showToast(tr(lang, 'gpsError'), 'error')
      },
      { enableHighAccuracy: true, timeout: 10000, maximumAge: 15000 },
    )
  }, [handleFocusTarget, lang, showToast])

  const handleNearestShelter = useCallback(() => {
    const originCoords: [number, number] | null =
      citizenOrigin ?? (customFrom ? [customFrom.lon, customFrom.lat] : null)
    const originSrc: 'tap' | 'gps' = citizenOrigin
      ? citizenOriginSource
      : customFrom?.source === 'gps'
        ? 'gps'
        : 'tap'
    handleClearCustom()
    setCitizenFacType('shelter')
    if (originCoords) {
      void runCitizenRoute(originCoords[0], originCoords[1], originSrc, {
        facType: 'shelter',
      })
    }
  }, [citizenOrigin, citizenOriginSource, customFrom, handleClearCustom, runCitizenRoute])

  const handleUseGps = () => {
    if (!navigator.geolocation) {
      showToast(tr(lang, 'gpsUnavailable'), 'error')
      return
    }
    handleClearCustom()
    const reqId = ++gpsSeqRef.current
    setGpsBusy(true)
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        if (reqId !== gpsSeqRef.current) return
        setGpsBusy(false)
        const { longitude: lon, latitude: lat, accuracy } = pos.coords
        handleFocusTarget(lon, lat, 14)
        showToast(`GPS locked (±${Math.round(accuracy || 0)} m).`, 'ok')
        void runCitizenRoute(lon, lat, 'gps')
      },
      (err) => {
        if (reqId !== gpsSeqRef.current) return
        setGpsBusy(false)
        if (err.code === 1) showToast(tr(lang, 'gpsDenied'), 'error')
        else if (err.code === 3) showToast(tr(lang, 'gpsTimeout'), 'error')
        else showToast(tr(lang, 'gpsError'), 'error')
      },
      { enableHighAccuracy: true, timeout: 10000, maximumAge: 15000 },
    )
  }

  const handleSaveAssumptions = async (patch: Record<string, unknown>, tokenArg: string) => {
    if (!cityId) return
    const effectiveToken = tokenArg.trim() || adminToken.trim() || lastAdminTokenRef.current
    const res = await updateAssumptions(cityId, patch, effectiveToken)
    if (effectiveToken) {
      lastAdminTokenRef.current = effectiveToken
      handleAdminTokenChange(effectiveToken)
    }
    setBase((prev) =>
      prev ? { ...prev, assumptions: res.assumptions, assumptions_hash: res.assumptions_hash } : prev,
    )
    showToast('Assumptions saved & hash recomputed.', 'ok')
  }

  const publishScenario = useCallback(
    async (advisoryNote: string, tokenArg: string, isAuto: boolean) => {
      if (!cityId || !evaluation) return
      const effectiveToken = tokenArg.trim() || adminToken.trim() || lastAdminTokenRef.current
      const effectiveNote = isAuto
        ? (lastAdvisoryNoteRef.current || closures?.advisory_note || '')
        : advisoryNote
      if (!isAuto) {
        lastAdvisoryNoteRef.current = advisoryNote
      }
      if (isAuto) {
        if (autoSyncBusyRef.current) return
        autoSyncBusyRef.current = true
        setAutoSyncing(true)
      } else {
        setPublishStatus(null)
      }
      try {
        const cutOffHexIds = evaluation.cut_off_hexes.map((h) => h.hex_id)
        const cutOffWards = [...new Set(evaluation.cut_off_hexes.map((h) => h.ward).filter(Boolean))]
        const res = await publishClosures(
          cityId,
          {
            discharge_cusecs: evaluation.discharge_cusecs,
            stage_m: evaluation.stage_m,
            blocked_bridge_ids: evaluation.blocked_bridge_ids,
            override_open_bridge_ids: overrideOpenBridgeIds,
            blocked_edge_ids: [],
            blocked_station_ids: evaluation.blocked_station_ids ?? blockedStationIds,
            blocked_route_pattern_ids: evaluation.blocked_route_pattern_ids ?? blockedRoutePatternIds,
            preset_id: evaluation?.preset_id ?? activePresetId ?? undefined,
            approved_shuttles: recovery?.selected_shuttles ?? [],
            advisory_note: effectiveNote,
            cut_off_hex_ids: cutOffHexIds,
            cut_off_wards: cutOffWards,
          },
          effectiveToken,
        )
        if (effectiveToken) {
          lastAdminTokenRef.current = effectiveToken
          handleAdminTokenChange(effectiveToken)
        }
        setAutoSyncError(null)
        setLastSyncedAt(fmtClockLocal(res.published_at))
        if (!isAuto) {
          setPublishStatus({
            msg: `Published ${res.closure_count} closure(s), ${res.shuttle_count} shuttle(s) at ${res.published_at.slice(11, 19)} UTC.`,
            isErr: false,
          })
        }
        await refreshCitizen(cityId, true)
        try {
          syncChannelRef.current?.postMessage({
            type: 'closures-updated',
            cityId,
            publishedAt: res.published_at,
            closureCount: res.closure_count,
          })
        } catch {
          // BroadcastChannel optional
        }
      } catch (err: unknown) {
        const message = err instanceof Error ? err.message : String(err)
        if (isAuto) {
          if (/401|503|token|auth/i.test(message)) {
            setAutoSyncError('Admin token needed to auto-sync — enter token in Publish drawer.')
          } else {
            setAutoSyncError(`Auto-sync paused: ${message}`)
          }
        } else {
          setPublishStatus({
            msg: `Publish failed: ${message}`,
            isErr: true,
          })
        }
      } finally {
        if (isAuto) {
          autoSyncBusyRef.current = false
          setAutoSyncing(false)
        }
      }
    },
    [
      activePresetId,
      adminToken,
      blockedRoutePatternIds,
      blockedStationIds,
      cityId,
      closures?.advisory_note,
      evaluation,
      handleAdminTokenChange,
      overrideOpenBridgeIds,
      recovery?.selected_shuttles,
      refreshCitizen,
    ],
  )

  const handlePublish = async (advisoryNote: string, adminToken: string) => {
    await publishScenario(advisoryNote, adminToken, false)
  }

  // Compute exact Admin draft vs Citizen published signatures so EVERY change syncs
  const adminDraftSig =
    evaluation && mode === 'admin'
      ? buildScenarioSignature({
          discharge_cusecs: evaluation.discharge_cusecs,
          blocked_bridge_ids: evaluation.blocked_bridge_ids,
          override_open_bridge_ids: overrideOpenBridgeIds,
          blocked_station_ids: evaluation.blocked_station_ids ?? blockedStationIds,
          blocked_route_pattern_ids: evaluation.blocked_route_pattern_ids ?? blockedRoutePatternIds,
          shuttle_ids: (recovery?.selected_shuttles ?? []).map((s) => s.shuttle_id),
          cut_off_hex_ids: evaluation.cut_off_hexes.map((h) => h.hex_id),
          preset_id: evaluation.preset_id ?? activePresetId ?? null,
          assumptions_hash: evaluation.assumptions_hash,
        })
      : null

  const citizenPublishedSig = closures?.published_at
    ? buildScenarioSignature({
        discharge_cusecs: closures.discharge_cusecs,
        blocked_bridge_ids: closures.closed_bridge_ids,
        override_open_bridge_ids: closures.override_open_bridge_ids,
        blocked_station_ids: closures.blocked_station_ids,
        blocked_route_pattern_ids: closures.blocked_route_pattern_ids,
        shuttle_ids: (closures.approved_shuttles ?? []).map((s) => s.shuttle_id),
        cut_off_hex_ids: closures.cut_off_hex_ids,
        preset_id: closures.preset_id ?? null,
        assumptions_hash: closures.assumptions_hash,
      })
    : null

  const isSyncedWithCitizen = Boolean(
    adminDraftSig && citizenPublishedSig && adminDraftSig === citizenPublishedSig,
  )

  // Auto-sync every Admin change straight to Citizen view (debounced 250ms, paused on error/missing eval)
  useEffect(() => {
    if (mode !== 'admin' || !autoSync || !evaluation || !adminDraftSig || loading || error) return
    if (adminDraftSig === citizenPublishedSig) return
    if (autoSyncError) return
    const timer = window.setTimeout(() => {
      void publishScenario('', '', true)
    }, 250)
    return () => window.clearTimeout(timer)
  }, [adminDraftSig, autoSync, autoSyncError, citizenPublishedSig, error, evaluation, loading, mode, publishScenario])

  const cutOffHexIds = closures?.cut_off_hex_ids ?? []
  const activeRedZone: { hexId: string; ward: string } | null = (() => {
    const checkCoords: [number, number] | null =
      citizenOrigin ?? (customFrom ? [customFrom.lon, customFrom.lat] : null)
    if (!base || !checkCoords || cutOffHexIds.length === 0) return null
    const cutSet = new Set(cutOffHexIds)
    for (const hx of base.hexes) {
      if (!cutSet.has(hx.hex_id)) continue
      if (isPointInPolygon(checkCoords, hx.polygon)) {
        return { hexId: hx.hex_id, ward: hx.ward || 'Flooded area' }
      }
    }
    return null
  })()

  // Alert citizen immediately if their current pin/GPS enters a red cut-off zone
  const lastRedZoneRef = useRef<string | null>(null)
  useEffect(() => {
    if (mode !== 'citizen') {
      lastRedZoneRef.current = null
      return
    }
    const key = activeRedZone ? activeRedZone.hexId : null
    if (key && key !== lastRedZoneRef.current) {
      showToast(
        `Alert: Your area (${activeRedZone!.ward}) is marked as a red cut-off zone by Admin.`,
        'error',
      )
    }
    lastRedZoneRef.current = key
  }, [activeRedZone, mode, showToast])

  const activeClosedIds =
    mode === 'admin'
      ? evaluation?.blocked_bridge_ids ?? blockedBridgeIds
      : closures?.closed_bridge_ids ?? []
  const activeShuttles =
    mode === 'admin'
      ? recovery?.selected_shuttles ?? []
      : closures?.approved_shuttles ?? []
  const activeCrowdedCorridors =
    mode === 'admin'
      ? (evaluation?.crowded_corridors && evaluation.crowded_corridors.length > 0
          ? evaluation.crowded_corridors
          : recovery?.crowded_corridors) ?? []
      : []
  const activeShortTurnDetours =
    mode === 'admin' ? recovery?.short_turn_detour_coords ?? [] : []
  const activeFacilityType: FacilityQuery = mode === 'admin' ? adminFacType : citizenFacType
  const unreachableFacilityIds =
    mode === 'admin' && evaluation
      ? evaluation.unreachable_facilities.map((u) => u.facility_id)
      : []
  const localFlagTotal = localBlockedIds.length + localCrowdedIds.length + localDarkIds.length
  const hasAlert = Boolean(closures?.has_published_alert)
  const metroClosed =
    (closures?.underground_metro_closed && closures.underground_metro_closed.length > 0
      ? closures.underground_metro_closed
      : base?.underground_metro_closed) ?? []
  const presetShortNames: Record<string, string> = {
    flood_40k: 'Flood 40k',
    critical_bridges: 'Critical Bridges',
    metro_outage: 'Metro Outage',
    combined_hub_bridge: 'Combined Hub+Bridge',
  }
  const advisoryBadgeLabel =
    mode === 'admin'
      ? (activePresetId ? presetShortNames[activePresetId] : undefined) ||
        evaluation?.scenario_label
          ?.replace(/^\[[^\]]+\]\s*/i, '')
          .split('(')[0]
          .split('·')[0]
          .trim() ||
        `${Math.round(discharge / 1000)}k cusecs`
      : hasAlert
        ? `RED ALERT · ${closures?.closed_bridge_ids.length ?? 0} closed${cutOffHexIds.length > 0 ? ` · ${cutOffHexIds.length} zones` : ''}`
        : 'All open'
  const smsPayload = base
    ? buildCitizenSmsPayload({
        base,
        activeProfile,
        citizenRoute,
        originCoords: citizenOrigin,
        markBlockMode,
        markReportMode,
        helpKind: smsHelpKind,
        helpNote: smsHelpNote,
      })
    : { body: '', href: 'sms:' }
  const riderList = getRiderMeta(lang)
  const activeRider =
    riderList.find(
      (r) =>
        r.id === activeProfile ||
        (r.id === 'woman' && activeProfile === 'safety_proxy') ||
        (r.id === 'wheelchair' && activeProfile === 'step_free'),
    ) ?? riderList[0]
  const tf = base?.tag_coverage?.tag_fraction
  const observedItems = [
    { key: 'lit', val: fmtPctFrac(tf?.lit) },
    { key: 'wheelchair', val: fmtPctFrac(tf?.wheelchair) },
    { key: 'surface', val: fmtPctFrac(tf?.surface) },
    { key: 'incline', val: fmtPctFrac(tf?.incline) },
  ].filter((x): x is { key: string; val: string } => x.val !== null)
  const scheduleLabel =
    lang === 'en'
      ? cleanScheduleLabel(
          closures?.schedule_label ?? base?.schedule_label,
          tr(lang, 'offlineSchedule'),
        )
      : tr(lang, 'offlineSchedule')

  const mainGridClass = panelCollapsed
    ? 'flex-1 min-h-0 flex flex-col gap-2.5 p-2.5 sm:gap-3 sm:p-4 lg:overflow-hidden'
    : 'flex-1 min-h-0 grid grid-cols-1 gap-2.5 p-2.5 sm:gap-3 sm:p-4 lg:gap-0 lg:overflow-hidden'

  const mainGridStyle =
    !panelCollapsed && isDesktop
      ? {
          gridTemplateColumns: dockRight
            ? `minmax(0,1fr) 14px ${panelWidth}px`
            : `${panelWidth}px 14px minmax(0,1fr)`,
        }
      : undefined

  return (
    <div className="flex min-h-dvh lg:h-dvh flex-col bg-surface text-ink lg:overflow-hidden overflow-x-clip">
      {/* Authoritative deep-forest header with signature signal-yellow bottom rule */}
      <header className="relative z-20 flex flex-wrap items-center justify-between gap-2 border-b-4 border-signal bg-forest px-2.5 py-2 text-paper sm:px-5 lg:grid lg:grid-cols-[1fr_auto_1fr] lg:px-6 lg:py-2.5 shrink-0">
        <a
          href="/"
          onClick={(e) => {
            if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
            e.preventDefault()
            switchMode('citizen')
          }}
          className="inline-flex min-h-9 w-fit min-w-0 items-center gap-2 rounded-md sm:min-h-10 sm:gap-2.5"
        >
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md bg-signal text-forest sm:h-10 sm:w-10">
            <CivicIcon name="bridge" size={20} strokeWidth={2} />
          </span>
          <span className="min-w-0">
            <strong className="flex items-center gap-1.5 text-[16px] leading-none font-black tracking-[.06em] sm:text-[20px]">
              ANVEXA
              <span className="hidden min-[400px]:inline-block rounded-sm border border-[#657b6f] bg-teal/60 px-1.5 py-0.5 text-[9px] font-bold tracking-wider text-signal">
                SC-1
              </span>
            </strong>
            <span className="mt-0.5 hidden text-[11.5px] leading-tight text-[#d7e5d9] min-[520px]:block">
              Survival mobility · Offline-first
            </span>
          </span>
        </a>

        <nav
          role="tablist"
          aria-label="Product views"
          className="order-3 w-full sm:w-auto sm:order-none lg:justify-self-center"
        >
          <div className="grid grid-cols-2 sm:flex w-full sm:w-fit gap-1 rounded-lg border border-[#657b6f] p-0.5">
            {(
              [
                ['citizen', 'map', 'Citizen'],
                ['admin', 'grid', 'Admin Planner'],
              ] as const
            ).map(([m, icon, label]) => {
              const active = mode === m
              return (
                <a
                  key={m}
                  href={m === 'admin' ? '/admin' : '/'}
                  role="tab"
                  aria-selected={active}
                  aria-current={active ? 'page' : undefined}
                  onClick={(e) => {
                    if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
                    e.preventDefault()
                    switchMode(m)
                  }}
                  className={`flex min-h-9 items-center justify-center gap-1.5 rounded-md px-2.5 text-[12.5px] sm:text-[13px] font-bold transition sm:px-4 whitespace-nowrap ${
                    active ? 'bg-signal text-forest' : 'text-paper hover:bg-teal'
                  }`}
                >
                  <CivicIcon name={icon} size={15} />
                  <span>{label}</span>
                </a>
              )
            })}
          </div>
        </nav>

        <div className="flex items-center justify-end gap-1.5 sm:gap-2">
          {cities.length > 0 && (
            <select
              aria-label="Select city"
              value={cityId}
              onChange={(e) => setCityId(e.target.value)}
              className="min-h-9 max-w-[106px] sm:max-w-[150px] rounded-md border border-[#657b6f] bg-forest px-1.5 sm:px-2 text-[11.5px] sm:text-[12px] font-bold text-paper hover:bg-teal/60 cursor-pointer"
            >
              {cities.map((c) => (
                <option key={c.id} value={c.id} className="bg-forest text-paper">
                  {c.name} ({c.data_mode})
                </option>
              ))}
            </select>
          )}

          {mode === 'citizen' && (
            <button
              type="button"
              onClick={() => setModalKind('pack')}
              className="hidden lg:inline-flex min-h-9 items-center gap-1.5 rounded-md px-2.5 text-[12px] font-bold text-paper hover:bg-teal cursor-pointer whitespace-nowrap"
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  packStatus === 'ready' ? 'bg-signal' : 'bg-[#8ba396]'
                }`}
                aria-hidden="true"
              />
              <span>
                {packStatus === 'ready' && packInfo
                  ? `${packInfo.totalMb} MB`
                  : 'Offline pack'}
              </span>
            </button>
          )}

          <label className="flex min-h-9 items-center gap-1 rounded-md border border-[#657b6f] bg-forest px-1.5 sm:px-2 text-[11.5px] sm:text-[12px] font-bold text-paper">
            <CivicIcon name="globe" size={14} />
            <select
              className="min-h-9 max-w-[58px] sm:max-w-[72px] cursor-pointer bg-forest text-paper focus:outline-none"
              aria-label="Language"
              value={lang}
              onChange={(e) => setLang(e.target.value as Language)}
            >
              <option value="en" className="bg-forest text-paper">EN</option>
              <option value="hi" className="bg-forest text-paper">हिन्दी</option>
              <option value="mr" className="bg-forest text-paper">मराठी</option>
            </select>
          </label>
        </div>
      </header>

      {error && (
        <div className="flex items-center justify-between gap-2 border-b border-hazard-line bg-hazard-soft px-4 py-1.5 text-[12px] font-semibold text-hazard shrink-0">
          <span className="min-w-0 truncate">API notice: {error}</span>
          <button
            type="button"
            onClick={() => {
              resetApiCircuitBreaker()
              setError(null)
              setAutoSyncError(null)
              setRetrySeq((n) => n + 1)
            }}
            className="shrink-0 rounded border border-hazard-line bg-paper px-2 py-0.5 text-[11px] font-bold text-hazard hover:bg-[#fbe5e9] cursor-pointer"
          >
            Retry
          </button>
        </div>
      )}

      {/* Main Civic Atlas Workspace */}
      <main ref={mainRef} className={mainGridClass} style={mainGridStyle}>
        {base ? (
          <>
            {mode === 'citizen' && !panelCollapsed ? (
              <CitizenPanel
                base={base}
                closures={closures}
                lang={lang}
                selectedType={citizenFacType}
                onSelectType={(ft) => {
                  const fallbackOrigin: [number, number] | null =
                    citizenOrigin ?? (customFrom ? [customFrom.lon, customFrom.lat] : null)
                  const fallbackSrc: 'tap' | 'gps' = citizenOrigin
                    ? citizenOriginSource
                    : customFrom?.source === 'gps'
                      ? 'gps'
                      : 'tap'
                  handleClearCustom()
                  setCitizenFacType(ft)
                  if (fallbackOrigin) {
                    void runCitizenRoute(fallbackOrigin[0], fallbackOrigin[1], fallbackSrc, {
                      facType: ft,
                    })
                  }
                }}
                wellLitSafe={citizenWellLit}
                onWellLitSafeChange={(v) => {
                  setCitizenWellLit(v)
                  if (citizenOrigin) {
                    void runCitizenRoute(citizenOrigin[0], citizenOrigin[1], citizenOriginSource, {
                      wellLit: v,
                      profile:
                        v
                          ? 'safety_proxy'
                          : activeProfile === 'safety_proxy'
                            ? 'fastest'
                            : activeProfile,
                    })
                  }
                }}
                stepFree={citizenStepFree}
                onStepFreeChange={(v) => {
                  setCitizenStepFree(v)
                  if (v) setActiveProfile('step_free')
                  else if (activeProfile === 'step_free') setActiveProfile('fastest')
                  if (citizenOrigin) {
                    void runCitizenRoute(citizenOrigin[0], citizenOrigin[1], citizenOriginSource, {
                      stepFree: v,
                      profile: v ? 'step_free' : 'fastest',
                    })
                  }
                }}
                activeProfile={activeProfile}
                onSelectProfile={handleSelectProfile}
                travelMode={travelMode}
                onTravelModeChange={(tm) => {
                  setTravelMode(tm)
                  if (citizenOrigin) {
                    void runCitizenRoute(citizenOrigin[0], citizenOrigin[1], citizenOriginSource, {
                      tMode: tm,
                    })
                  }
                }}
                packStatus={packStatus}
                packInfo={packInfo}
                packError={packError}
                onLoadPack={(checkUpdate) => {
                  void loadOfflinePack(base.city.id, checkUpdate)
                }}
                gpsBusy={gpsBusy}
                onUseGps={handleUseGps}
                originSource={citizenOriginSource}
                originCoords={citizenOrigin}
                markBlockMode={markBlockMode}
                onToggleMarkBlockMode={() => setMarkBlockMode((v) => !v)}
                markReportMode={markReportMode}
                onSelectMarkReportMode={setMarkReportMode}
                localBlockedIds={localBlockedIds}
                localCrowdedIds={localCrowdedIds}
                localDarkIds={localDarkIds}
                onClearLocalBlocks={handleClearLocalBlocks}
                onClearLocalReports={handleClearLocalReports}
                citizenRoute={citizenRoute}
                citizenRouteFastest={citizenRouteFastest}
                citizenRouteStepFree={citizenRouteStepFree}
                citizenRouteSafetyProxy={citizenRouteSafetyProxy}
                onSelectFacility={(lon, lat) => handleFocusTarget(lon, lat, 14.5)}
                onRefresh={() => void refreshCitizen(base.city.id)}
                dockRight={dockRight}
                onToggleDock={() => setDockRight((v) => !v)}
                onCollapse={() => setPanelCollapsed(true)}
                onOpenNotes={() => setModalKind('notes')}
                onOpenFlag={() => setModalKind('flag')}
                onOpenPack={() => setModalKind('pack')}
                onOpenAdvisory={() => setModalKind('advisory')}
                citizenCondition={citizenCondition}
                conditionStatus={conditionStatus}
                pendingHelpCount={pendingHelpQueue.length}
                onSelectCondition={(k) => void handleSelectCondition(k)}
                onOpenConditionSms={(k) => {
                  setSmsHelpKind(k === 'emergency' ? 'EMERGENCY' : 'TRANSPORT')
                  setCopiedSms(false)
                  setCopySmsErr(false)
                  setModalKind('sms')
                }}
                isOnline={isOnline}
                lastSyncedAt={lastSyncedAt}
                activeRedZone={activeRedZone}
                cutOffZoneCount={cutOffHexIds.length}
                onTriggerEmergency={() => void handleSelectCondition('emergency')}
                customFrom={customFrom}
                customTo={customTo}
                customRoute={customRoute}
                customRouteBusy={customRouteBusy}
                customRouteError={customRouteError}
                mapTapTarget={mapTapTarget}
                onSelectCustomFrom={handleSelectCustomFrom}
                onSelectCustomTo={handleSelectCustomTo}
                onUseGpsFrom={handleUseGpsFrom}
                onSwapCustom={handleSwapCustom}
                onSetMapTapTarget={setMapTapTarget}
                onClearCustom={handleClearCustom}
                onNearestShelter={handleNearestShelter}
              />
            ) : mode === 'admin' && !panelCollapsed ? (
              <AdminPanel
                base={base}
                evaluation={evaluation}
                recovery={recovery}
                criticality={criticality}
                discharge={discharge}
                onDischargeChange={handleDischargeChange}
                shuttleK={shuttleK}
                onShuttleKChange={setShuttleK}
                blockedBridgeIds={blockedBridgeIds}
                overrideOpenBridgeIds={overrideOpenBridgeIds}
                pendingBridgeId={pendingBridgeId}
                onToggleBridge={handleToggleBridge}
                onResetBridges={() => {
                  setActivePresetId(null)
                  setBlockedBridgeIds([])
                }}
                onResetOverrides={() => {
                  setActivePresetId(null)
                  setOverrideOpenBridgeIds([])
                }}
                selectedFacilityType={adminFacType}
                onSelectFacilityType={(ft) => {
                  setActivePresetId(null)
                  setAdminFacType(ft)
                }}
                liveMode={liveMode}
                onLiveModeChange={setLiveMode}
                wellLitSafe={adminWellLit}
                onWellLitSafeChange={(v) => {
                  setActivePresetId(null)
                  setAdminWellLit(v)
                }}
                stepFree={adminStepFree}
                onStepFreeChange={(v) => {
                  setActivePresetId(null)
                  setAdminStepFree(v)
                }}
                isLoading={loading}
                onSaveAssumptions={handleSaveAssumptions}
                onPublish={handlePublish}
                publishStatus={publishStatus}
                onFocusTarget={handleFocusTarget}
                activePresetId={activePresetId}
                onSelectPreset={handleSelectPreset}
                capacityAware={capacityAware}
                onCapacityAwareChange={setCapacityAware}
                blockedStationIds={blockedStationIds}
                blockedRoutePatternIds={blockedRoutePatternIds}
                transit={transitData}
                onToggleStation={handleToggleStation}
                onToggleRoutePattern={handleToggleRoutePattern}
                onClearBlockedStations={() => {
                  setActivePresetId(null)
                  setBlockedStationIds([])
                }}
                onClearBlockedRoutePatterns={() => {
                  setActivePresetId(null)
                  setBlockedRoutePatternIds([])
                }}
                closures={closures}
                autoSync={autoSync}
                onToggleAutoSync={(val) => {
                  setAutoSync(val)
                  if (val) setAutoSyncError(null)
                }}
                autoSyncing={autoSyncing}
                autoSyncError={autoSyncError}
                isSyncedOverride={isSyncedWithCitizen}
                smsReportsProp={smsReports}
                onSmsReportsChange={(next) => setSmsReports(next)}
                adminToken={adminToken}
                onAdminTokenChange={handleAdminTokenChange}
                dockRight={dockRight}
                onToggleDock={() => setDockRight((v) => !v)}
                onCollapse={() => setPanelCollapsed(true)}
              />
            ) : null}

            {/* Adjustable Desktop Splitter Handle (drag to resize, double-click to reset) */}
            {!panelCollapsed && (
              <div
                role="separator"
                aria-orientation="vertical"
                aria-label="Resize side panel"
                aria-valuemin={PANEL_MIN_PX}
                aria-valuemax={PANEL_MAX_PX}
                aria-valuenow={panelWidth}
                tabIndex={0}
                title="Drag to resize panel (double-click to reset)"
                onPointerDown={(e) => {
                  e.preventDefault()
                  setIsResizing(true)
                }}
                onDoubleClick={() => setPanelWidth(PANEL_DEFAULT_PX)}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowLeft') {
                    e.preventDefault()
                    setPanelWidth((w) =>
                      Math.min(PANEL_MAX_PX, Math.max(PANEL_MIN_PX, w + (dockRight ? 20 : -20))),
                    )
                  } else if (e.key === 'ArrowRight') {
                    e.preventDefault()
                    setPanelWidth((w) =>
                      Math.min(PANEL_MAX_PX, Math.max(PANEL_MIN_PX, w + (dockRight ? -20 : 20))),
                    )
                  }
                }}
                className={`hidden lg:flex lg:order-2 items-center justify-center cursor-col-resize select-none group touch-none ${
                  isResizing ? 'bg-signal/40' : 'hover:bg-mint/70'
                } transition-colors rounded-sm`}
              >
                <span
                  aria-hidden="true"
                  className={`h-12 w-1 rounded-full transition-colors ${
                    isResizing ? 'bg-forest' : 'bg-line group-hover:bg-teal'
                  }`}
                />
              </div>
            )}

            {/* Right Workspace Column: Live MapLibre 2D Map + Signature Citizen Route Ticket */}
            <div
              className={`order-1 flex min-w-0 lg:min-h-0 flex-col gap-2.5 sm:gap-3 ${
                !panelCollapsed && dockRight ? 'lg:order-1' : 'lg:order-3'
              }`}
            >
              <div className="relative h-[46dvh] min-h-[290px] max-h-[460px] sm:h-[52dvh] sm:min-h-[360px] sm:max-h-[540px] lg:h-auto lg:max-h-none lg:flex-1 lg:min-h-0">
                <MapView
                  base={base}
                  basemap={basemap}
                  mode={mode}
                  lang={lang}
                  hexStatuses={mode === 'admin' ? evaluation?.all_hexes : undefined}
                  cutOffHexIds={mode === 'citizen' ? cutOffHexIds : undefined}
                  closedBridgeIds={activeClosedIds}
                  localBlockedIds={mode === 'citizen' ? localBlockedIds : []}
                  shuttles={activeShuttles}
                  crowdedCorridors={activeCrowdedCorridors}
                  shortTurnDetours={activeShortTurnDetours}
                  transit={mode === 'admin' ? transitData : null}
                  blockedStationIds={mode === 'admin' ? blockedStationIds : []}
                  blockedRoutePatternIds={mode === 'admin' ? blockedRoutePatternIds : []}
                  selectedFacilityType={activeFacilityType}
                  unreachableFacilityIds={unreachableFacilityIds}
                  citizenWellLit={citizenWellLit}
                  citizenStepFree={citizenStepFree}
                  citizenOrigin={citizenOrigin}
                  citizenOriginSource={citizenOriginSource}
                  citizenRoute={citizenRoute}
                  customFrom={customFrom}
                  customTo={customTo}
                  customRoute={customRoute}
                  mapTapTarget={mapTapTarget}
                  onCancelMapTap={() => setMapTapTarget(null)}
                  markBlockMode={markBlockMode}
                  markReportMode={markReportMode}
                  localFlagCount={localFlagTotal}
                  smsReports={mode === 'admin' ? smsReports : []}
                  advisoryLabel={advisoryBadgeLabel}
                  hasAdvisoryAlert={hasAlert}
                  onOpenAdvisory={() => setModalKind('advisory')}
                  onOpenFlag={() => setModalKind('flag')}
                  onCancelFlag={() => setMarkBlockMode(false)}
                  focusTarget={focusTarget}
                  toast={toast}
                  onToggleBridge={mode === 'admin' ? handleToggleBridge : undefined}
                  onToggleStation={mode === 'admin' ? handleToggleStation : undefined}
                  onToggleRoutePattern={mode === 'admin' ? handleToggleRoutePattern : undefined}
                  onToggleLocalBlock={mode === 'citizen' ? handleToggleLocalBlock : undefined}
                  onMarkBlockMiss={() => showToast(tr(lang, 'localBlockNoCrossing'), 'error')}
                  onMapTap={(lon, lat) => {
                    if (mapTapTarget === 'from' || mapTapTarget === 'to') {
                      const pinned: SelectedPlace = {
                        name: `Map pin (${lat.toFixed(4)}, ${lon.toFixed(4)})`,
                        lat,
                        lon,
                        source: 'tap',
                      }
                      if (mapTapTarget === 'from') {
                        setCustomFrom(pinned)
                      } else {
                        setCustomTo(pinned)
                        setConfirmedDestKey(null)
                        confirmedDestKeyRef.current = null
                        setPendingRedZoneConfirm(null)
                      }
                      setMapTapTarget(null)
                      return
                    }
                    handleClearCustom()
                    void runCitizenRoute(lon, lat, 'tap')
                  }}
                />

                {/* Restore collapsed sidebar pill (Citizen & Admin) */}
                {panelCollapsed && (
                  <button
                    type="button"
                    onClick={() => setPanelCollapsed(false)}
                    className="absolute bottom-[54px] left-3 z-20 inline-flex items-center gap-2 rounded-md border border-forest bg-signal px-3 py-2 text-[12.5px] font-extrabold text-forest shadow-[3px_3px_0_rgba(24,46,38,0.2)] hover:bg-[#fceda4] cursor-pointer"
                  >
                    <CivicIcon name="panel" size={16} />
                    <span>{mode === 'admin' ? 'Show planner controls' : 'Show trip controls'}</span>
                  </button>
                )}
              </div>

              {mode === 'citizen' && (
                <CitizenRouteTicket
                  citizenRoute={citizenRoute}
                  citizenRouteFastest={citizenRouteFastest}
                  activeProfile={activeProfile}
                  crowdingByPattern={closures?.crowding_by_pattern}
                  closedBridgeCount={closures?.closed_bridge_ids?.length ?? 0}
                  originSource={citizenOriginSource}
                  activeRedZone={activeRedZone}
                  lang={lang}
                  onOpenSms={() => {
                    setSmsHelpKind('ASSIST')
                    setCopiedSms(false)
                    setCopySmsErr(false)
                    setModalKind('sms')
                  }}
                />
              )}
            </div>
          </>
        ) : (
          <>
            {/* Dimension-matched skeleton loader to eliminate layout shifts (CLS) */}
            <div
              aria-label="Loading city network"
              className="order-2 lg:order-1 flex flex-col gap-3 rounded-lg border border-line bg-paper p-4 lg:min-h-0"
            >
              <div className="anvexa-skeleton h-5 w-40 rounded-sm" />
              <div className="anvexa-skeleton h-10 w-3/4 rounded-md" />
              <div className="anvexa-skeleton h-14 w-full rounded-md" />
              <div className="grid grid-cols-4 gap-1.5 pt-2">
                {[0, 1, 2, 3].map((i) => (
                  <div key={i} className="anvexa-skeleton h-16 rounded-md" />
                ))}
              </div>
              <div className="grid grid-cols-3 gap-1.5 pt-2">
                {[0, 1, 2, 3, 4, 5].map((i) => (
                  <div key={i} className="anvexa-skeleton h-14 rounded-md" />
                ))}
              </div>
              <div className="mt-auto anvexa-skeleton h-10 w-full rounded-md" />
            </div>
            <div className="hidden lg:block lg:order-2" aria-hidden="true" />
            <div className="order-1 lg:order-3 flex flex-col gap-2.5 sm:gap-3 lg:min-h-0">
              <StartupLoadingScreen
                error={error ?? ''}
                onRetry={() => window.location.reload()}
              />
              {mode === 'citizen' && (
                <div className="anvexa-skeleton h-[84px] w-full rounded-lg border border-line" />
              )}
            </div>
          </>
        )}
      </main>

      <FooterBar
        cityName={base?.city.name}
        dataMode={mode === 'admin' && evaluation ? evaluation.data_mode : base?.data_mode}
        popSource={base?.city.population_source}
        dataYear={evaluation?.data_year ?? base?.data_year}
        assumptionsHash={
          mode === 'citizen'
            ? (closures?.assumptions_hash ?? base?.assumptions_hash)
            : (evaluation?.assumptions_hash ?? base?.assumptions_hash)
        }
        timingMs={mode === 'admin' ? evaluation?.timing_ms : undefined}
        isSynthetic={base?.is_synthetic}
      />

      {/* Native Accessible Modals matching Civic Atlas Design */}
      {modalKind && base && (
        <CivicModal
          onClose={() => setModalKind('')}
          title={
            {
              pack: 'Offline survival map pack',
              sms: 'Send emergency SMS',
              notes: 'Offline survival readiness',
              flag: 'Report road hazard',
              advisory: mode === 'admin' ? 'Scenario overview' : 'Published flood alert',
            }[modalKind]
          }
        >
          {modalKind === 'pack' && (
            <div className="space-y-3 text-[13px] leading-relaxed text-muted">
              {packStatus === 'ready' && packInfo ? (
                <div className="rounded-xl border border-[#bdd9ce] bg-mint p-3 text-teal space-y-1">
                  <div className="font-bold">
                    {tr(lang, 'offlineReady')} · {packInfo.totalMb} MB
                  </div>
                  <div className="text-[12px] tabular-nums">
                    {packInfo.nodes?.toLocaleString() ?? '—'} nodes ·{' '}
                    {packInfo.edges?.toLocaleString() ?? '—'} edges · v{packInfo.version || '1'}
                  </div>
                </div>
              ) : (
                <p>
                  Download the local {base.city.name} routing graph pack so routes calculate right
                  on this device with zero internet connection.
                </p>
              )}
              <p className="text-[12px]">
                All vector basemap tiles, sprites, fonts, and the Web Worker router run locally on
                this device without calling external map servers.
              </p>
              <div className="flex flex-wrap gap-2 pt-1">
                <button
                  type="button"
                  disabled={packStatus === 'loading'}
                  onClick={() => void loadOfflinePack(base.city.id, packStatus === 'ready')}
                  className="inline-flex min-h-10 items-center justify-center gap-2 rounded-md bg-forest px-4 text-[13px] font-bold text-paper hover:bg-teal disabled:opacity-60 cursor-pointer"
                >
                  <CivicIcon name="download" size={16} />
                  {packStatus === 'loading'
                    ? tr(lang, 'downloadingPack')
                    : packStatus === 'ready'
                      ? tr(lang, 'updatePack')
                      : tr(lang, 'loadOfflinePack')}
                </button>
              </div>
            </div>
          )}

          {modalKind === 'sms' && (
            <div className="space-y-3 text-[13px] text-muted">
              <p>
                No internet needed — sends over basic cell signal through your SMS app. Review the
                help request below before sending.
              </p>

              <div>
                <div className="mb-1.5 text-[11px] font-bold uppercase tracking-wider text-muted">
                  Choose status
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  {(
                    [
                      ['EMERGENCY', 'Emergency / Rescue', 'alert'],
                      ['TRANSPORT', 'Need Transport', 'bus'],
                      ['ASSIST', 'General Help', 'alert'],
                      ['SAFE', "I'm Safe", 'check'],
                      ['BLOCKED', 'Road Flooded', 'flag'],
                      ['CROWDED', 'Overcrowded', 'info'],
                      ['DARK', 'Dark / Unsafe', 'alert'],
                    ] as const
                  ).map(([code, label, icon]) => {
                    const active = smsHelpKind === code
                    return (
                      <button
                        key={code}
                        type="button"
                        aria-pressed={active}
                        onClick={() => setSmsHelpKind(code)}
                        className={`inline-flex min-h-10 items-center justify-center gap-1.5 rounded-md border px-2.5 text-[12px] font-bold transition cursor-pointer ${
                          code === 'EMERGENCY' ? 'col-span-2' : ''
                        } ${
                          active
                            ? code === 'EMERGENCY' || code === 'ASSIST'
                              ? 'border-hazard bg-hazard text-paper'
                              : code === 'TRANSPORT'
                                ? 'border-[#a05414] bg-[#fff4dc] text-[#794713]'
                                : code === 'SAFE'
                                  ? 'border-teal bg-teal text-paper'
                                  : 'border-forest bg-forest text-signal'
                            : 'border-line bg-surface text-ink hover:border-teal hover:bg-mint/50'
                        }`}
                      >
                        <CivicIcon name={icon} size={14} />
                        <span>{label}</span>
                      </button>
                    )
                  })}
                </div>
              </div>

              <label className="block">
                <span className="text-[11px] font-bold uppercase tracking-wider text-muted">
                  Short note (optional)
                </span>
                <input
                  type="text"
                  maxLength={80}
                  value={smsHelpNote}
                  onChange={(e) => setSmsHelpNote(e.target.value)}
                  placeholder="e.g. elderly passenger, knee-deep water"
                  className="mt-1 w-full rounded-lg border border-line bg-surface px-3 py-2 text-[12.5px] text-ink placeholder:text-muted/65"
                />
              </label>

              <div>
                <div className="mb-1 flex items-center justify-between text-[11px] font-bold uppercase tracking-wider text-muted">
                  <span>Ready SMS draft</span>
                  {base.sms_gateway_number ? (
                    <span className="font-mono normal-case text-teal">
                      To control room
                    </span>
                  ) : (
                    <span className="font-normal normal-case text-[#794713]">
                      Pick contact in SMS app
                    </span>
                  )}
                </div>
                <textarea
                  aria-label="Help SMS draft"
                  readOnly
                  value={smsPayload.body}
                  className="min-h-20 w-full rounded-xl border border-line bg-surface p-2.5 font-mono text-[11.5px] text-ink"
                />
              </div>

              <div className="flex flex-wrap gap-2">
                <a
                  href={smsPayload.href}
                  className="inline-flex min-h-10 flex-1 items-center justify-center gap-2 rounded-md bg-hazard px-4 text-[13px] font-bold text-paper hover:bg-[#7d1d34]"
                >
                  <CivicIcon name="sms" size={16} />
                  Open SMS app
                </a>
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      await navigator.clipboard.writeText(smsPayload.body)
                      setCopiedSms(true)
                      setCopySmsErr(false)
                    } catch {
                      setCopySmsErr(true)
                    }
                  }}
                  className="inline-flex min-h-10 items-center justify-center gap-2 rounded-md border border-line bg-paper px-4 text-[13px] font-bold text-ink hover:bg-mint cursor-pointer"
                >
                  {copiedSms ? 'Copied' : 'Copy message'}
                </button>
              </div>
              <p className="flex items-center gap-1.5 text-[11px] font-semibold text-teal">
                <CivicIcon name="lock" size={13} />
                Sender number is SHA-256 hashed in the Admin inbox. Never sends automatically.
              </p>
              {copySmsErr && (
                <p role="status" className="text-[12px] text-hazard">
                  Copy unavailable — select the text above to copy manually.
                </p>
              )}
            </div>
          )}

          {modalKind === 'notes' && (
            <div className="space-y-3 text-[13px] leading-relaxed text-muted">
              <div className="rounded-xl border border-line bg-surface p-3 space-y-2 text-[12px]">
                <div className="text-[10.5px] font-extrabold uppercase tracking-wider text-ink">
                  Survival Readiness Check
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>Offline routing map pack</span>
                  <strong className={packStatus === 'ready' ? 'text-teal' : 'text-[#794713]'}>
                    {packStatus === 'ready' && packInfo
                      ? `Ready (${packInfo.totalMb} MB)`
                      : 'Not downloaded'}
                  </strong>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>Published flood closures</span>
                  <strong className={hasAlert ? 'text-hazard' : 'text-teal'}>
                    {hasAlert ? `${closures?.closed_bridge_ids.length ?? 0} closed` : 'All open'}
                  </strong>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>No-internet SMS backup</span>
                  <strong className="text-teal">Ready (cell signal)</strong>
                </div>
              </div>
              <p className="rounded-xl border border-[#bdd9ce] bg-mint px-3 py-2 font-bold text-teal text-[12px]">
                {scheduleLabel}
              </p>
              <p>{activeRider.note}</p>
              <div className="rounded-xl border border-line bg-surface p-3 space-y-1.5 text-[12px]">
                <div className="flex flex-wrap items-center gap-1.5">
                  <strong className="text-teal">{tr(lang, 'observed')}:</strong>
                  {observedItems.map((it) => (
                    <span
                      key={it.key}
                      className="rounded-sm border border-line bg-paper px-1.5 py-0.5 font-semibold text-ink tabular-nums"
                    >
                      {it.key} {it.val}
                    </span>
                  ))}
                </div>
                {citizenRoute?.mainRoadShare !== undefined &&
                  citizenRoute.mainRoadShare !== null && (
                    <div>
                      Main road share:{' '}
                      <strong className="text-ink tabular-nums">
                        {fmtPctShare(citizenRoute.mainRoadShare)}
                      </strong>
                    </div>
                  )}
                <div>
                  <strong className="text-[#794713]">{tr(lang, 'assumed')}:</strong>{' '}
                  {tr(lang, 'assumedNote')}
                </div>
              </div>
              <p className="flex items-center gap-1.5 font-semibold text-teal">
                <CivicIcon name="lock" size={14} />
                {tr(lang, 'privacyNote')}
              </p>
              <button
                type="button"
                onClick={() => setModalKind('pack')}
                className="inline-flex min-h-10 items-center gap-2 rounded-md border border-line bg-paper px-3.5 text-[12.5px] font-bold text-ink hover:bg-mint cursor-pointer"
              >
                <CivicIcon name="download" size={15} />
                Offline pack status &amp; update
              </button>
            </div>
          )}

          {modalKind === 'flag' && (
            <div className="space-y-3 text-[13px] text-muted">
              <p>
                Choose an issue, then tap a bridge or crossing on the map. Local flags reroute
                offline on this phone immediately.
              </p>
              <div className="grid grid-cols-3 gap-2">
                {(
                  [
                    ['block', 'Blocked'],
                    ['crowded', tr(lang, 'reportCrowded')],
                    ['dark', 'Dark / Unsafe'],
                  ] as const
                ).map(([kind, label]) => (
                  <button
                    key={kind}
                    type="button"
                    onClick={() => {
                      setMarkReportMode(kind)
                      setMarkBlockMode(true)
                      setModalKind('')
                    }}
                    className="inline-flex min-h-11 flex-col items-center justify-center gap-1 rounded-md border border-line bg-surface px-2 py-2 text-[12px] font-bold text-ink hover:border-teal hover:bg-mint cursor-pointer"
                  >
                    <CivicIcon name="flag" size={16} className="text-teal" />
                    <span>{label}</span>
                  </button>
                ))}
              </div>
              {(localBlockedIds.length > 0 ||
                localCrowdedIds.length > 0 ||
                localDarkIds.length > 0) && (
                <div className="flex flex-wrap gap-2 pt-1 border-t border-line">
                  {localBlockedIds.length > 0 && (
                    <button
                      type="button"
                      onClick={() => {
                        handleClearLocalBlocks()
                        showToast('Cleared local blocked flags.', 'ok')
                      }}
                      className="rounded-md border border-hazard-line bg-hazard-soft px-3 py-1.5 text-[12px] font-bold text-hazard cursor-pointer"
                    >
                      Clear blocked ({localBlockedIds.length})
                    </button>
                  )}
                  {(localCrowdedIds.length > 0 || localDarkIds.length > 0) && (
                    <button
                      type="button"
                      onClick={() => {
                        handleClearLocalReports()
                        showToast('Cleared local crowd/dark flags.', 'ok')
                      }}
                      className="rounded-md border border-line bg-surface px-3 py-1.5 text-[12px] font-bold text-ink hover:bg-mint cursor-pointer"
                    >
                      Clear crowd/dark ({localCrowdedIds.length + localDarkIds.length})
                    </button>
                  )}
                </div>
              )}
            </div>
          )}

          {modalKind === 'advisory' && (
            <div className="space-y-3 text-[13px] leading-relaxed text-muted">
              {mode === 'admin' ? (
                <>
                  <p className="rounded-xl border border-[#bdd9ce] bg-mint px-3 py-2 font-bold text-teal">
                    {evaluation?.scenario_label ?? advisoryBadgeLabel}
                  </p>
                  {evaluation?.kpis && (
                    <div className="grid grid-cols-2 gap-2 text-[12px] tabular-nums">
                      <div className="rounded-lg border border-hazard-line bg-hazard-soft p-2.5">
                        <div className="font-bold text-hazard">% Cut Off</div>
                        <div className="text-lg font-black text-hazard">
                          {evaluation.kpis.pct_cut_off}%
                        </div>
                      </div>
                      <div className="rounded-lg border border-line bg-surface p-2.5">
                        <div className="font-bold text-muted">Closures</div>
                        <div className="text-lg font-black text-ink">
                          {evaluation.blocked_bridge_ids.length}
                        </div>
                      </div>
                    </div>
                  )}
                  <p className="text-[12px]">
                    Click bridges, Metro stations, or bus corridors on the map to adjust this
                    scenario. Only published advisories appear in Citizen mode.
                  </p>
                </>
              ) : hasAlert ? (
                <>
                  <p className="rounded-xl border border-[#e3c898] bg-[#fff4dc] px-3 py-2 font-bold text-[#794713]">
                    {tr(lang, 'activeAdvisory')} · {closures?.closed_bridge_ids.length ?? 0}{' '}
                    {tr(lang, 'closureSuffix')}
                  </p>
                  {closures?.advisory_note && (
                    <p className="text-ink font-medium">{closures.advisory_note}</p>
                  )}
                  {metroClosed.length > 0 && (
                    <p>
                      <strong className="text-ink">{tr(lang, 'undergroundMetroClosed')}:</strong>{' '}
                      {metroClosed.join(', ')}
                    </p>
                  )}
                </>
              ) : (
                <p className="rounded-xl border border-[#bdd9ce] bg-mint px-3 py-2 font-bold text-teal">
                  {tr(lang, 'noAlert')}
                </p>
              )}
            </div>
          )}
        </CivicModal>
      )}

      {pendingRedZoneConfirm && mode === 'citizen' && (
        <RedZoneConfirmModal
          lang={lang}
          context={pendingRedZoneConfirm.context}
          destName={pendingRedZoneConfirm.destName}
          busy={customRouteBusy}
          onConfirm={() => {
            if (customTo) {
              const key = destKey(customTo)
              confirmedDestKeyRef.current = key
              setConfirmedDestKey(key)
            }
            setPendingRedZoneConfirm(null)
            void runCustomRoute(true)
          }}
          onCancel={() => {
            customRouteAbortRef.current?.abort()
            customRouteAbortRef.current = null
            setPendingRedZoneConfirm(null)
            setCustomTo(null)
            setCustomRoute(null)
            setCustomRouteBusy(false)
            setCustomRouteError('')
            setConfirmedDestKey(null)
            confirmedDestKeyRef.current = null
          }}
        />
      )}
    </div>
  )
}
