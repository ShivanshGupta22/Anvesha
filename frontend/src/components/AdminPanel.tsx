import { useEffect, useMemo, useRef, useState } from 'react'
import {
  evaluateCity,
  fetchCityReports,
  fetchCriticalityExtras,
  fetchPresets,
  getReportCsvUrl,
  recoverCity,
  resolveCityReport,
} from '../api'
import type {
  AdminPresetId,
  BaseResponse,
  CitizenClosuresResponse,
  CitizenReportItem,
  CriticalityExtrasResponse,
  CriticalityItem,
  CriticalityResponse,
  CrowdingCorridorItem,
  CrowdingLevel,
  EvaluateResponse,
  FacilityQuery,
  PresetIndexItem,
  RecoverResponse,
  SourcedAssumption,
  TransitResponse,
} from '../types'
import {
  crowdLabel,
  fmtMin,
  fmtNum,
  formatTagCoverage,
  hasValidCoords,
  shortDischarge,
  shortLocality,
} from '../utils'
import { CivicIcon } from './RiderIcons'

interface AdminPanelProps {
  base: BaseResponse
  evaluation: EvaluateResponse | null
  recovery: RecoverResponse | null
  criticality: CriticalityResponse | null
  discharge: number
  onDischargeChange: (value: number) => void
  shuttleK: number
  onShuttleKChange: (value: number) => void
  blockedBridgeIds: string[]
  overrideOpenBridgeIds?: string[]
  pendingBridgeId?: string | null
  onToggleBridge: (bridgeId: string) => void
  onResetBridges: () => void
  onResetOverrides?: () => void
  selectedFacilityType: FacilityQuery
  onSelectFacilityType: (type: FacilityQuery) => void
  liveMode: 'live' | 'prebaked'
  onLiveModeChange: (mode: 'live' | 'prebaked') => void
  wellLitSafe: boolean
  onWellLitSafeChange: (val: boolean) => void
  stepFree: boolean
  onStepFreeChange: (val: boolean) => void
  isLoading: boolean
  onSaveAssumptions: (patch: Record<string, unknown>, adminToken: string) => Promise<void>
  onPublish: (advisoryNote: string, adminToken: string) => Promise<void>
  publishStatus: { msg: string; isErr: boolean } | null
  onFocusTarget?: (lon: number, lat: number, zoom?: number) => void
  activePresetId?: AdminPresetId | null
  onSelectPreset?: (preset: PresetIndexItem) => void
  criticalityExtras?: CriticalityExtrasResponse | null
  capacityAware?: boolean
  onCapacityAwareChange?: (val: boolean) => void
  blockedStationIds?: string[]
  blockedRoutePatternIds?: string[]
  transit?: TransitResponse | null
  onToggleStation?: (stationId: string) => void
  onToggleRoutePattern?: (patternId: string) => void
  onClearBlockedStations?: () => void
  onClearBlockedRoutePatterns?: () => void
  closures?: CitizenClosuresResponse | null
  autoSync?: boolean
  onToggleAutoSync?: (val: boolean) => void
  autoSyncing?: boolean
  autoSyncError?: string | null
  isSyncedOverride?: boolean
  smsReportsProp?: CitizenReportItem[]
  onSmsReportsChange?: (reports: CitizenReportItem[], openCount: number) => void
  dockRight?: boolean
  onToggleDock?: () => void
  onCollapse?: () => void
  adminToken?: string
  onAdminTokenChange?: (token: string) => void
}

const DISCHARGE_CHIPS = [0, 18000, 30000, 40000, 60000]

const NAMED_PRESET_SPECS: Array<{ id: AdminPresetId; label: string; hint: string }> = [
  { id: 'flood_40k', label: 'Flood 40k', hint: '40,000 cusecs river flood' },
  { id: 'critical_bridges', label: 'Critical Bridges', hint: 'Top-3 impact-ranked bridges' },
  { id: 'metro_outage', label: 'Metro Outage', hint: '5 underground metro stations closed' },
  { id: 'combined_hub_bridge', label: 'Combined Hub+Bridge', hint: 'Top bridge + Swargate hub' },
]

function crowdPillClass(level: CrowdingLevel): string {
  if (level === 'red') return 'bg-hazard-soft text-hazard border-hazard-line'
  if (level === 'amber') return 'bg-[#fff4dc] text-[#a05414] border-[#e3c898]'
  return 'bg-mint text-teal border-[#bdd9ce]'
}

function fmtSignedMin(s: number | null | undefined): string {
  if (s === null || s === undefined || Number.isNaN(Number(s))) return '—'
  const v = Number(s)
  return v > 0 ? `+${fmtMin(v)}` : fmtMin(v)
}

function fmtSignedPct(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return '—'
  const n = Number(v)
  const s = n.toFixed(digits)
  return n > 0 ? `+${s}%` : `${s}%`
}

function midpointOfCoords(coords?: [number, number][]): [number, number] | null {
  if (!Array.isArray(coords) || coords.length === 0) return null
  const pt = coords[Math.floor(coords.length / 2)]
  if (!pt || !hasValidCoords(pt[0], pt[1])) return null
  return [pt[0], pt[1]]
}

function KendallTauChart({
  tau,
  ciLow,
  ciHigh,
  pValue,
  nBridges,
}: {
  tau: number
  ciLow: number
  ciHigh: number
  pValue: number
  nBridges: number
}) {
  // Compact scale covering [-0.4, +0.4] unless interval extends beyond
  const maxAbs = Math.max(0.4, Math.ceil(Math.max(Math.abs(ciLow), Math.abs(ciHigh), Math.abs(tau)) * 5) / 5)
  const minX = -maxAbs
  const maxX = maxAbs
  const width = 280
  const padL = 22
  const padR = 22
  const innerW = width - padL - padR
  const toX = (val: number) => padL + ((Math.max(minX, Math.min(maxX, val)) - minX) / (maxX - minX)) * innerW
  const xZero = toX(0)
  const xLow = toX(ciLow)
  const xHigh = toX(ciHigh)
  const xTau = toX(tau)

  return (
    <div className="rounded-lg border border-line bg-surface p-2.5">
      <div className="flex items-center justify-between gap-2 text-[10.5px]">
        <span className="font-semibold text-ink">All-{nBridges} Kendall τ-b (95% CI)</span>
        <span className="tabular-nums font-bold text-teal">
          τ = {tau >= 0 ? `+${tau.toFixed(3)}` : tau.toFixed(3)}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} 50`}
        className="w-full h-[50px] mt-1"
        role="img"
        aria-label={`Kendall tau-b ${tau.toFixed(3)}, 95 percent CI from ${ciLow.toFixed(3)} to ${ciHigh.toFixed(3)}`}
      >
        {/* Axis track */}
        <line x1={padL} y1={24} x2={width - padR} y2={24} stroke="#CBD5E1" strokeWidth="1.5" />
        {/* Zero line */}
        <line x1={xZero} y1={8} x2={xZero} y2={36} stroke="#64748B" strokeWidth="1.2" strokeDasharray="3,2" />
        {/* 95% CI band */}
        <rect
          x={Math.min(xLow, xHigh)}
          y={18}
          width={Math.max(2, Math.abs(xHigh - xLow))}
          height={12}
          rx={3}
          fill="#0D9488"
          fillOpacity={0.22}
          stroke="#0D9488"
          strokeWidth="1.2"
        />
        {/* Whisker caps */}
        <line x1={xLow} y1={16} x2={xLow} y2={32} stroke="#0D9488" strokeWidth="1.6" />
        <line x1={xHigh} y1={16} x2={xHigh} y2={32} stroke="#0D9488" strokeWidth="1.6" />
        {/* Point estimate */}
        <circle cx={xTau} cy={24} r={4.5} fill="#0D9488" stroke="#FFFFFF" strokeWidth="1.6" />
        {/* Labels */}
        <text x={padL} y={46} fontSize="8.5" fill="#64748B" textAnchor="start">
          {minX.toFixed(1)}
        </text>
        <text x={xZero} y={46} fontSize="8.5" fill="#334155" fontWeight="600" textAnchor="middle">
          0.0
        </text>
        <text x={width - padR} y={46} fontSize="8.5" fill="#64748B" textAnchor="end">
          +{maxX.toFixed(1)}
        </text>
      </svg>
      <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] text-muted tabular-nums">
        <span>
          95% CI [{ciLow.toFixed(3)}, {ciHigh.toFixed(3)}]
        </span>
        <span>p = {pValue.toFixed(3)}</span>
      </div>
    </div>
  )
}

function MonteCarloBarChart({
  items,
  thresholdPeople,
}: {
  items: NonNullable<NonNullable<CriticalityExtrasResponse['monte_carlo']>['per_bridge_conditional_contribution']>
  thresholdPeople: number
}) {
  const top = items.slice(0, 5)
  if (top.length === 0) return null
  const maxVal = Math.max(
    thresholdPeople > 0 ? thresholdPeople * 0.6 : 1000,
    ...top.map((d) => Math.max(d.ci_90_high_people, d.mean_marginal_cut_off_people)),
    1,
  )
  const width = 280
  const rowH = 22
  const labelW = 104
  const barX = labelW + 6
  const barMaxW = width - barX - 44
  const svgH = top.length * rowH + 10

  return (
    <div className="rounded-lg border border-line bg-surface p-2.5">
      <div className="flex items-center justify-between text-[10px] font-semibold text-ink/85 mb-1">
        <span>Conditional Impact when Failed (90% CI)</span>
        <span className="text-muted font-normal">people</span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${svgH}`}
        className="w-full"
        style={{ height: `${svgH}px` }}
        role="img"
        aria-label="Monte Carlo top bridge conditional impact with 90 percent confidence intervals"
      >
        {top.map((d, idx) => {
          const y = idx * rowH + 5
          const cy = y + 9
          const barW = Math.max(1, (Math.max(0, d.mean_marginal_cut_off_people) / maxVal) * barMaxW)
          const ciL = barX + (Math.max(0, d.ci_90_low_people) / maxVal) * barMaxW
          const ciH = barX + (Math.max(0, d.ci_90_high_people) / maxVal) * barMaxW
          const shortName = d.name.length > 18 ? `${d.name.slice(0, 17)}…` : d.name
          const isHigh = d.mean_marginal_cut_off_people >= 1000
          return (
            <g key={d.bridge_id}>
              <text x={labelW} y={cy + 3} fontSize="8.8" fill="#334155" textAnchor="end">
                {shortName}
              </text>
              <rect
                x={barX}
                y={y + 4}
                width={barMaxW}
                height={10}
                rx={3}
                fill="#E2E8F0"
                fillOpacity={0.65}
              />
              <rect
                x={barX}
                y={y + 4}
                width={Math.min(barMaxW, barW)}
                height={10}
                rx={3}
                fill={isHigh ? '#E11D48' : '#0284C7'}
                fillOpacity={0.8}
              />
              {ciH > ciL && (
                <>
                  <line x1={ciL} y1={cy} x2={Math.min(barX + barMaxW, ciH)} y2={cy} stroke="#0F172A" strokeWidth="1.2" />
                  <line x1={ciL} y1={cy - 3} x2={ciL} y2={cy + 3} stroke="#0F172A" strokeWidth="1.2" />
                  <line
                    x1={Math.min(barX + barMaxW, ciH)}
                    y1={cy - 3}
                    x2={Math.min(barX + barMaxW, ciH)}
                    y2={cy + 3}
                    stroke="#0F172A"
                    strokeWidth="1.2"
                  />
                </>
              )}
              <text
                x={width - 2}
                y={cy + 3}
                fontSize="8.5"
                fontWeight="600"
                fill="#0F172A"
                textAnchor="end"
              >
                {fmtNum(d.mean_marginal_cut_off_people)}
              </text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}

export function AdminPanel({
  base,
  evaluation,
  recovery,
  criticality,
  discharge,
  onDischargeChange,
  shuttleK,
  onShuttleKChange,
  blockedBridgeIds,
  overrideOpenBridgeIds = [],
  pendingBridgeId = null,
  onToggleBridge,
  onResetBridges,
  onResetOverrides,
  selectedFacilityType,
  onSelectFacilityType,
  liveMode,
  onLiveModeChange,
  wellLitSafe,
  onWellLitSafeChange,
  stepFree,
  onStepFreeChange,
  isLoading,
  onSaveAssumptions,
  onPublish,
  publishStatus,
  onFocusTarget,
  activePresetId: activePresetIdProp = null,
  onSelectPreset,
  criticalityExtras: criticalityExtrasProp = null,
  capacityAware = false,
  onCapacityAwareChange,
  blockedStationIds = [],
  blockedRoutePatternIds = [],
  transit = null,
  onToggleStation,
  onToggleRoutePattern,
  onClearBlockedStations,
  onClearBlockedRoutePatterns,
  closures = null,
  autoSync = true,
  onToggleAutoSync,
  autoSyncing = false,
  autoSyncError = null,
  isSyncedOverride,
  smsReportsProp,
  onSmsReportsChange,
  dockRight = false,
  onToggleDock,
  onCollapse,
  adminToken: adminTokenProp,
  onAdminTokenChange,
}: AdminPanelProps) {
  const [adminTab, setAdminTab] = useState<'overview' | 'impact' | 'sms' | 'settings'>('overview')
  const [mobileOpen, setMobileOpen] = useState(true)
  const [openSections, setOpenSections] = useState<Record<string, boolean>>({
    scenario: true,
    recovery: true,
    crowding: true,
    unreachable: true,
    criticality: true,
    resilience: true,
    sensitivity: true,
  })
  const isOpen = (key: string) => openSections[key] !== false
  const toggleSection = (key: string) =>
    setOpenSections((prev) => ({ ...prev, [key]: prev[key] === false }))
  const [showThresholds, setShowThresholds] = useState(false)
  const [bridgeSearch, setBridgeSearch] = useState('')
  const [publishOpen, setPublishOpen] = useState(false)
  const [planCDetailsOpen, setPlanCDetailsOpen] = useState(false)
  const [drawerOpen, setDrawerOpen] = useState(true)
  const [critTab, setCritTab] = useState<'bridges' | 'arterials' | 'transit'>('bridges')
  const [advisoryNote, setAdvisoryNote] = useState('')
  const [adminTokenLocal, setAdminTokenLocal] = useState('')
  const adminToken = adminTokenProp !== undefined ? adminTokenProp : adminTokenLocal
  const setAdminToken = (val: string) => {
    setAdminTokenLocal(val)
    onAdminTokenChange?.(val)
  }
  const [publishing, setPublishing] = useState(false)
  const [savingAssump, setSavingAssump] = useState(false)
  const [assumpMsg, setAssumpMsg] = useState<string | null>(null)
  const [smsReportsLocal, setSmsReportsLocal] = useState<CitizenReportItem[]>([])
  const [smsOpenCountLocal, setSmsOpenCountLocal] = useState(0)
  const smsReports = smsReportsProp ?? smsReportsLocal
  const smsOpenCount =
    smsReportsProp !== undefined
      ? Math.max(smsOpenCountLocal, smsReportsProp.filter((r) => r.status === 'open').length)
      : smsOpenCountLocal
  const updateSmsReports = (next: CitizenReportItem[], nextOpen: number) => {
    setSmsReportsLocal(next)
    setSmsOpenCountLocal(nextOpen)
    onSmsReportsChange?.(next, nextOpen)
  }
  const smsAbortRef = useRef<AbortController | null>(null)
  const activeCityIdRef = useRef(base.city.id)
  activeCityIdRef.current = base.city.id
  useEffect(() => {
    smsAbortRef.current?.abort()
    setSmsReportsLocal([])
    setSmsOpenCountLocal(0)
    setSmsInboxMsg(null)
    setSmsHasMore(false)
    setSmsTotalCount(0)
    return () => {
      smsAbortRef.current?.abort()
    }
  }, [base.city.id])
  const [smsInboxMsg, setSmsInboxMsg] = useState<string | null>(null)
  const [smsLoading, setSmsLoading] = useState(false)
  const [smsHasMore, setSmsHasMore] = useState(false)
  const [smsTotalCount, setSmsTotalCount] = useState(0)
  const [smsLoadingMore, setSmsLoadingMore] = useState(false)

  // Presets & resilience analytics fetched cleanly for the active city
  const [presets, setPresets] = useState<PresetIndexItem[]>([])
  const [localPresetId, setLocalPresetId] = useState<AdminPresetId | null>(null)
  const [localPresetEval, setLocalPresetEval] = useState<EvaluateResponse | null>(null)
  const [localPresetRec, setLocalPresetRec] = useState<RecoverResponse | null>(null)
  const [localPresetBusy, setLocalPresetBusy] = useState(false)
  const [localPresetErr, setLocalPresetErr] = useState<string | null>(null)
  const presetAbortRef = useRef<AbortController | null>(null)

  const [fetchedExtras, setFetchedExtras] = useState<CriticalityExtrasResponse | null>(null)
  const [extrasLoading, setExtrasLoading] = useState(false)

  const hospDefault = (base.assumptions.hospital_limit_s as SourcedAssumption | undefined)?.value ?? 1800
  const busDefault = (base.assumptions.bus_vehicle_capacity as SourcedAssumption | undefined)?.value ?? 60
  const walkDefault = (base.assumptions.walk_speed_mps as SourcedAssumption | undefined)?.value ?? 1.25

  const [draftHospLimit, setDraftHospLimit] = useState(String(hospDefault))
  const [draftBusCap, setDraftBusCap] = useState(String(busDefault))
  const [draftWalkSpeed, setDraftWalkSpeed] = useState(String(walkDefault))

  useEffect(() => {
    setDraftHospLimit(String(hospDefault))
    setDraftBusCap(String(busDefault))
    setDraftWalkSpeed(String(walkDefault))
  }, [base.city.id, hospDefault, busDefault, walkDefault])

  // Load preset catalog & criticality extras when city changes
  useEffect(() => {
    const ctrl = new AbortController()
    setLocalPresetId(null)
    setLocalPresetEval(null)
    setLocalPresetRec(null)
    setLocalPresetErr(null)
    setPresets([])
    setFetchedExtras(null)
    setExtrasLoading(true)

    fetchPresets(base.city.id, ctrl.signal)
      .then((res) => setPresets(Array.isArray(res.presets) ? res.presets : []))
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return
        setPresets([])
      })

    fetchCriticalityExtras(base.city.id, ctrl.signal)
      .then((res) => setFetchedExtras(res))
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return
        setFetchedExtras(null)
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setExtrasLoading(false)
      })

    return () => {
      ctrl.abort()
      presetAbortRef.current?.abort()
    }
  }, [base.city.id])

  // Clear local preset override when parent controls change manually
  useEffect(() => {
    if (onSelectPreset) return
    setLocalPresetId(null)
    setLocalPresetEval(null)
    setLocalPresetRec(null)
    setLocalPresetErr(null)
  }, [
    discharge,
    blockedBridgeIds,
    blockedStationIds,
    blockedRoutePatternIds,
    capacityAware,
    selectedFacilityType,
    shuttleK,
    liveMode,
    wellLitSafe,
    stepFree,
    onSelectPreset,
  ])

  const stationNameById = useMemo(() => {
    const m = new Map<string, string>()
    for (const s of transit?.metro_stations ?? []) {
      m.set(s.id, s.name)
      m.set(s.id.toLowerCase(), s.name)
      m.set(s.name.toLowerCase(), s.name)
    }
    return m
  }, [transit?.metro_stations])

  const busLabelById = useMemo(() => {
    const m = new Map<string, string>()
    for (const b of transit?.bus_patterns ?? []) {
      m.set(b.route_pattern_id, b.label)
    }
    return m
  }, [transit?.bus_patterns])

  const presetMap = useMemo(() => {
    const m = new Map<string, PresetIndexItem>()
    for (const p of presets) m.set(p.id, p)
    return m
  }, [presets])

  const effectiveEval = !onSelectPreset && localPresetEval ? localPresetEval : evaluation
  const effectiveRec = !onSelectPreset && localPresetRec ? localPresetRec : recovery
  const activePresetId = onSelectPreset
    ? activePresetIdProp
    : localPresetId ?? (evaluation?.preset_id ?? null)
  const extras = criticalityExtrasProp ?? fetchedExtras

  const k = effectiveEval?.kpis
  const sweep = effectiveEval?.sensitivity_sweep ?? []
  const maxPct = Math.max(1, ...sweep.map((s) => s.pct_cut_off))
  const tagCovText = formatTagCoverage(base.tag_coverage)
  const ladder = Array.isArray(base.flood_ladder) && base.flood_ladder.length > 0 ? base.flood_ladder : []
  const metroClosed =
    effectiveEval?.underground_metro_closed && effectiveEval.underground_metro_closed.length > 0
      ? effectiveEval.underground_metro_closed
      : base.underground_metro_closed ?? []
  const actualMode = effectiveEval?.data_mode ?? liveMode
  const csvHref = getReportCsvUrl(base.city.id, discharge, selectedFacilityType, shuttleK)

  const crowdedCorridors: CrowdingCorridorItem[] = useMemo(() => {
    const src =
      (effectiveEval?.crowded_corridors && effectiveEval.crowded_corridors.length > 0
        ? effectiveEval.crowded_corridors
        : effectiveRec?.crowded_corridors) ?? []
    return src.slice(0, 10)
  }, [effectiveEval?.crowded_corridors, effectiveRec?.crowded_corridors])

  const nAmberRoutes = effectiveEval?.n_amber_routes ?? effectiveRec?.n_amber_routes ?? 0
  const nRedRoutes = effectiveEval?.n_red_routes ?? effectiveRec?.n_red_routes ?? 0
  const baselineRedShare = effectiveEval?.baseline_red_share ?? effectiveRec?.baseline_red_share ?? 0
  const calibrationStatus =
    effectiveEval?.calibration_status ?? effectiveRec?.calibration_status ?? 'uncalibrated'

  const bridges = criticality?.bridges ?? []
  const arterials = criticality?.arterials ?? []
  const critTransit = criticality?.transit_patterns ?? []
  const critRows: CriticalityItem[] =
    critTab === 'arterials' ? arterials : critTab === 'transit' ? critTransit : bridges
  const facilityById = useMemo(() => new Map(base.facilities.map((f) => [f.id, f])), [base.facilities])

  const effectiveBusy = isLoading || localPresetBusy
  const [elapsedMs, setElapsedMs] = useState(0)
  const [lastDoneMs, setLastDoneMs] = useState<number | null>(null)
  const busyStartRef = useRef<number | null>(null)

  useEffect(() => {
    if (effectiveBusy) {
      const start = performance.now()
      busyStartRef.current = start
      setElapsedMs(0)
      const id = window.setInterval(() => {
        setElapsedMs(Math.max(0, Math.round(performance.now() - start)))
      }, 100)
      return () => window.clearInterval(id)
    }
    if (busyStartRef.current !== null) {
      setLastDoneMs(Math.max(1, Math.round(performance.now() - busyStartRef.current)))
      busyStartRef.current = null
    }
  }, [effectiveBusy])

  const overrideOpenSet = useMemo(() => new Set(overrideOpenBridgeIds), [overrideOpenBridgeIds])
  const lastTimingMs = effectiveEval?.timing_ms ?? lastDoneMs

  function handlePresetClick(presetId: AdminPresetId) {
    const preset = presetMap.get(presetId)
    if (!preset) return
    if (onSelectPreset) {
      onSelectPreset(preset)
      return
    }
    // Standalone fallback so named presets work seamlessly even before parent wiring
    presetAbortRef.current?.abort()
    const ctrl = new AbortController()
    presetAbortRef.current = ctrl
    setLocalPresetId(preset.id)
    setLocalPresetBusy(true)
    setLocalPresetErr(null)

    const effMode: 'live' | 'prebaked' = capacityAware ? 'live' : liveMode
    const facType = (preset.facility_type as FacilityQuery) || selectedFacilityType
    Promise.all([
      evaluateCity(
        base.city.id,
        {
          discharge_cusecs: preset.discharge_cusecs,
          blocked_bridge_ids: preset.blocked_bridge_ids ?? [],
          blocked_route_pattern_ids: preset.blocked_route_pattern_ids ?? [],
          blocked_station_ids: preset.blocked_station_ids ?? [],
          preset_id: preset.id,
          well_lit_safe: wellLitSafe,
          step_free: stepFree,
          facility_type: facType,
          mode: effMode,
          limit_s: preset.limit_s ?? 3600,
        },
        ctrl.signal,
      ),
      recoverCity(
        base.city.id,
        {
          discharge_cusecs: preset.discharge_cusecs,
          blocked_bridge_ids: preset.blocked_bridge_ids ?? [],
          blocked_route_pattern_ids: preset.blocked_route_pattern_ids ?? [],
          blocked_station_ids: preset.blocked_station_ids ?? [],
          preset_id: preset.id,
          shuttle_k: shuttleK,
          facility_type: facType,
          mode: effMode,
          capacity_aware: capacityAware,
        },
        ctrl.signal,
      ),
    ])
      .then(([ev, rec]) => {
        setLocalPresetEval(ev)
        setLocalPresetRec(rec)
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return
        setLocalPresetErr(err instanceof Error ? err.message : String(err))
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLocalPresetBusy(false)
      })
  }

  async function handlePublishClick() {
    setPublishing(true)
    try {
      await onPublish(advisoryNote, adminToken)
    } finally {
      setPublishing(false)
    }
  }

  async function handleSaveDrawer() {
    setAssumpMsg(null)
    const patch: Record<string, unknown> = {}
    const h = base.assumptions.hospital_limit_s as SourcedAssumption | undefined
    const b = base.assumptions.bus_vehicle_capacity as SourcedAssumption | undefined
    const w = base.assumptions.walk_speed_mps as SourcedAssumption | undefined

    const checks: Array<[string, SourcedAssumption | undefined, string, string]> = [
      ['hospital_limit_s', h, draftHospLimit, 'Hospital limit (s)'],
      ['bus_vehicle_capacity', b, draftBusCap, 'Bus capacity'],
      ['walk_speed_mps', w, draftWalkSpeed, 'Walk speed (m/s)'],
    ]
    for (const [key, item, raw, label] of checks) {
      if (!item) continue
      const trimmed = raw.trim()
      const val = trimmed === '' ? NaN : Number(trimmed)
      if (!Number.isFinite(val) || val <= 0) {
        setAssumpMsg(`Save failed: ${label} must be a finite number greater than 0.`)
        return
      }
      patch[key] = { ...item, value: val }
    }

    setSavingAssump(true)
    try {
      await onSaveAssumptions(patch, adminToken)
      setAssumpMsg('Assumptions saved & hash recomputed.')
    } catch (err: unknown) {
      setAssumpMsg(`Save failed: ${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setSavingAssump(false)
    }
  }

  const mc = extras?.monte_carlo
  const robust = extras?.robust_network_summary
  const tauInfo = extras?.kendall_tau_b
  const pCutoffGe10k = mc?.p_cutoff_ge_10000 ?? extras?.p_cutoff_ge_10000

  const bridgeById = useMemo(() => {
    const m = new Map<string, (typeof base.bridges)[number]>()
    for (const b of base.bridges) m.set(b.id, b)
    return m
  }, [base.bridges])

  const closedBridgeSet = useMemo(() => {
    const ids = effectiveEval?.blocked_bridge_ids ?? blockedBridgeIds
    return new Set(ids)
  }, [blockedBridgeIds, effectiveEval?.blocked_bridge_ids])

  const matchLadderBridge = (locality: string, lon?: number, lat?: number) => {
    const q = locality.toLowerCase().split(' and ')[0].trim()
    const exact = base.bridges.find((b) => q.length > 3 && b.name.toLowerCase().includes(q))
    if (exact) return exact
    if (lon === undefined || lat === undefined || !hasValidCoords(lon, lat)) return null
    let best: (typeof base.bridges)[number] | null = null
    let bestD = 0.008 * 0.008
    for (const b of base.bridges) {
      if (!hasValidCoords(b.lon, b.lat)) continue
      const d = (b.lon - lon) ** 2 + (b.lat - lat) ** 2
      if (d < bestD) {
        bestD = d
        best = b
      }
    }
    return best
  }

  const filteredBridges = useMemo(() => {
    const q = bridgeSearch.trim().toLowerCase()
    if (!q) return []
    return base.bridges
      .filter((b) => b.name.toLowerCase().includes(q) || b.id.toLowerCase().includes(q))
      .slice(0, 15)
  }, [base.bridges, bridgeSearch])

  const adminClosedCount = (effectiveEval?.blocked_bridge_ids ?? blockedBridgeIds).length
  const citizenClosedCount = closures?.closed_bridge_ids?.length ?? 0
  const adminDischarge = effectiveEval?.discharge_cusecs ?? discharge
  const isSyncedWithCitizen =
    isSyncedOverride !== undefined
      ? isSyncedOverride
      : Boolean(
          closures?.has_published_alert &&
            closures.discharge_cusecs === adminDischarge &&
            citizenClosedCount === adminClosedCount,
        )
  const syncTimeLabel = closures?.published_at ? closures.published_at.slice(11, 19) : null

  const cleanScenarioLabel =
    effectiveEval?.scenario_label?.replace(/^\[[^\]]+\]\s*/i, '') ??
    `Explore how disruptions affect ${base.city.name}.`
  const hasManualBlocks =
    blockedBridgeIds.length > 0 ||
    overrideOpenBridgeIds.length > 0 ||
    blockedStationIds.length > 0 ||
    blockedRoutePatternIds.length > 0

  return (
    <aside className={`anvexa-view-enter order-2 anvexa-scroll flex flex-col rounded-lg border border-line bg-paper shadow-[2px_2px_0_rgba(24,46,38,0.06)] lg:overflow-y-auto text-ink lg:min-h-0 ${dockRight ? "lg:order-3" : "lg:order-1"}`}>
      <button type="button" onClick={() => setMobileOpen((v) => !v)} aria-expanded={mobileOpen} className="flex min-h-10 w-full items-center justify-center gap-2 rounded-t-lg border-b border-line text-[12px] font-bold text-muted lg:hidden cursor-pointer shrink-0"><span className="h-1 w-9 rounded-full bg-[#738377]" aria-hidden="true" /><span>{mobileOpen ? "Hide planner controls" : "Show planner controls"}</span></button>
      <div className={`${mobileOpen ? "flex" : "hidden lg:flex"} flex-col gap-3 p-3.5`}>
      {/* Clean Editorial Masthead */}
      <div className="space-y-1.5 border-b border-line pb-2.5 shrink-0">
        <div className="flex items-center justify-between gap-2">
          <div className="inline-flex items-center gap-1.5 rounded-sm bg-signal px-2 py-0.5 text-[10.5px] font-extrabold uppercase tracking-wide text-forest">
            <CivicIcon name="grid" size={12} strokeWidth={2.2} />
            PLANNING WORKSPACE
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <span
              className={`inline-flex items-center rounded-sm border px-1.5 py-0.5 text-[9.5px] font-bold uppercase tracking-wide ${
                actualMode === 'prebaked'
                  ? 'border-[#e3c898] bg-[#fff4dc] text-[#794713]'
                  : 'border-[#bdd9ce] bg-mint text-teal'
              }`}
            >
              {actualMode === 'prebaked' ? 'PRE-BAKED' : actualMode.toUpperCase()}
            </span>
            {onToggleDock && (
              <button
                type="button"
                onClick={onToggleDock}
                title={dockRight ? 'Dock planner left' : 'Dock planner right'}
                aria-label={dockRight ? 'Dock planner left' : 'Dock planner right'}
                className="hidden lg:flex h-6 w-6 items-center justify-center rounded border border-line bg-surface text-ink hover:bg-mint cursor-pointer"
              >
                <CivicIcon name={dockRight ? 'left' : 'right'} size={12} />
              </button>
            )}
            {onCollapse && (
              <button
                type="button"
                onClick={onCollapse}
                title="Collapse panel for full-screen map"
                aria-label="Collapse planner panel"
                className="hidden lg:flex h-6 w-6 items-center justify-center rounded border border-line bg-surface text-ink hover:bg-mint cursor-pointer"
              >
                <CivicIcon name="minus" size={12} />
              </button>
            )}
          </div>
        </div>

        <div className="flex items-baseline justify-between gap-2">
          <h1 className="text-[24px] sm:text-[28px] leading-[.98] font-black tracking-[-.05em] text-ink">
            Admin Planner
          </h1>
          {effectiveBusy ? (
            <span
              role="status"
              aria-live="polite"
              className="inline-flex items-center gap-1 rounded-sm border border-[#e3c898] bg-[#fff4dc] px-1.5 py-0.5 text-[10px] font-bold text-[#794713] tabular-nums shrink-0"
            >
              <span className="h-1.5 w-1.5 rounded-full bg-[#a05414] animate-pulse" aria-hidden="true" />
              Running {(elapsedMs / 1000).toFixed(1)}s…
            </span>
          ) : lastTimingMs !== null && lastTimingMs !== undefined ? (
            <span className="inline-flex items-center gap-1 rounded-sm border border-[#bdd9ce] bg-mint px-1.5 py-0.5 text-[10px] font-bold text-teal tabular-nums shrink-0">
              Updated · {Math.round(lastTimingMs)} ms
            </span>
          ) : null}
        </div>
        <p className="text-[11.5px] text-muted truncate">{cleanScenarioLabel}</p>

        {/* 4 Task-Focused Navigation Tabs */}
        <nav
          role="tablist"
          aria-label="Admin workspace sections"
          className="mt-2 grid grid-cols-4 gap-1 rounded-md border border-line bg-surface p-0.5"
        >
          {(
            [
              ['overview', 'Overview'],
              ['impact', 'Impact'],
              ['sms', smsOpenCount > 0 ? `Help (${smsOpenCount})` : 'Help SMS'],
              ['settings', 'Settings'],
            ] as const
          ).map(([id, label]) => {
            const active = adminTab === id
            return (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setAdminTab(id)}
                className={`rounded-sm py-1.5 px-1 text-[11px] font-bold transition cursor-pointer whitespace-nowrap truncate ${
                  active
                    ? 'bg-forest text-paper'
                    : 'text-muted hover:bg-mint/60 hover:text-ink'
                }`}
              >
                {label}
              </button>
            )
          })}
        </nav>
      </div>

      {/* Active manual closures bar (only shown when user clicks items on map) */}
      {hasManualBlocks && (
        <div className="rounded-lg border border-hazard-line bg-hazard-soft p-2 space-y-1.5 shrink-0">
          <div className="flex items-center justify-between gap-2 text-[10px]">
            <span className="font-bold uppercase tracking-wide text-hazard">
              Manual Overrides (
              {blockedBridgeIds.length + overrideOpenBridgeIds.length + blockedStationIds.length + blockedRoutePatternIds.length})
            </span>
            <button
              type="button"
              onClick={() => {
                onResetBridges()
                onResetOverrides?.()
                onClearBlockedStations?.()
                onClearBlockedRoutePatterns?.()
              }}
              className="rounded border border-hazard-line bg-paper px-1.5 py-0.5 text-[9.5px] font-bold text-hazard hover:bg-[#fbe5e9] cursor-pointer"
            >
              Clear all
            </button>
          </div>
          <div className="flex flex-wrap gap-1">
            {blockedBridgeIds.map((bid) => {
              const bName = bridgeById.get(bid)?.name ?? bid
              return (
                <button
                  key={`br-${bid}`}
                  type="button"
                  onClick={() => onToggleBridge(bid)}
                  title="Click to re-open this bridge"
                  className="inline-flex items-center gap-1 rounded-sm border border-[#dba4ad] bg-paper px-1.5 py-0.5 text-[10px] font-semibold text-hazard hover:bg-[#fbe5e9] cursor-pointer"
                >
                  <span className="truncate max-w-[130px]">{bName}</span>
                  <span className="rounded bg-mint px-1 text-[9px] font-bold text-teal">Open</span>
                </button>
              )
            })}
            {overrideOpenBridgeIds.map((bid) => {
              const bName = bridgeById.get(bid)?.name ?? bid
              return (
                <button
                  key={`ov-${bid}`}
                  type="button"
                  onClick={() => onToggleBridge(bid)}
                  title="Flood-closed bridge overridden open — click to close again"
                  className="inline-flex items-center gap-1 rounded-sm border border-[#bdd9ce] bg-mint px-1.5 py-0.5 text-[10px] font-semibold text-teal hover:bg-[#cfe0c3] cursor-pointer"
                >
                  <span className="truncate max-w-[130px]">Re-opened: {bName}</span>
                  <span className="rounded bg-hazard px-1 text-[9px] font-bold text-paper">Close</span>
                </button>
              )
            })}
            {blockedStationIds.map((sid) => {
                const label = stationNameById.get(sid) ?? stationNameById.get(sid.toLowerCase()) ?? sid
                return (
                  <button
                    key={`st-${sid}`}
                    type="button"
                    onClick={() => onToggleStation?.(sid)}
                    className="inline-flex items-center gap-1 rounded-sm border border-[#dba4ad] bg-paper px-1.5 py-0.5 text-[10px] font-semibold text-hazard cursor-pointer"
                  >
                    <span className="truncate max-w-[130px]">Metro: {label}</span>×
                  </button>
                )
              })}
              {blockedRoutePatternIds.map((pid) => {
                const label = busLabelById.get(pid) ?? `Pattern #${pid}`
                return (
                  <button
                    key={`bp-${pid}`}
                    type="button"
                    onClick={() => onToggleRoutePattern?.(pid)}
                    className="inline-flex items-center gap-1 rounded-sm border border-[#a8cad9] bg-paper px-1.5 py-0.5 text-[10px] font-semibold text-[#065278] cursor-pointer"
                  >
                    <span className="truncate max-w-[130px]">Bus: {label}</span>×
                  </button>
                )
              })}
          </div>
        </div>
      )}

      {/* TAB 1: OVERVIEW — Calm, decision-first control room */}
      {adminTab === 'overview' && (
        <div key="tab-overview" className="anvexa-view-enter flex flex-col gap-3">
          {/* Live Admin -> Citizen Auto-Sync Bar */}
          <div
            role="status"
            aria-live="polite"
            className={`flex flex-col gap-1.5 rounded-md border px-2.5 py-2 text-[10.5px] ${
              autoSyncError
                ? 'border-hazard-line bg-hazard-soft text-hazard'
                : autoSyncing || publishing
                  ? 'border-[#e3c898] bg-[#fff4dc] text-[#794713]'
                  : isSyncedWithCitizen
                    ? 'border-[#bdd9ce] bg-mint/70 text-teal'
                    : 'border-[#e3c898] bg-[#fff4dc] text-[#794713]'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 min-w-0">
                <span
                  className={`h-2 w-2 shrink-0 rounded-full ${
                    autoSyncError
                      ? 'bg-hazard'
                      : autoSyncing || publishing
                        ? 'bg-[#a05414] animate-pulse'
                        : isSyncedWithCitizen
                          ? 'bg-teal'
                          : 'bg-[#a05414]'
                  }`}
                  aria-hidden="true"
                />
                <span className="truncate font-bold">
                  {autoSyncing || publishing
                    ? 'Syncing changes to citizens…'
                    : isSyncedWithCitizen
                      ? `Live synced to citizens · ${citizenClosedCount} closed${syncTimeLabel ? ` · ${syncTimeLabel}Z` : ''}`
                      : `Draft (${adminClosedCount}) vs Citizen (${citizenClosedCount} closed)`}
                </span>
              </div>
              <div className="flex items-center gap-1 shrink-0">
                {onToggleAutoSync && (
                  <button
                    type="button"
                    aria-pressed={autoSync}
                    onClick={() => onToggleAutoSync(!autoSync)}
                    className={`rounded border px-1.5 py-0.5 text-[9.5px] font-bold cursor-pointer ${
                      autoSync
                        ? 'border-forest bg-forest text-signal'
                        : 'border-line bg-paper text-muted hover:text-ink'
                    }`}
                  >
                    {autoSync ? 'Auto ON' : 'Auto OFF'}
                  </button>
                )}
                {!isSyncedWithCitizen && (
                  <button
                    type="button"
                    disabled={publishing || autoSyncing}
                    onClick={handlePublishClick}
                    className="rounded bg-forest px-2 py-0.5 text-[9.5px] font-bold text-signal hover:bg-teal hover:text-paper disabled:opacity-60 cursor-pointer"
                  >
                    {publishing || autoSyncing ? 'Syncing…' : 'Sync now'}
                  </button>
                )}
              </div>
            </div>
            {autoSyncError && (
              <div className="text-[10px] font-semibold leading-snug">{autoSyncError}</div>
            )}
            {!autoSyncError && !publishOpen && publishStatus && (
              <div
                className={`text-[10px] font-semibold leading-snug ${
                  publishStatus.isErr ? 'text-hazard' : 'text-teal'
                }`}
              >
                {publishStatus.msg}
              </div>
            )}
          </div>

          {/* Step 1: Pick Scenario */}
          <section className="space-y-2">
            <button
              type="button"
              aria-expanded={isOpen('scenario')}
              onClick={() => toggleSection('scenario')}
              className="flex w-full items-center justify-between gap-2 text-[13px] font-extrabold text-ink hover:text-teal cursor-pointer"
            >
              <span className="flex items-center gap-2">
                <span className="grid h-5 w-5 place-items-center rounded-full bg-forest text-[10.5px] font-bold text-paper">
                  1
                </span>
                Choose a scenario
              </span>
              <CivicIcon name={isOpen('scenario') ? 'down' : 'right'} size={14} className="text-muted" />
            </button>

            {isOpen('scenario') && (
              <div className="space-y-2">
            {presets.length > 0 && (
              <div className="grid grid-cols-2 gap-1.5" role="group" aria-label="Named scenario presets">
                {NAMED_PRESET_SPECS.map((spec) => {
                  const preset = presetMap.get(spec.id)
                  const isAvailable = Boolean(preset)
                  const isActive = activePresetId === spec.id
                  return (
                    <button
                      key={spec.id}
                      type="button"
                      disabled={!isAvailable}
                      aria-pressed={isActive}
                      title={preset?.description ?? spec.hint}
                      onClick={() => handlePresetClick(spec.id)}
                      className={`rounded-md border px-2.5 py-2 text-left transition ${
                        isActive
                          ? 'border-forest bg-signal text-forest font-extrabold cursor-pointer'
                          : isAvailable
                            ? 'border-line bg-surface text-ink hover:border-teal hover:bg-mint/45 font-bold cursor-pointer'
                            : 'border-line bg-surface/60 text-muted/65 cursor-not-allowed'
                      }`}
                    >
                      <div className="text-[11.5px] leading-tight truncate">{spec.label}</div>
                      {preset?.pct_cut_off !== undefined && (
                        <div className="text-[10px] font-semibold tabular-nums text-muted mt-0.5">
                          {preset.pct_cut_off}% cut off
                        </div>
                      )}
                    </button>
                  )
                })}
              </div>
            )}
            {localPresetErr && (
              <div className="text-[10.5px] text-hazard">Preset error: {localPresetErr}</div>
            )}
            {!onSelectPreset && localPresetId && (
              <div className="text-[10px] text-muted">
                Active preset: <strong className="text-ink">{localPresetId}</strong>
              </div>
            )}

            {/* Simple Flood Level Slider */}
            <div className="rounded-lg border border-line bg-surface p-2.5 space-y-1.5">
              <div className="flex items-center justify-between text-[11.5px]">
                <label htmlFor="discharge-slider" className="font-bold text-ink">
                  Flood level
                </label>
                <strong className="tabular-nums text-teal">
                  {fmtNum(effectiveEval?.discharge_cusecs ?? discharge)} cusecs
                  {effectiveEval ? ` · ${effectiveEval.stage_m.toFixed(1)} m` : ''}
                </strong>
              </div>
              <input
                id="discharge-slider"
                type="range"
                min={0}
                max={60000}
                step={1000}
                value={discharge}
                onChange={(e) => onDischargeChange(Number(e.target.value))}
                className="w-full accent-[#195842] cursor-pointer"
              />
              <div className="grid grid-cols-5 gap-1">
                {DISCHARGE_CHIPS.map((v) => {
                  const active = !activePresetId && discharge === v
                  return (
                    <button
                      key={v}
                      type="button"
                      aria-pressed={active}
                      onClick={() => onDischargeChange(v)}
                      className={`rounded-sm border py-1 text-[10.5px] font-bold tabular-nums transition cursor-pointer ${
                        active
                          ? 'border-forest bg-forest text-paper'
                          : 'border-line bg-paper text-ink hover:bg-mint/60'
                      }`}
                    >
                      {shortDischarge(v)}
                    </button>
                  )
                })}
              </div>

              <div className="pt-0.5 border-t border-line/70">
                <button
                  type="button"
                  aria-expanded={showThresholds}
                  onClick={() => setShowThresholds((v) => !v)}
                  className="flex w-full items-center justify-between pt-1 text-[10.5px] font-bold text-ink hover:text-teal cursor-pointer"
                >
                  <span>Bridges &amp; crossings (Open / Close)</span>
                  <CivicIcon name={showThresholds ? 'down' : 'right'} size={12} className="text-muted" />
                </button>
                {showThresholds && (
                  <div className="mt-1.5 space-y-1.5">
                    <input
                      type="search"
                      value={bridgeSearch}
                      onChange={(e) => setBridgeSearch(e.target.value)}
                      placeholder="Search any bridge name…"
                      className="w-full rounded border border-line bg-paper px-2 py-1 text-[11px] text-ink placeholder:text-muted/70"
                    />
                    <div className="anvexa-scroll flex max-h-48 flex-col gap-1 overflow-y-auto pr-0.5">
                      {bridgeSearch.trim() ? (
                        filteredBridges.length === 0 ? (
                          <div className="py-1.5 text-[10.5px] text-muted">No matching bridges.</div>
                        ) : (
                          filteredBridges.map((b) => {
                            const isClosed = closedBridgeSet.has(b.id)
                            const isOverrideOpen = overrideOpenSet.has(b.id)
                            const isPending = effectiveBusy && pendingBridgeId === b.id
                            return (
                              <div
                                key={b.id}
                                className={`flex items-center justify-between gap-1.5 rounded border px-2 py-1 text-[10.5px] ${
                                  isPending
                                    ? 'border-[#e3c898] bg-[#fff4dc]/70'
                                    : isOverrideOpen
                                      ? 'border-[#bdd9ce] bg-mint/45'
                                      : 'border-line bg-paper'
                                }`}
                              >
                                <button
                                  type="button"
                                  onClick={() =>
                                    hasValidCoords(b.lon, b.lat) && onFocusTarget?.(b.lon, b.lat, 15)
                                  }
                                  className="min-w-0 flex-1 text-left truncate font-semibold text-ink hover:text-teal cursor-pointer"
                                >
                                  {b.name}
                                </button>
                                <span className="text-[9.5px] tabular-nums text-muted shrink-0">
                                  {isOverrideOpen ? 're-opened' : shortDischarge(b.discharge_threshold)}
                                </span>
                                <button
                                  type="button"
                                  onClick={() => onToggleBridge(b.id)}
                                  className={`shrink-0 inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[9.5px] font-bold tabular-nums cursor-pointer ${
                                    isPending
                                      ? 'bg-[#a05414] text-paper'
                                      : isClosed
                                        ? 'bg-hazard text-paper hover:bg-[#7d1d34]'
                                        : 'border border-[#bdd9ce] bg-mint text-teal hover:bg-[#cfe0c3]'
                                  }`}
                                >
                                  {isPending && (
                                    <span className="h-1.5 w-1.5 rounded-full bg-signal animate-pulse" aria-hidden="true" />
                                  )}
                                  <span>
                                    {isPending
                                      ? `${(elapsedMs / 1000).toFixed(1)}s…`
                                      : isClosed
                                        ? 'Open'
                                        : 'Close'}
                                  </span>
                                </button>
                              </div>
                            )
                          })
                        )
                      ) : (
                        ladder.map((step, idx) => {
                          const dVal = Number(step.discharge_cusecs)
                          const active = !activePresetId && discharge === dVal
                          const stepLon = (step as { lon?: number }).lon
                          const stepLat = (step as { lat?: number }).lat
                          const matched = matchLadderBridge(step.locality, stepLon, stepLat)
                          const isClosed = matched ? closedBridgeSet.has(matched.id) : false
                          const isOverrideOpen = matched ? overrideOpenSet.has(matched.id) : false
                          const isPending = Boolean(matched && effectiveBusy && pendingBridgeId === matched.id)
                          return (
                            <div
                              key={`${dVal}-${idx}`}
                              className={`flex items-center justify-between gap-1.5 rounded border px-2 py-1 text-[10.5px] ${
                                isPending
                                  ? 'border-[#e3c898] bg-[#fff4dc]/70'
                                  : isOverrideOpen
                                    ? 'border-[#bdd9ce] bg-mint/45'
                                    : active
                                      ? 'border-[#0670a1] bg-[#eaf3f7]'
                                      : 'border-line bg-paper'
                              }`}
                            >
                              <button
                                type="button"
                                onClick={() => {
                                  onDischargeChange(dVal)
                                  const fLon = matched?.lon ?? stepLon
                                  const fLat = matched?.lat ?? stepLat
                                  if (fLon !== undefined && fLat !== undefined && hasValidCoords(fLon, fLat)) {
                                    onFocusTarget?.(fLon, fLat, 15)
                                  }
                                }}
                                className="flex min-w-0 flex-1 items-baseline gap-1.5 text-left cursor-pointer"
                              >
                                <strong className="shrink-0 tabular-nums text-teal">
                                  {shortDischarge(dVal)}
                                </strong>
                                <span className="truncate font-semibold text-ink">
                                  {shortLocality(step.locality)}
                                </span>
                              </button>
                              {matched && (
                                <button
                                  type="button"
                                  onClick={() => onToggleBridge(matched.id)}
                                  title={isClosed ? `Re-open ${matched.name}` : `Close ${matched.name}`}
                                  className={`shrink-0 inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[9.5px] font-bold tabular-nums cursor-pointer ${
                                    isPending
                                      ? 'bg-[#a05414] text-paper'
                                      : isClosed
                                        ? 'bg-hazard text-paper hover:bg-[#7d1d34]'
                                        : 'border border-[#bdd9ce] bg-mint text-teal hover:bg-[#cfe0c3]'
                                  }`}
                                >
                                  {isPending && (
                                    <span className="h-1.5 w-1.5 rounded-full bg-signal animate-pulse" aria-hidden="true" />
                                  )}
                                  <span>
                                    {isPending
                                      ? `${(elapsedMs / 1000).toFixed(1)}s…`
                                      : isClosed
                                        ? 'Open'
                                        : 'Close'}
                                  </span>
                                </button>
                              )}
                            </div>
                          )
                        })
                      )}
                    </div>
                  </div>
                )}
              </div>
            </div>
              </div>
            )}
          </section>

          {/* 4 Headline KPIs (2x2 clean grid) */}
          {k && (
            <section className="grid grid-cols-2 gap-2" aria-label="Scenario KPIs">
              <div className="rounded-lg border border-hazard-line bg-hazard-soft px-3 py-2">
                <div className="text-[10px] font-bold uppercase tracking-wide text-hazard">
                  People cut off
                </div>
                <div className="text-[22px] font-black text-hazard tabular-nums leading-tight mt-0.5">
                  {k.pct_cut_off}%
                </div>
                <div className="text-[10px] text-muted tabular-nums">
                  {fmtNum(k.cut_off_people)} / {fmtNum(k.total_people)}
                </div>
              </div>

              <div className="rounded-lg border border-line bg-surface px-3 py-2">
                <div className="text-[10px] font-bold uppercase tracking-wide text-muted">
                  Added delay
                </div>
                <div className="text-[22px] font-black text-ink tabular-nums leading-tight mt-0.5">
                  {fmtSignedMin(k.fixed_cohort_delta_s)}
                </div>
                <div className="text-[10px] text-muted tabular-nums">
                  Base {fmtMin(k.baseline_mean_s)}
                </div>
              </div>

              <div className="rounded-lg border border-line bg-surface px-3 py-2">
                <div className="text-[10px] font-bold uppercase tracking-wide text-muted">
                  P90 travel time
                </div>
                <div className="text-[18px] font-black text-ink tabular-nums leading-tight mt-0.5">
                  {fmtMin(k.p90_scenario_fixed_s)}
                </div>
                <div className="text-[10px] text-muted tabular-nums">
                  Base {fmtMin(k.p90_base_s)}
                </div>
              </div>

              <div className="rounded-lg border border-line bg-surface px-3 py-2">
                <div className="text-[10px] font-bold uppercase tracking-wide text-muted">
                  All-three access
                </div>
                <div className="text-[18px] font-black text-teal tabular-nums leading-tight mt-0.5">
                  {k.pct_all_three !== null && k.pct_all_three !== undefined ? `${k.pct_all_three}%` : '—'}
                </div>
                <div className="text-[10px] text-muted tabular-nums truncate">
                  {k.all_three_loss_pp !== null && k.all_three_loss_pp !== undefined
                    ? `Loss ${fmtSignedPct(-k.all_three_loss_pp)}`
                    : 'Hosp · School · Market'}
                </div>
              </div>
            </section>
          )}

          {metroClosed.length > 0 && (
            <div className="rounded-md border border-[#e3c898] bg-[#fff4dc] px-3 py-1.5 text-[11px] text-[#794713]">
              <strong>Underground Metro Closed:</strong> {metroClosed.join(', ')}
            </div>
          )}

          {/* Step 2: Recovery Plans (compact & clear) */}
          {effectiveRec && (
            <section className="space-y-1.5">
              <button
                type="button"
                aria-expanded={isOpen('recovery')}
                onClick={() => toggleSection('recovery')}
                className="flex w-full items-center justify-between gap-2 text-[13px] font-extrabold text-ink hover:text-teal cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  <span className="grid h-5 w-5 place-items-center rounded-full bg-forest text-[10.5px] font-bold text-paper">
                    2
                  </span>
                  Compare recovery plans
                </span>
                <span className="flex items-center gap-1.5 text-[10.5px] font-semibold text-muted tabular-nums">
                  K={effectiveRec.shuttle_k}
                  <CivicIcon name={isOpen('recovery') ? 'down' : 'right'} size={14} />
                </span>
              </button>
              {isOpen('recovery') && (
              <div className="flex flex-col gap-1.5">
                {effectiveRec.plans.map((p) => {
                  const hasCapped =
                    p.people_restored_capped !== undefined && p.people_restored_capped !== null
                  const isPlanC = p.plan_id === 'C'
                  const stFeasible = Number(p.short_turns_feasible_total ?? 0)
                  const stApplied = Number(p.short_turns_applied_count ?? p.short_turn_extensions_count ?? 0)
                  const fleetBuses = Number(p.fleet_needed_buses ?? 0)
                  const restShortTurns = Number(p.people_restored_by_short_turns ?? 0)
                  const restShuttles = Number(p.people_restored_by_shuttles ?? 0)

                  return (
                    <div
                      key={p.plan_id}
                      className={`rounded-md border px-2.5 py-2 text-[11.5px] space-y-1 ${
                        isPlanC ? 'border-[#bdd9ce] bg-mint/55' : 'border-line bg-surface'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-extrabold text-ink truncate">{p.name}</span>
                        <span
                          className={`inline-flex items-center rounded-sm border px-1.5 py-0.5 text-[9.5px] font-bold ${crowdPillClass(
                            p.crowding_flag,
                          )}`}
                        >
                          {crowdLabel(p.crowding_flag)}
                        </span>
                      </div>
                      <div className="flex items-center justify-between gap-2 text-[11px] tabular-nums text-muted">
                        <span>
                          Cut off: <strong className="text-ink">{p.pct_cut_off}%</strong>
                        </span>
                        <span>
                          Restored:{' '}
                          <strong className="text-teal">
                            {fmtNum(hasCapped ? p.people_restored_capped : p.people_restored)}
                          </strong>
                        </span>
                      </div>
                      {isPlanC && (
                        <>
                          <button
                            type="button"
                            onClick={() => setPlanCDetailsOpen((v) => !v)}
                            className="flex items-center gap-1 text-[10px] font-bold text-teal hover:underline cursor-pointer"
                          >
                            <span>{planCDetailsOpen ? 'Hide Plan C details' : 'Plan C fleet details'}</span>
                            <CivicIcon name={planCDetailsOpen ? 'down' : 'right'} size={11} />
                          </button>
                          {planCDetailsOpen && (
                            <div className="grid grid-cols-2 gap-1.5 pt-1 border-t border-line/80 text-[10px] tabular-nums">
                              <div className="rounded bg-paper border border-line px-2 py-1">
                                <span className="text-muted">Short-turns:</span>{' '}
                                <strong>{fmtNum(stApplied)} / {fmtNum(stFeasible)}</strong>
                              </div>
                              <div className="rounded bg-paper border border-line px-2 py-1">
                                <span className="text-muted">Fleet buses:</span>{' '}
                                <strong>{fmtNum(fleetBuses)}</strong>
                              </div>
                              <div className="rounded bg-paper border border-line px-2 py-1">
                                <span className="text-muted">By short-turns:</span>{' '}
                                <strong className="text-teal">{fmtNum(restShortTurns)}</strong>
                              </div>
                              <div className="rounded bg-paper border border-line px-2 py-1">
                                <span className="text-muted">By shuttles:</span>{' '}
                                <strong className="text-[#0670a1]">{fmtNum(restShuttles)}</strong>
                              </div>
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  )
                })}
              </div>
              )}
            </section>
          )}

          {/* Quick Publish Drawer */}
          {publishOpen && (
            <section className="rounded-lg border border-forest bg-surface p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-extrabold uppercase tracking-wider text-forest">
                  Publish advisory to citizens
                </span>
                <button
                  type="button"
                  onClick={() => setPublishOpen(false)}
                  aria-label="Close publish drawer"
                  className="text-muted hover:text-ink cursor-pointer"
                >
                  <CivicIcon name="close" size={14} />
                </button>
              </div>
              <input
                type="text"
                placeholder="Short advisory note for riders…"
                value={advisoryNote}
                onChange={(e) => setAdvisoryNote(e.target.value)}
                className="w-full rounded-md border border-line bg-paper px-2.5 py-1.5 text-[12px]"
              />
              <input
                type="password"
                placeholder="Admin token (if configured)"
                value={adminToken}
                onChange={(e) => setAdminToken(e.target.value)}
                className="w-full rounded-md border border-line bg-paper px-2.5 py-1.5 text-[12px]"
              />
              <button
                type="button"
                onClick={handlePublishClick}
                disabled={publishing}
                className="w-full rounded-md bg-teal py-2 text-[12px] font-bold text-paper hover:bg-forest disabled:opacity-60 cursor-pointer"
              >
                {publishing ? 'Publishing…' : 'Confirm & Publish'}
              </button>
              {publishStatus && (
                <div
                  className={`text-[11px] font-semibold ${
                    publishStatus.isErr ? 'text-hazard' : 'text-teal'
                  }`}
                >
                  {publishStatus.msg}
                </div>
              )}
            </section>
          )}

          {/* Bottom Action Row */}
          <div className="grid grid-cols-2 gap-2 pt-1">
            <button
              type="button"
              onClick={() => setPublishOpen((v) => !v)}
              className="inline-flex min-h-10 items-center justify-center gap-1.5 rounded-md bg-forest px-3 text-[12px] font-bold text-paper hover:bg-teal cursor-pointer"
            >
              <CivicIcon name="lock" size={14} />
              <span>Publish</span>
            </button>
            <a
              href={csvHref}
              target="_blank"
              rel="noreferrer"
              className="inline-flex min-h-10 items-center justify-center gap-1.5 rounded-md border border-line bg-paper px-3 text-[12px] font-bold text-ink hover:bg-mint"
            >
              <CivicIcon name="download" size={14} />
              <span>Export CSV</span>
            </a>
          </div>
          <p className="text-[10.5px] text-muted text-center">
            {transit && (transit.metro_stations.length > 0 || transit.bus_patterns.length > 0)
              ? `Click bridges, Metro (${transit.metro_stations.length}), or bus routes (${transit.bus_patterns.length}) on the map.`
              : 'Click bridges or corridors on the map to test closures.'}
          </p>
        </div>
      )}

      {/* TAB 2: IMPACT — Deep analytics for planners & judges */}
      {adminTab === 'impact' && (
        <div key="tab-impact" className="anvexa-view-enter flex flex-col gap-3">
          {k && (
            <section className="grid grid-cols-2 gap-2" aria-label="Detailed KPIs">
              <div className="rounded-lg border border-line bg-surface px-2.5 py-2">
                <div className="text-[9.5px] font-bold uppercase text-muted">Excess P90</div>
                <div className="text-sm font-black text-ink tabular-nums">
                  {k.excess_time_p90_s !== null && k.excess_time_p90_s !== undefined
                    ? fmtMin(k.excess_time_p90_s)
                    : '—'}
                </div>
              </div>
              <div className="rounded-lg border border-line bg-surface px-2.5 py-2">
                <div className="text-[9.5px] font-bold uppercase text-muted">Person-min lost</div>
                <div className="text-sm font-black text-ink tabular-nums">
                  {k.person_minutes_lost !== null && k.person_minutes_lost !== undefined
                    ? fmtNum(k.person_minutes_lost)
                    : '—'}
                </div>
              </div>
              <div className="rounded-lg border border-line bg-surface px-2.5 py-2">
                <div className="text-[9.5px] font-bold uppercase text-muted">Worst Ward</div>
                <div className="text-[11.5px] font-bold text-ink truncate">
                  {k.worst_ward_name || 'None'}
                </div>
                <div className="text-[9.5px] text-muted tabular-nums">
                  {k.worst_ward_cut_off_pct}% · {k.unreachable_facilities_count} down
                </div>
              </div>
              <div className="rounded-lg border border-line bg-surface px-2.5 py-2">
                <div className="text-[9.5px] font-bold uppercase text-muted">Isolated Areas</div>
                <div className="text-sm font-black text-hazard tabular-nums">
                  {fmtNum(k.isolated_neighbourhoods_count ?? 0)}
                </div>
                {k.transit_only_cut_off_pct !== undefined && k.transit_only_cut_off_pct !== null && (
                  <div className="text-[9.5px] text-[#794713] tabular-nums">
                    Transit-only: {k.transit_only_cut_off_pct}%
                  </div>
                )}
              </div>
            </section>
          )}

          {/* Network Crowding */}
          {(crowdedCorridors.length > 0 || nAmberRoutes > 0 || nRedRoutes > 0) && (
            <section className="rounded-lg border border-line bg-surface p-3 space-y-2">
              <button
                type="button"
                aria-expanded={isOpen('crowding')}
                onClick={() => toggleSection('crowding')}
                className="flex w-full items-center justify-between gap-1.5 text-left cursor-pointer"
              >
                <div>
                  <h3 className="text-[10.5px] font-extrabold uppercase tracking-wider text-ink">
                    Network Crowding
                  </h3>
                  <p className="text-[10px] text-muted">All-or-nothing stress screening</p>
                </div>
                <span className="flex items-center gap-1.5 shrink-0">
                  {calibrationStatus === 'uncalibrated' && (
                    <span className="rounded-sm border border-[#e3c898] bg-[#fff4dc] px-1.5 py-0.5 text-[9px] font-bold text-[#794713]">
                      UNCALIBRATED
                    </span>
                  )}
                  <CivicIcon name={isOpen('crowding') ? 'down' : 'right'} size={13} className="text-muted" />
                </span>
              </button>
              {isOpen('crowding') && (
              <div className="space-y-2">
              <div className="grid grid-cols-3 gap-1.5 text-center tabular-nums text-[10.5px]">
                <div className="rounded border border-[#e3c898] bg-[#fff4dc] py-1">
                  <div className="text-[9px] font-semibold text-[#794713]">Amber</div>
                  <div className="font-bold text-[#a05414]">{fmtNum(nAmberRoutes)}</div>
                </div>
                <div className="rounded border border-hazard-line bg-hazard-soft py-1">
                  <div className="text-[9px] font-semibold text-hazard">Red</div>
                  <div className="font-bold text-hazard">{fmtNum(nRedRoutes)}</div>
                </div>
                <div className="rounded border border-line bg-paper py-1">
                  <div className="text-[9px] font-semibold text-muted">Base Red</div>
                  <div className="font-bold text-ink">{(baselineRedShare * 100).toFixed(1)}%</div>
                </div>
              </div>
              {crowdedCorridors.length > 0 && (
                <div className="anvexa-scroll max-h-44 overflow-y-auto">
                  <table className="w-full border-collapse text-[10.5px] tabular-nums">
                    <thead className="sticky top-0 bg-surface border-b border-line text-muted">
                      <tr>
                        <th className="py-1 px-1 text-left text-[9px] font-bold uppercase">Route</th>
                        <th className="py-1 px-1 text-center text-[9px] font-bold uppercase">Flag</th>
                        <th className="py-1 px-1 text-right text-[9px] font-bold uppercase">Ratio</th>
                      </tr>
                    </thead>
                    <tbody>
                      {crowdedCorridors.map((c, idx) => {
                        const ratio = c.scen_ratio ?? c.max_segment_ratio ?? 0
                        const mid = midpointOfCoords(c.coords)
                        return (
                          <tr
                            key={`${c.pattern_id}-${idx}`}
                            onClick={() => mid && onFocusTarget?.(mid[0], mid[1], 14)}
                            className={`border-b border-line/60 ${mid ? 'cursor-pointer hover:bg-mint/45' : ''}`}
                          >
                            <td className="py-1 px-1 max-w-[140px] truncate font-semibold text-ink">
                              {c.route_name}
                            </td>
                            <td className="py-1 px-1 text-center">
                              <span
                                className={`inline-flex rounded-sm border px-1 py-0 text-[9px] font-bold uppercase ${crowdPillClass(
                                  c.crowding_flag,
                                )}`}
                              >
                                {c.crowding_flag}
                              </span>
                            </td>
                            <td className="py-1 px-1 text-right font-semibold">
                              {Number.isFinite(ratio) ? `${ratio.toFixed(2)}×` : '—'}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              )}
              </div>
              )}
            </section>
          )}

          {/* Unreachable Facilities */}
          {effectiveEval && effectiveEval.unreachable_facilities.length > 0 && (
            <section className="rounded-lg border border-hazard-line bg-hazard-soft p-3 space-y-1.5">
              <button
                type="button"
                aria-expanded={isOpen('unreachable')}
                onClick={() => toggleSection('unreachable')}
                className="flex w-full items-center justify-between text-[10.5px] font-extrabold uppercase text-hazard cursor-pointer"
              >
                <span>Unreachable Facilities</span>
                <span className="flex items-center gap-1 tabular-nums">
                  {effectiveEval.unreachable_facilities.length} down
                  <CivicIcon name={isOpen('unreachable') ? 'down' : 'right'} size={13} />
                </span>
              </button>
              {isOpen('unreachable') && (
              <div className="anvexa-scroll flex flex-col gap-1 max-h-36 overflow-y-auto pr-0.5">
                {effectiveEval.unreachable_facilities.map((u) => {
                  const fac = facilityById.get(u.facility_id)
                  const canFocus = Boolean(fac && hasValidCoords(fac.lon, fac.lat))
                  return (
                    <button
                      key={u.facility_id}
                      type="button"
                      onClick={() => canFocus && fac && onFocusTarget?.(fac.lon, fac.lat, 15)}
                      className="w-full text-left rounded border border-hazard-line bg-paper px-2 py-1 text-[10.5px] hover:bg-[#fbe5e9] cursor-pointer"
                    >
                      <div className="font-bold text-ink truncate">{u.name}</div>
                      <div className="text-[9.5px] text-hazard">{u.reason}</div>
                    </button>
                  )
                })}
              </div>
              )}
            </section>
          )}

          {/* Criticality Rankings */}
          {criticality && (
            <section className="rounded-lg border border-line bg-surface p-3 space-y-2">
              <button
                type="button"
                aria-expanded={isOpen('criticality')}
                onClick={() => toggleSection('criticality')}
                className="flex w-full items-center justify-between text-[10.5px] font-extrabold uppercase tracking-wider text-ink cursor-pointer"
              >
                <span>Criticality Rankings</span>
                <span className="flex items-center gap-1.5 normal-case font-medium text-muted">
                  Click to block
                  <CivicIcon name={isOpen('criticality') ? 'down' : 'right'} size={13} />
                </span>
              </button>
              {isOpen('criticality') && (
              <div className="space-y-2">
              <div className="grid grid-cols-3 gap-1 rounded border border-line bg-paper p-0.5">
                {(
                  [
                    ['bridges', `Bridges (${bridges.length})`],
                    ['arterials', `Roads (${arterials.length})`],
                    ['transit', `Transit (${critTransit.length})`],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    aria-pressed={critTab === key}
                    onClick={() => setCritTab(key)}
                    className={`rounded-sm py-1 text-[10px] font-bold cursor-pointer ${
                      critTab === key ? 'bg-forest text-paper' : 'text-muted hover:text-ink'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <div className="anvexa-scroll max-h-48 overflow-y-auto">
                <table className="w-full border-collapse text-[10.5px] tabular-nums">
                  <thead className="sticky top-0 bg-surface text-muted border-b border-line">
                    <tr>
                      <th className="py-1 px-1 text-left text-[9px] font-bold uppercase">#</th>
                      <th className="py-1 px-1 text-left text-[9px] font-bold uppercase">Asset</th>
                      <th className="py-1 px-1 text-right text-[9px] font-bold uppercase">Cut%</th>
                      <th className="py-1 px-1 text-right text-[9px] font-bold uppercase">Route</th>
                    </tr>
                  </thead>
                  <tbody>
                    {critRows.length === 0 ? (
                      <tr>
                        <td colSpan={4} className="py-3 text-center text-muted">
                          No {critTab} data for this snapshot.
                        </td>
                      </tr>
                    ) : (
                      critRows.map((item, idx) => {
                        const bid = String(
                          item.bridge_id || item.edge_id || item.pattern_id || item.id || '',
                        )
                        const isTransit = critTab === 'transit'
                        const normPid = isTransit ? bid.replace(/^pattern:/, '') : bid
                        const isBlocked = isTransit
                          ? Boolean(
                              normPid &&
                                (effectiveEval?.blocked_route_pattern_ids ?? blockedRoutePatternIds).includes(
                                  normPid,
                                ),
                            )
                          : Boolean(
                              bid && (effectiveEval?.blocked_bridge_ids ?? blockedBridgeIds).includes(bid),
                            )
                        const name = item.name || item.label || item.route_name || bid || '—'
                        const cutPct =
                          item.cut_off_pct_if_closed !== undefined
                            ? `${item.cut_off_pct_if_closed}%`
                            : item.cut_off_pct !== undefined
                              ? `${item.cut_off_pct}%`
                              : '—'
                        const hasCoords = hasValidCoords(item.lon, item.lat)
                        return (
                          <tr
                            key={`${bid}-${idx}`}
                            className={`border-b border-line/60 ${
                              isBlocked ? 'bg-hazard-soft text-hazard font-bold' : 'text-ink'
                            }`}
                          >
                            <td className="py-1 px-1">{item.rank ?? idx + 1}</td>
                            <td className="py-1 px-1 max-w-[130px]">
                              <button
                                type="button"
                                onClick={() => hasCoords && onFocusTarget?.(item.lon, item.lat, 14.5)}
                                className="w-full truncate text-left hover:text-teal cursor-pointer"
                              >
                                {name}
                              </button>
                            </td>
                            <td className="py-1 px-1 text-right">{cutPct}</td>
                            <td className="py-1 px-1 text-right">
                              <button
                                type="button"
                                onClick={() => {
                                  if (isTransit && normPid) onToggleRoutePattern?.(normPid)
                                  else if (bid) onToggleBridge(bid)
                                }}
                                className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[9.5px] font-bold tabular-nums cursor-pointer ${
                                  !isTransit && effectiveBusy && pendingBridgeId === bid
                                    ? 'bg-[#a05414] text-paper'
                                    : isBlocked
                                      ? 'bg-hazard text-paper hover:bg-[#7d1d34]'
                                      : 'border border-[#bdd9ce] bg-mint text-teal hover:bg-[#cfe0c3]'
                                }`}
                              >
                                {!isTransit && effectiveBusy && pendingBridgeId === bid && (
                                  <span className="h-1.5 w-1.5 rounded-full bg-signal animate-pulse" aria-hidden="true" />
                                )}
                                <span>
                                  {!isTransit && effectiveBusy && pendingBridgeId === bid
                                    ? `${(elapsedMs / 1000).toFixed(1)}s…`
                                    : isBlocked
                                      ? 'Open'
                                      : 'Close'}
                                </span>
                              </button>
                            </td>
                          </tr>
                        )
                      })
                    )}
                  </tbody>
                </table>
              </div>
              </div>
              )}
            </section>
          )}

          {/* Resilience Analytics */}
          <section className="rounded-lg border border-line bg-surface p-3 space-y-2">
            <button
              type="button"
              aria-expanded={isOpen('resilience')}
              onClick={() => toggleSection('resilience')}
              className="flex w-full items-center justify-between gap-2 cursor-pointer"
            >
              <h3 className="text-[10.5px] font-extrabold uppercase tracking-wider text-ink">
                Resilience Analytics
              </h3>
              <span className="flex items-center gap-1.5 shrink-0">
                {mc && (
                  <span className="rounded-sm border border-[#bfd9e5] bg-[#eaf3f7] px-1.5 py-0.5 text-[9.5px] font-bold text-[#0670a1] tabular-nums">
                    MC N={mc.n_samples}
                  </span>
                )}
                <CivicIcon name={isOpen('resilience') ? 'down' : 'right'} size={13} className="text-muted" />
              </span>
            </button>
            {isOpen('resilience') && (
            <div>
            {extrasLoading && !extras ? (
              <div className="text-[11px] text-muted py-1">Loading Monte Carlo &amp; Kendall τ-b…</div>
            ) : !extras ? (
              <div className="text-[11px] text-muted">
                Resilience extras not available for this city snapshot.
              </div>
            ) : (
              <div className="space-y-2">
                <div className="grid grid-cols-2 gap-1.5 tabular-nums">
                  <div className="rounded border border-[#bdd9ce] bg-mint/60 px-2 py-1.5">
                    <div className="text-[9.5px] font-bold text-teal">P(cut off ≥ 10k)</div>
                    <div className="text-sm font-black text-teal">
                      {pCutoffGe10k !== undefined ? `${(pCutoffGe10k * 100).toFixed(2)}%` : '—'}
                    </div>
                  </div>
                  <div className="rounded border border-line bg-paper px-2 py-1.5">
                    <div className="text-[9.5px] font-bold text-muted">MC Mean Cut-Off</div>
                    <div className="text-sm font-black text-ink">
                      {mc?.scenario_cut_off_people
                        ? fmtNum(mc.scenario_cut_off_people.mean)
                        : '—'}
                    </div>
                  </div>
                </div>
                {tauInfo && (
                  <KendallTauChart
                    tau={tauInfo.tau}
                    ciLow={tauInfo.ci_95_low}
                    ciHigh={tauInfo.ci_95_high}
                    pValue={tauInfo.p}
                    nBridges={tauInfo.n_bridges}
                  />
                )}
                {mc?.per_bridge_conditional_contribution &&
                  mc.per_bridge_conditional_contribution.length > 0 && (
                    <MonteCarloBarChart
                      items={mc.per_bridge_conditional_contribution}
                      thresholdPeople={mc.threshold_people}
                    />
                  )}
                {robust && (
                  <div className="rounded border border-[#bdd9ce] bg-mint/50 px-2.5 py-1.5 text-[10.5px] text-ink/85">
                    <strong className="text-teal">Robust network:</strong>{' '}
                    {robust.n_nonzero_cutoff_bridges}/{robust.n_river_bridges} bridges cut off &gt;0 people individually.
                  </div>
                )}
              </div>
            )}
            </div>
            )}
          </section>

          {/* Threshold Sensitivity */}
          {sweep.length > 0 && (
            <section className="rounded-lg border border-line bg-surface p-3 space-y-1.5">
              <button
                type="button"
                aria-expanded={isOpen('sensitivity')}
                onClick={() => toggleSection('sensitivity')}
                className="flex w-full items-center justify-between text-[10.5px] font-extrabold uppercase tracking-wider text-ink cursor-pointer"
              >
                <span>Threshold Sensitivity</span>
                <CivicIcon name={isOpen('sensitivity') ? 'down' : 'right'} size={13} className="text-muted" />
              </button>
              {isOpen('sensitivity') && sweep.map((pt) => (
                <div
                  key={pt.threshold_min}
                  className="grid grid-cols-[34px_1fr_44px] items-center gap-2 text-[11px] tabular-nums"
                >
                  <span className="text-muted font-semibold">{pt.threshold_min}m</span>
                  <div className="h-2 rounded-full bg-paper border border-line overflow-hidden">
                    <div
                      className="h-full rounded-full bg-teal"
                      style={{ width: `${(pt.pct_cut_off / maxPct) * 100}%` }}
                    />
                  </div>
                  <strong className="text-right text-ink">{pt.pct_cut_off}%</strong>
                </div>
              ))}
            </section>
          )}
        </div>
      )}

      {/* TAB 3: HELP SMS INBOX — Dedicated view for incoming citizen help messages */}
      {adminTab === 'sms' && (
        <div key="tab-sms" className="anvexa-view-enter flex flex-col gap-3">
          <div className="rounded-lg border border-line bg-surface p-3 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h2 className="text-[13px] font-extrabold text-ink">
                  Help Inbox · Live &amp; SMS ({smsOpenCount} open)
                </h2>
                <p className="text-[10.5px] text-muted">
                  Real-time Citizen condition alerts (Emergency / Transport / OK) &amp; offline SMS
                </p>
              </div>
              <button
                type="button"
                disabled={smsLoading}
                onClick={() => {
                  smsAbortRef.current?.abort()
                  const ctrl = new AbortController()
                  smsAbortRef.current = ctrl
                  const reqCity = base.city.id
                  setSmsLoading(true)
                  setSmsInboxMsg(null)
                  fetchCityReports(reqCity, adminToken, ctrl.signal, { limit: 30, offset: 0 })
                    .then((res) => {
                      if (ctrl.signal.aborted || activeCityIdRef.current !== reqCity) return
                      updateSmsReports(res.reports, res.open_count)
                      setSmsHasMore(Boolean(res.has_more))
                      setSmsTotalCount(res.total_count ?? res.reports.length)
                      if (res.reports.length === 0) setSmsInboxMsg('No help requests received yet.')
                    })
                    .catch((err: unknown) => {
                      if (ctrl.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
                      setSmsInboxMsg(err instanceof Error ? err.message : String(err))
                    })
                    .finally(() => {
                      if (!ctrl.signal.aborted) setSmsLoading(false)
                    })
                }}
                className="rounded-md bg-forest px-2.5 py-1.5 text-[11px] font-bold text-paper hover:bg-teal disabled:opacity-60 cursor-pointer shrink-0"
              >
                {smsLoading ? 'Loading…' : 'Load Inbox'}
              </button>
            </div>

            <input
              type="password"
              placeholder="Admin token (if ANVEXA_ADMIN_TOKEN set)"
              value={adminToken}
              onChange={(e) => setAdminToken(e.target.value)}
              className="w-full rounded-md border border-line bg-paper px-2.5 py-1.5 text-[11.5px]"
            />

            <p className="flex items-center gap-1.5 text-[10px] font-semibold text-teal">
              <CivicIcon name="lock" size={12} />
              Phone numbers are SHA-256 hashed before saving.
            </p>
          </div>

          {smsInboxMsg && (
            <div className="rounded-md border border-line bg-surface px-3 py-2 text-[11.5px] text-muted">
              {smsInboxMsg}
            </div>
          )}

          {smsReports.length > 0 && (
            <div className="flex flex-col gap-2">
              {smsReports.map((rep) => {
                const isEmerg = rep.kind === 'emergency' || rep.kind === 'assist'
                const isTrans = rep.kind === 'transport'
                const isSafe = rep.kind === 'safe'
                const kindBadgeCls = isEmerg
                  ? 'border-hazard bg-hazard text-paper'
                  : isTrans
                    ? 'border-[#a05414] bg-[#fff4dc] text-[#794713]'
                    : isSafe
                      ? 'border-[#bdd9ce] bg-mint text-teal'
                      : 'border-line bg-paper text-ink'
                return (
                <div
                  key={rep.id}
                  className={`rounded-lg border p-2.5 text-[11.5px] space-y-1.5 ${
                    isEmerg && rep.status === 'open'
                      ? 'border-hazard-line bg-hazard-soft/60'
                      : isTrans && rep.status === 'open'
                        ? 'border-[#e3c898] bg-[#fff4dc]/50'
                        : 'border-line bg-surface'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className={`rounded-sm border px-1.5 py-0.5 text-[9.5px] font-extrabold uppercase shrink-0 ${kindBadgeCls}`}>
                        {rep.kind}
                      </span>
                      <span className="font-bold text-ink truncate text-[11px]">
                        {rep.profile}
                      </span>
                      <span className="rounded-sm bg-paper border border-line px-1 py-0 text-[9px] font-semibold text-muted shrink-0">
                        {rep.source === 'citizen_app' ? 'Live' : 'SMS'}
                      </span>
                    </div>
                    <span
                      className={`rounded-sm border px-1.5 py-0.5 text-[9.5px] font-bold uppercase shrink-0 ${
                        rep.status === 'open'
                          ? 'border-hazard-line bg-hazard-soft text-hazard'
                          : 'border-[#bdd9ce] bg-mint text-teal'
                      }`}
                    >
                      {rep.status}
                    </span>
                  </div>
                  {rep.note && <div className="text-ink/90">{rep.note}</div>}
                  <div className="flex items-center justify-between gap-2 text-[10px] text-muted">
                    <button
                      type="button"
                      onClick={() => onFocusTarget?.(rep.lon, rep.lat, 15)}
                      className="font-mono font-semibold text-teal hover:underline cursor-pointer"
                    >
                      {rep.lat.toFixed(4)}, {rep.lon.toFixed(4)}
                    </button>
                    <span>{rep.sender_hash}</span>
                  </div>
                  {rep.status === 'open' && (
                    <div className="flex gap-1.5 pt-0.5">
                      {(
                        [
                          ['acknowledged', 'Acknowledge', 'border border-[#bdd9ce] bg-mint text-teal'],
                          ['dismissed', 'Dismiss', 'border border-line bg-paper text-muted hover:text-ink'],
                        ] as const
                      ).map(([targetStatus, btnLabel, btnCls]) => (
                        <button
                          key={targetStatus}
                          type="button"
                          onClick={() => {
                            // Optimistic UI update — revert only this item on error so concurrent actions aren't wiped
                            const reqCity = base.city.id
                            const targetId = rep.id
                            const prevStatus = rep.status
                            const optimistic = smsReports.map((it) =>
                              it.id === targetId ? { ...it, status: targetStatus } : it,
                            )
                            const nextOpen = Math.max(0, smsOpenCount - 1)
                            updateSmsReports(optimistic, nextOpen)
                            setSmsInboxMsg(null)
                            resolveCityReport(reqCity, targetId, targetStatus, adminToken).catch(
                              (err: unknown) => {
                                if (activeCityIdRef.current !== reqCity) return
                                setSmsReportsLocal((curr) => {
                                  const src = curr.length > 0 ? curr : smsReports
                                  const reverted = src.map((it) =>
                                    it.id === targetId ? { ...it, status: prevStatus } : it,
                                  )
                                  setSmsOpenCountLocal((c) => {
                                    const restoredOpen = c + 1
                                    onSmsReportsChange?.(reverted, restoredOpen)
                                    return restoredOpen
                                  })
                                  return reverted
                                })
                                setSmsInboxMsg(
                                  `Update reverted: ${err instanceof Error ? err.message : String(err)}`,
                                )
                              },
                            )
                          }}
                          className={`rounded px-2.5 py-1 text-[10.5px] font-bold cursor-pointer ${btnCls}`}
                        >
                          {btnLabel}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
                )
              })}
              {smsHasMore && (
                <button
                  type="button"
                  disabled={smsLoadingMore}
                  onClick={() => {
                    smsAbortRef.current?.abort()
                    const ctrl = new AbortController()
                    smsAbortRef.current = ctrl
                    const reqCity = base.city.id
                    setSmsLoadingMore(true)
                    fetchCityReports(reqCity, adminToken, ctrl.signal, {
                      limit: 30,
                      offset: smsReports.length,
                    })
                      .then((res) => {
                        if (ctrl.signal.aborted || activeCityIdRef.current !== reqCity) return
                        const seen = new Set(smsReports.map((r) => r.id))
                        const merged = [...smsReports, ...res.reports.filter((r) => !seen.has(r.id))]
                        updateSmsReports(merged, res.open_count)
                        setSmsHasMore(Boolean(res.has_more))
                        setSmsTotalCount(res.total_count ?? merged.length)
                      })
                      .catch((err: unknown) => {
                        if (ctrl.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
                        setSmsInboxMsg(err instanceof Error ? err.message : String(err))
                      })
                      .finally(() => {
                        if (!ctrl.signal.aborted) setSmsLoadingMore(false)
                      })
                  }}
                  className="w-full rounded-md border border-line bg-paper py-1.5 text-[11px] font-bold text-ink hover:bg-mint disabled:opacity-60 cursor-pointer"
                >
                  {smsLoadingMore
                    ? 'Loading more…'
                    : `Load more (${smsReports.length} of ${smsTotalCount})`}
                </button>
              )}
            </div>
          )}
        </div>
      )}

      {/* TAB 4: SETTINGS — Model controls, filters & assumptions */}
      {adminTab === 'settings' && (
        <div key="tab-settings" className="anvexa-view-enter flex flex-col gap-3">
          <section className="rounded-lg border border-line bg-surface p-3 space-y-2.5 text-[12px]">
            <h3 className="text-[10.5px] font-extrabold uppercase tracking-wider text-ink">
              Simulation Controls
            </h3>

            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-ink">Compute engine</span>
              <div className="inline-flex rounded-md border border-line bg-paper p-0.5 text-[10.5px] font-bold">
                <button
                  type="button"
                  aria-pressed={liveMode === 'prebaked'}
                  onClick={() => onLiveModeChange('prebaked')}
                  className={`rounded-sm px-2 py-1 cursor-pointer ${
                    liveMode === 'prebaked' ? 'bg-forest text-paper' : 'text-muted'
                  }`}
                >
                  Pre-baked
                </button>
                <button
                  type="button"
                  aria-pressed={liveMode === 'live'}
                  onClick={() => onLiveModeChange('live')}
                  className={`rounded-sm px-2 py-1 cursor-pointer ${
                    liveMode === 'live' ? 'bg-forest text-paper' : 'text-muted'
                  }`}
                >
                  Live
                </button>
              </div>
            </div>

            <label className="flex items-center justify-between gap-2">
              <span className="font-semibold text-ink">Target facility</span>
              <select
                value={selectedFacilityType}
                onChange={(e) => onSelectFacilityType(e.target.value as FacilityQuery)}
                className="rounded-md border border-line bg-paper px-2 py-1 text-[11.5px] font-semibold text-ink"
              >
                <option value="hospital">hospital</option>
                <option value="school">school</option>
                <option value="market">market</option>
                <option value="shelter">shelter</option>
                <option value="all">all</option>
              </select>
            </label>

            <label className="flex items-center justify-between gap-2">
              <span className="font-semibold text-ink">Shuttles (K)</span>
              <input
                type="number"
                min={0}
                max={12}
                value={shuttleK}
                onChange={(e) =>
                  onShuttleKChange(Math.max(0, Math.min(12, Number(e.target.value) || 0)))
                }
                className="w-16 rounded-md border border-line bg-paper px-2 py-1 text-right text-[11.5px] tabular-nums"
              />
            </label>

            <div className="flex flex-col gap-1.5 pt-1 border-t border-line">
              <label className="inline-flex items-center gap-2 font-semibold text-ink cursor-pointer">
                <input
                  type="checkbox"
                  checked={wellLitSafe}
                  onChange={(e) => onWellLitSafeChange(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[#195842]"
                />
                Well-lit safe routing proxy
              </label>
              <label className="inline-flex items-center gap-2 font-semibold text-ink cursor-pointer">
                <input
                  type="checkbox"
                  checked={stepFree}
                  onChange={(e) => onStepFreeChange(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[#195842]"
                />
                Step-free routing
              </label>
              <label className="inline-flex items-center gap-2 font-semibold text-ink cursor-pointer">
                <input
                  type="checkbox"
                  checked={capacityAware}
                  onChange={(e) => onCapacityAwareChange?.(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[#195842]"
                />
                Capacity-aware recovery (heuristic)
              </label>
            </div>

            {effectiveRec?.capacity_aware && effectiveRec.capacity_aware_note && (
              <div className="rounded-md border border-[#e3c898] bg-[#fff4dc] px-2.5 py-1.5 text-[10.5px] text-[#794713]">
                {effectiveRec.capacity_aware_note}
              </div>
            )}

            {tagCovText && (
              <div className="rounded-md border border-[#e3c898] bg-[#fff4dc]/80 px-2.5 py-1.5 text-[10.5px] text-[#794713]">
                <strong>OSM tag coverage:</strong> {tagCovText}
              </div>
            )}
          </section>

          <section className="rounded-lg border border-line bg-surface p-3 space-y-2 text-[11.5px]">
            <button
              type="button"
              aria-expanded={drawerOpen}
              onClick={() => setDrawerOpen((o) => !o)}
              className="flex w-full items-center justify-between text-[10.5px] font-extrabold uppercase tracking-wider text-ink cursor-pointer"
            >
              <span>Assumptions &amp; Model Basis</span>
              <CivicIcon name={drawerOpen ? 'down' : 'right'} size={13} />
            </button>
            {drawerOpen && (
              <div className="space-y-2 pt-1 border-t border-line">
                <div className="rounded border border-line bg-paper p-2 text-[10.5px] text-muted leading-relaxed">
                  Uses a 30 m DEM HAND approach elevation approximation, <em>not</em> 2D hydraulic
                  flood routing. Source: {base.city.population_source || 'WorldPop'} {base.data_year}
                  . Hash: <span className="font-mono">{effectiveEval?.assumptions_hash ?? base.assumptions_hash}</span>
                </div>
                <label className="flex items-center justify-between gap-2">
                  <span>Hospital limit (s)</span>
                  <input
                    type="number"
                    value={draftHospLimit}
                    onChange={(e) => setDraftHospLimit(e.target.value)}
                    className="w-24 rounded border border-line bg-paper px-2 py-1 text-right tabular-nums"
                  />
                </label>
                <label className="flex items-center justify-between gap-2">
                  <span>Bus capacity</span>
                  <input
                    type="number"
                    value={draftBusCap}
                    onChange={(e) => setDraftBusCap(e.target.value)}
                    className="w-24 rounded border border-line bg-paper px-2 py-1 text-right tabular-nums"
                  />
                </label>
                <label className="flex items-center justify-between gap-2">
                  <span>Walk speed (m/s)</span>
                  <input
                    type="number"
                    step="0.05"
                    value={draftWalkSpeed}
                    onChange={(e) => setDraftWalkSpeed(e.target.value)}
                    className="w-24 rounded border border-line bg-paper px-2 py-1 text-right tabular-nums"
                  />
                </label>
                <input
                  type="password"
                  placeholder="Admin token (if configured)"
                  value={adminToken}
                  onChange={(e) => setAdminToken(e.target.value)}
                  className="w-full rounded border border-line bg-paper px-2.5 py-1.5 text-[11.5px]"
                />
                <button
                  type="button"
                  disabled={savingAssump}
                  onClick={handleSaveDrawer}
                  className="w-full rounded-md bg-forest py-1.5 text-[11.5px] font-bold text-paper hover:bg-teal disabled:opacity-60 cursor-pointer"
                >
                  {savingAssump ? 'Saving…' : 'Save & Recompute Hash'}
                </button>
                {assumpMsg && (
                  <div
                    className={`text-[11px] font-semibold ${
                      assumpMsg.startsWith('Save failed') ? 'text-hazard' : 'text-teal'
                    }`}
                  >
                    {assumpMsg}
                  </div>
                )}
              </div>
            )}
          </section>
        </div>
      )}
      </div>
    </aside>
  )
}
