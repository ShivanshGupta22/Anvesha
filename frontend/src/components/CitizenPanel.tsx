import { useMemo, useState } from 'react'
import type {
  BaseResponse,
  CitizenClosuresResponse,
  CitizenPointRouteResponse,
  CitizenRouteResult,
  CrowdingLevel,
  FacilityType,
  RouteLeg,
  TravelMode,
  WorkerPackInfo,
} from '../types'
import { type Language, tr } from '../i18n'
import { CautionIcon, CivicIcon, RiderIcon } from './RiderIcons'
import { RouteSearchCard, type SelectedPlace } from './RouteSearchCard'
import {
  crowdLabel,
  fmtMin,
  getRouteTimeS,
  hasValidCoords,
} from '../utils'

export type CitizenProfileId =
  | 'fastest'
  | 'woman'
  | 'senior'
  | 'pregnant'
  | 'child'
  | 'wheelchair'
  | 'step_free'
  | 'safety_proxy'

/** Superset matching live fields returned by `frontend/public/worker_router.js`. */
export type WorkerRouteView = CitizenRouteResult & {
  timeS?: number | null
  nodePath?: number[]
  slopeUnknownEdges?: number
  stepsAvoided?: number
  mainRoadShare?: number | null
  privacyNote?: string
  profile?: CitizenProfileId
}

export type SmsHelpKind = 'ASSIST' | 'BLOCKED' | 'CROWDED' | 'DARK' | 'SAFE' | 'TRANSPORT' | 'EMERGENCY'
export type CitizenConditionKind = 'safe' | 'transport' | 'emergency'

export function buildCitizenSmsPayload({
  base,
  activeProfile,
  citizenRoute,
  originCoords,
  markBlockMode,
  markReportMode,
  helpKind,
  helpNote,
}: {
  base: BaseResponse
  activeProfile: CitizenProfileId
  citizenRoute: WorkerRouteView | null
  originCoords?: [number, number] | null
  markBlockMode: boolean
  markReportMode?: 'block' | 'crowded' | 'dark'
  helpKind?: SmsHelpKind
  helpNote?: string
}): { body: string; href: string } {
  const profileCodeMap: Record<CitizenProfileId, string> = {
    fastest: 'STD',
    woman: 'WOMAN',
    senior: 'SENIOR',
    pregnant: 'PREG',
    child: 'CHILD',
    wheelchair: 'WHEEL',
    step_free: 'WHEEL',
    safety_proxy: 'WOMAN',
  }
  const kindCode: SmsHelpKind =
    helpKind ??
    (markBlockMode && markReportMode === 'crowded'
      ? 'CROWDED'
      : markBlockMode && markReportMode === 'dark'
        ? 'DARK'
        : markBlockMode && markReportMode === 'block'
          ? 'BLOCKED'
          : 'ASSIST')
  const latStr = originCoords ? originCoords[1].toFixed(4) : base.city.center[1].toFixed(4)
  const lonStr = originCoords ? originCoords[0].toFixed(4) : base.city.center[0].toFixed(4)
  const noteParts: string[] = []
  const cleanedNote = (helpNote ?? '').replace(/[\r\n|]+/g, ' ').trim().slice(0, 80)
  if (cleanedNote) {
    noteParts.push(cleanedNote)
  } else if (citizenRoute?.found && citizenRoute.facility) {
    const safeFacName = String(citizenRoute.facility.name || '').replace(/[\r\n|]+/g, ' ').trim().slice(0, 56)
    noteParts.push(`To:${safeFacName} (${fmtMin(getRouteTimeS(citizenRoute))})`)
  }
  const body = [
    'ANVEXA',
    base.city.id.toUpperCase(),
    `${latStr},${lonStr}`,
    profileCodeMap[activeProfile] ?? 'STD',
    kindCode,
    ...noteParts,
  ].join('|')
  const destNumber = (base.sms_gateway_number ?? '').replace(/[^\d+]/g, '')
  return {
    body,
    href: `sms:${destNumber}?body=${encodeURIComponent(body)}`,
  }
}

interface CitizenPanelProps {
  base: BaseResponse
  closures: CitizenClosuresResponse | null
  lang: Language
  selectedType: FacilityType
  onSelectType: (type: FacilityType) => void
  wellLitSafe: boolean
  onWellLitSafeChange: (val: boolean) => void
  stepFree: boolean
  onStepFreeChange: (val: boolean) => void
  activeProfile?: CitizenProfileId
  onSelectProfile?: (profile: CitizenProfileId) => void
  travelMode: TravelMode
  onTravelModeChange: (mode: TravelMode) => void
  packStatus: 'idle' | 'loading' | 'ready' | 'error'
  packInfo: WorkerPackInfo | null
  packError: string
  onLoadPack: (checkUpdate: boolean) => void
  gpsBusy: boolean
  onUseGps: () => void
  originSource?: 'tap' | 'gps'
  originCoords?: [number, number] | null
  markBlockMode: boolean
  onToggleMarkBlockMode: () => void
  markReportMode?: 'block' | 'crowded' | 'dark'
  onSelectMarkReportMode?: (mode: 'block' | 'crowded' | 'dark') => void
  localBlockedIds: string[]
  localCrowdedIds?: string[]
  localDarkIds?: string[]
  onClearLocalBlocks: () => void
  onClearLocalReports?: () => void
  citizenRoute: WorkerRouteView | null
  citizenRouteFastest?: WorkerRouteView | null
  citizenRouteStepFree?: WorkerRouteView | null
  citizenRouteSafetyProxy?: WorkerRouteView | null
  onSelectFacility: (lon: number, lat: number) => void
  onRefresh: () => void
  dockRight?: boolean
  onToggleDock?: () => void
  onCollapse?: () => void
  onOpenNotes?: () => void
  onOpenFlag?: () => void
  onOpenPack?: () => void
  onOpenAdvisory?: () => void
  citizenCondition?: CitizenConditionKind
  conditionStatus?: { state: 'idle' | 'sending' | 'sent' | 'queued'; msg: string }
  pendingHelpCount?: number
  onSelectCondition?: (kind: CitizenConditionKind) => void
  onOpenConditionSms?: (kind: CitizenConditionKind) => void
  isOnline?: boolean
  lastSyncedAt?: string | null
  activeRedZone?: { hexId: string; ward: string } | null
  cutOffZoneCount?: number
  onTriggerEmergency?: () => void
  customFrom?: SelectedPlace | null
  customTo?: SelectedPlace | null
  customRoute?: CitizenPointRouteResponse | null
  customRouteBusy?: boolean
  customRouteError?: string
  mapTapTarget?: null | 'from' | 'to'
  onSelectCustomFrom?: (place: SelectedPlace | null) => void
  onSelectCustomTo?: (place: SelectedPlace | null) => void
  onUseGpsFrom?: () => void
  onSwapCustom?: () => void
  onSetMapTapTarget?: (target: null | 'from' | 'to') => void
  onClearCustom?: () => void
  onNearestShelter?: () => void
}

function StepLabel({ id, number, children }: { id: string; number: string; children: string }) {
  return (
    <h2 id={id} className="flex items-center gap-2 text-[14px] font-extrabold text-ink">
      <span
        aria-hidden="true"
        className="grid h-5.5 w-5.5 shrink-0 place-items-center rounded-full bg-forest text-[11px] font-bold text-paper"
      >
        {number}
      </span>
      <span>{children}</span>
    </h2>
  )
}

function crowdingPillClass(level: string): string {
  if (level === 'red') return 'border-[#ebc7cc] bg-[#fff2ef] text-[#97243e]'
  if (level === 'amber') return 'border-[#e3c898] bg-[#fff4dc] text-[#794713]'
  return 'border-[#bdd9ce] bg-mint text-teal'
}

export function getRiderMeta(lang: Language): {
  id: CitizenProfileId
  label: string
  note: string
}[] {
  return [
    { id: 'fastest', label: tr(lang, 'riderFastest'), note: tr(lang, 'fastestSub') },
    { id: 'woman', label: tr(lang, 'riderWoman'), note: tr(lang, 'riderWomanNote') },
    { id: 'senior', label: tr(lang, 'riderSenior'), note: tr(lang, 'riderSeniorNote') },
    { id: 'pregnant', label: tr(lang, 'riderPregnant'), note: tr(lang, 'riderPregnantNote') },
    { id: 'child', label: tr(lang, 'riderChild'), note: tr(lang, 'riderChildNote') },
    { id: 'wheelchair', label: tr(lang, 'riderWheelchair'), note: tr(lang, 'riderWheelchairNote') },
  ]
}

export function CitizenPanel({
  base,
  closures,
  lang,
  selectedType,
  onSelectType,
  wellLitSafe,
  onWellLitSafeChange,
  stepFree,
  onStepFreeChange,
  activeProfile,
  onSelectProfile,
  travelMode,
  onTravelModeChange,
  packStatus,
  packInfo,
  packError,
  onLoadPack,
  gpsBusy,
  onUseGps,
  onSelectFacility,
  onRefresh,
  dockRight = false,
  onToggleDock,
  onCollapse,
  onOpenNotes,
  onOpenFlag,
  onOpenPack,
  onOpenAdvisory,
  citizenCondition = 'safe',
  conditionStatus = { state: 'idle', msg: '' },
  pendingHelpCount = 0,
  onSelectCondition,
  onOpenConditionSms,
  isOnline = true,
  lastSyncedAt = null,
  activeRedZone = null,
  cutOffZoneCount = 0,
  onTriggerEmergency,
  customFrom = null,
  customTo = null,
  customRoute = null,
  customRouteBusy = false,
  customRouteError = '',
  mapTapTarget = null,
  onSelectCustomFrom,
  onSelectCustomTo,
  onUseGpsFrom,
  onSwapCustom,
  onSetMapTapTarget,
  onClearCustom,
  onNearestShelter,
  localBlockedIds,
  localCrowdedIds = [],
  localDarkIds = [],
}: CitizenPanelProps) {
  const [sheetOpen, setSheetOpen] = useState(true)
  const [nearbyOpen, setNearbyOpen] = useState(false)
  const [customLegsOpen, setCustomLegsOpen] = useState(true)

  const facilities = useMemo(() => {
    const src = closures?.open_facilities ?? base.facilities
    return src
      .filter((f) => f.type === selectedType && f.open)
      .filter((f) => !wellLitSafe || f.well_lit_access)
      .filter((f) => !stepFree || f.step_free_access)
      .sort((a, b) => a.crowding_ratio - b.crowding_ratio)
  }, [base.facilities, closures?.open_facilities, selectedType, wellLitSafe, stepFree])

  const selectedProf: CitizenProfileId =
    activeProfile ?? (stepFree ? 'step_free' : wellLitSafe ? 'safety_proxy' : 'fastest')

  const riderMeta = useMemo(() => getRiderMeta(lang), [lang])
  const activeRider =
    riderMeta.find(
      (r) =>
        r.id === selectedProf ||
        (r.id === 'woman' && selectedProf === 'safety_proxy') ||
        (r.id === 'wheelchair' && selectedProf === 'step_free'),
    ) ?? riderMeta[0]

  function handlePickProfile(profile: CitizenProfileId) {
    if (onSelectProfile) {
      onSelectProfile(profile)
      return
    }
    if (profile === 'fastest') {
      onStepFreeChange(false)
      onWellLitSafeChange(false)
    } else if (profile === 'step_free' || profile === 'wheelchair') {
      onStepFreeChange(true)
      onWellLitSafeChange(false)
    } else {
      onStepFreeChange(false)
      onWellLitSafeChange(true)
    }
  }

  const localTotal = localBlockedIds.length + localCrowdedIds.length + localDarkIds.length
  const hasAlert = Boolean(closures?.has_published_alert)
  const closedCount = closures?.closed_bridge_ids?.length ?? 0
  const metroClosed =
    (closures?.underground_metro_closed && closures.underground_metro_closed.length > 0
      ? closures.underground_metro_closed
      : base.underground_metro_closed) ?? []
  const outlineButton =
    'inline-flex min-h-10 items-center justify-center gap-1.5 rounded-md border border-line bg-paper px-3 text-[13px] font-bold text-ink hover:bg-mint transition cursor-pointer'

  return (
    <aside
      aria-label="Citizen route controls"
      className={`anvexa-view-enter order-2 relative z-10 min-w-0 flex flex-col rounded-lg border border-line bg-paper shadow-[2px_2px_0_rgba(24,46,38,0.06)] lg:min-h-0 lg:overflow-hidden ${
        dockRight ? 'lg:order-3' : 'lg:order-1'
      }`}
    >
      {/* Mobile sheet handle */}
      <button
        type="button"
        className="flex min-h-10 w-full items-center justify-center gap-2 rounded-t-lg border-b border-line text-[12.5px] font-bold text-muted lg:hidden cursor-pointer"
        onClick={() => setSheetOpen((v) => !v)}
        aria-expanded={sheetOpen}
      >
        <span className="h-1 w-9 rounded-full bg-[#738377]" aria-hidden="true" />
        <span>{sheetOpen ? 'Hide trip controls' : 'Show trip controls'}</span>
      </button>

      <div
        className={`${
          sheetOpen ? 'flex' : 'hidden lg:flex'
        } anvexa-scroll flex-col flex-1 min-h-0 lg:overflow-y-auto px-4 pb-3.5 pt-4`}
      >
        {/* Editorial City Guide Masthead with subtle street-contour watermark */}
        <div className="relative isolate shrink-0 mb-3 sm:mb-3.5 overflow-hidden border-b border-line pb-3 sm:pb-3.5">
          <svg
            viewBox="0 0 140 148"
            className="pointer-events-none absolute -right-10 -top-10 -z-10 h-44 w-44 rotate-[-13deg] text-mint"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.3"
            aria-hidden="true"
          >
            {[0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96].map((y) => (
              <path key={y} d={`M-15 ${y}h76q13 0 19 13l58 99`} />
            ))}
          </svg>

          <div className="flex items-start justify-between gap-2">
            <div className="inline-flex items-center gap-1.5 rounded-sm bg-signal px-2 py-0.5 text-[10.5px] font-extrabold uppercase tracking-wide text-forest">
              <CivicIcon name="alert" size={12} strokeWidth={2.3} />
              {base.city.name.toUpperCase()} · SURVIVAL MOBILITY
            </div>

            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={onRefresh}
                title={tr(lang, 'refresh')}
                aria-label={tr(lang, 'refresh')}
                className="flex h-7 w-7 items-center justify-center rounded border border-line bg-surface text-ink hover:bg-mint cursor-pointer"
              >
                <CivicIcon name="refresh" size={13} />
              </button>
              {onToggleDock && (
                <button
                  type="button"
                  onClick={onToggleDock}
                  title={dockRight ? 'Dock controls left' : 'Dock controls right'}
                  aria-label={dockRight ? 'Dock controls left' : 'Dock controls right'}
                  className="hidden lg:flex h-7 w-7 items-center justify-center rounded border border-line bg-surface text-ink hover:bg-mint cursor-pointer"
                >
                  <CivicIcon name={dockRight ? 'left' : 'right'} size={13} />
                </button>
              )}
              {onCollapse && (
                <button
                  type="button"
                  onClick={onCollapse}
                  title="Collapse panel for full-screen map"
                  aria-label="Collapse panel"
                  className="hidden lg:flex h-7 w-7 items-center justify-center rounded border border-line bg-surface text-ink hover:bg-mint cursor-pointer"
                >
                  <CivicIcon name="minus" size={13} />
                </button>
              )}
            </div>
          </div>

          <h1 className="mt-2 text-[28px] sm:text-[32px] xl:text-[35px] leading-[.98] font-black tracking-[-.05em] text-ink">
            {lang === 'en' ? (
              <>
                Get to safety,
                <br />
                offline<span className="text-teal">.</span>
              </>
            ) : (
              tr(lang, 'findHelp')
            )}
          </h1>
          <p className="mt-2 text-[12px] leading-snug font-medium text-muted">
            {tr(lang, 'calmSub')}
          </p>

          {/* Unified High-Visibility Red-Alert Stack */}
          <div className="mt-2.5 flex flex-col gap-1.5">
            {/* 1. User is physically inside a red cut-off zone */}
            {activeRedZone && (
              <div
                role="alert"
                aria-live="assertive"
                className="rounded-md border-2 border-[#6e172c] bg-hazard px-3 py-2 text-paper space-y-1.5 shadow-[2px_2px_0_rgba(24,46,38,0.22)]"
              >
                <div className="flex items-center gap-1.5 text-[11.5px] font-black uppercase tracking-wide">
                  <CivicIcon name="alert" size={14} strokeWidth={2.5} className="shrink-0 text-signal" />
                  <span className="truncate">YOU ARE IN RED ZONE · {activeRedZone.ward}</span>
                </div>
                <p className="text-[11px] leading-snug text-paper/95 font-medium">
                  Admin marked your area flooded / cut off. Move to higher ground or request urgent help.
                </p>
                <div className="flex flex-wrap gap-1.5 pt-0.5">
                  {onTriggerEmergency && (
                    <button
                      type="button"
                      onClick={onTriggerEmergency}
                      className="inline-flex min-h-8 items-center gap-1 rounded bg-signal px-2.5 text-[11px] font-extrabold text-forest hover:bg-[#fceda4] cursor-pointer"
                    >
                      <CivicIcon name="alert" size={12} strokeWidth={2.4} />
                      Alert Admin (Emergency)
                    </button>
                  )}
                  <a
                    href="tel:112"
                    className="inline-flex min-h-8 items-center gap-1 rounded border border-paper/55 bg-paper/15 px-2.5 text-[11px] font-extrabold text-paper hover:bg-paper/25"
                  >
                    <CivicIcon name="phone" size={12} />
                    Call 112
                  </a>
                </div>
              </div>
            )}

            {/* 2. Flood / Closure / Red-Zone Alert Card */}
            {hasAlert ? (
              <button
                type="button"
                role="alert"
                onClick={onOpenAdvisory}
                className="w-full rounded-md border-2 border-[#6e172c] bg-hazard px-2.5 py-2 text-left text-paper shadow-[2px_2px_0_rgba(24,46,38,0.18)] hover:bg-[#821e35] cursor-pointer space-y-1"
              >
                <div className="flex items-center justify-between gap-2 text-[11px] font-black uppercase tracking-wide">
                  <span className="flex items-center gap-1.5 min-w-0">
                    <CivicIcon name="alert" size={14} strokeWidth={2.5} className="shrink-0 text-signal" />
                    <span className="truncate">
                      {closedCount > 0 ? `RED ALERT · ${closedCount} closed` : 'RED ALERT · Transit closures active'}
                      {cutOffZoneCount > 0 ? ` · ${cutOffZoneCount} red zones` : ''}
                      {closures?.discharge_cusecs
                        ? ` · ${Math.round(closures.discharge_cusecs / 1000)}k`
                        : ''}
                    </span>
                  </span>
                  <CivicIcon name="right" size={13} className="shrink-0 text-signal" />
                </div>
                {closures?.advisory_note && (
                  <p className="text-[10.5px] leading-snug text-paper/95 font-medium line-clamp-2">
                    {closures.advisory_note}
                  </p>
                )}
                {!activeRedZone && (closures?.cut_off_wards?.length ?? 0) > 0 && (
                  <p className="text-[10px] font-semibold text-signal truncate">
                    Affected: {(closures?.cut_off_wards ?? []).slice(0, 4).join(', ')}
                    {(closures?.cut_off_wards?.length ?? 0) > 4 ? ` +${(closures?.cut_off_wards?.length ?? 0) - 4} more` : ''}
                  </p>
                )}
              </button>
            ) : (
              <div className="flex items-center gap-1.5 rounded-md border border-[#bdd9ce] bg-mint/70 px-2.5 py-1.5 text-[11px] font-semibold text-teal">
                <CivicIcon name="check" size={13} strokeWidth={2.4} />
                <span className="truncate">{tr(lang, 'noAlert')}</span>
              </div>
            )}

            {/* 3. Metro Closure Red Alert */}
            {hasAlert && (metroClosed.length > 0 || (closures?.blocked_station_ids?.length ?? 0) > 0) && (
              <div
                role="alert"
                className="flex items-start gap-1.5 rounded-md border-2 border-[#6e172c] bg-hazard px-2.5 py-1.5 text-[10.5px] font-extrabold text-paper shadow-[2px_2px_0_rgba(24,46,38,0.14)]"
              >
                <CivicIcon name="metro" size={13} strokeWidth={2.3} className="mt-0.5 shrink-0 text-signal" />
                <span className="min-w-0 leading-snug">
                  METRO CLOSED:{' '}
                  {metroClosed.length > 0
                    ? metroClosed.join(', ')
                    : `${closures?.blocked_station_ids?.length ?? 0} station(s)`}
                </span>
              </div>
            )}

            {/* 4. Bus Route Suspension Red Alert */}
            {hasAlert && (closures?.blocked_route_pattern_ids?.length ?? 0) > 0 && (
              <div
                role="alert"
                className="flex items-center gap-1.5 rounded-md border-2 border-[#6e172c] bg-hazard px-2.5 py-1.5 text-[10.5px] font-extrabold text-paper shadow-[2px_2px_0_rgba(24,46,38,0.14)]"
              >
                <CivicIcon name="bus" size={13} strokeWidth={2.3} className="shrink-0 text-signal" />
                <span>
                  BUS ROUTES SUSPENDED · {closures?.blocked_route_pattern_ids?.length ?? 0} route(s)
                </span>
              </div>
            )}

            {/* 5. Approved Recovery Shuttles Banner */}
            {(closures?.approved_shuttles?.length ?? 0) > 0 && (
              <div className="flex items-center gap-1.5 rounded-md border border-forest bg-forest px-2.5 py-1.5 text-[10.5px] font-bold text-paper">
                <CivicIcon name="bus" size={13} strokeWidth={2.2} className="shrink-0 text-signal" />
                <span>
                  RECOVERY SHUTTLES ACTIVE · {closures?.approved_shuttles?.length ?? 0} corridor(s)
                </span>
              </div>
            )}
          </div>

          <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
            {packStatus === 'ready' && packInfo ? (
              <button
                type="button"
                onClick={onOpenPack}
                className="inline-flex items-center gap-1.5 rounded-sm border border-[#bdd9ce] bg-mint px-2 py-0.5 text-[10.5px] font-bold text-teal hover:bg-[#d2e4c7] cursor-pointer"
              >
                <span className="h-1.5 w-1.5 rounded-full bg-teal" aria-hidden="true" />
                {tr(lang, 'offlineReady')} · {packInfo.totalMb} MB
              </button>
            ) : packStatus === 'loading' ? (
              <span className="inline-flex items-center gap-1.5 rounded-sm border border-[#e3c898] bg-[#fff4dc] px-2 py-0.5 text-[10.5px] font-bold text-[#794713]">
                {tr(lang, 'downloadingPack')}
              </span>
            ) : (
              <button
                type="button"
                onClick={() => onLoadPack(false)}
                className="inline-flex items-center gap-1.5 rounded-sm bg-forest px-2 py-0.5 text-[10.5px] font-bold text-signal hover:bg-teal hover:text-paper cursor-pointer"
              >
                <CivicIcon name="download" size={11} strokeWidth={2.2} />
                {tr(lang, 'loadOfflinePack')}
              </button>
            )}
            {localTotal > 0 && (
              <span className="inline-flex items-center gap-1 rounded-sm border border-[#e3c898] bg-[#fff4dc] px-2 py-0.5 text-[10.5px] font-bold text-[#794713]">
                <CivicIcon name="flag" size={10} strokeWidth={2.2} />
                {localTotal} local flag{localTotal === 1 ? '' : 's'}
              </span>
            )}
            <span
              className={`inline-flex items-center gap-1 rounded-sm border px-2 py-0.5 text-[10px] font-bold ${
                isOnline
                  ? 'border-[#bdd9ce] bg-mint/70 text-teal'
                  : 'border-[#e3c898] bg-[#fff4dc] text-[#794713]'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${isOnline ? 'bg-teal' : 'bg-[#a05414]'}`}
                aria-hidden="true"
              />
              {isOnline
                ? lastSyncedAt
                  ? `Live sync · ${lastSyncedAt}`
                  : 'Live sync ON'
                : 'Offline · saved copy'}
            </span>
          </div>
        </div>

        {/* Step 1: Destination / Essential Service */}
        <section aria-labelledby="citizen-step-dest" className="space-y-2.5">
          <StepLabel id="citizen-step-dest" number="1">
            {tr(lang, 'oneTap')}
          </StepLabel>

          {onSelectCustomFrom &&
            onSelectCustomTo &&
            onUseGpsFrom &&
            onSwapCustom &&
            onSetMapTapTarget &&
            onClearCustom && (
              <RouteSearchCard
                cityId={base.city.id}
                isOnline={isOnline}
                lang={lang}
                fromPlace={customFrom}
                toPlace={customTo}
                tapTarget={mapTapTarget}
                gpsBusy={gpsBusy}
                routeBusy={customRouteBusy}
                onSelectFrom={onSelectCustomFrom}
                onSelectTo={onSelectCustomTo}
                onUseGpsFrom={onUseGpsFrom}
                onSwap={onSwapCustom}
                onSetTapTarget={onSetMapTapTarget}
                onClear={onClearCustom}
              />
            )}

          {customRouteBusy && (
            <div
              role="status"
              aria-live="polite"
              className="flex min-h-[42px] items-center gap-2 rounded-md border border-line bg-surface px-3 py-2 text-[11.5px] font-bold text-teal"
            >
              <span
                className="h-3.5 w-3.5 shrink-0 animate-spin rounded-full border-2 border-teal border-t-transparent"
                aria-hidden="true"
              />
              <span>Calculating flood-aware route…</span>
            </div>
          )}

          {!customRouteBusy && customRouteError && (
            <div
              role="alert"
              className="rounded-md border border-hazard-line bg-hazard-soft px-3 py-2 text-[11.5px] font-semibold text-hazard"
            >
              {customRouteError}
            </div>
          )}

          {!customRouteBusy &&
            customRoute &&
            (customRoute.status === 'ok' ||
              customRoute.status === 'partial' ||
              customRoute.status === 'unreachable') && (
              <div className="space-y-2">
                {customRoute.origin_in_red_zone &&
                  !customRoute.dest_in_red_zone &&
                  customRoute.status === 'ok' && (
                    <div
                      role="alert"
                      className="flex items-start gap-2 rounded-md border-2 border-[#6e172c] bg-hazard px-3 py-2 text-[11.5px] font-extrabold text-paper shadow-[2px_2px_0_rgba(24,46,38,0.18)]"
                    >
                      <CivicIcon name="alert" size={14} strokeWidth={2.4} className="mt-0.5 shrink-0 text-signal" />
                      <span>Leaving a Red Zone — follow this safe exit route</span>
                    </div>
                  )}

                {customRoute.status === 'partial' && (
                  <div
                    role="alert"
                    className="rounded-md border-2 border-[#6e172c] bg-hazard px-3 py-2.5 text-paper space-y-2 shadow-[2px_2px_0_rgba(24,46,38,0.2)]"
                  >
                    <div className="flex items-start gap-1.5 text-[12px] font-black leading-snug">
                      <CivicIcon name="alert" size={15} strokeWidth={2.4} className="mt-0.5 shrink-0 text-signal" />
                      <span>
                        Stops {Math.round(customRoute.shortfall_m ?? 0)} m short — flooded/cut off beyond here
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {onNearestShelter && (
                        <button
                          type="button"
                          onClick={onNearestShelter}
                          className="inline-flex min-h-8 items-center gap-1 rounded bg-signal px-2.5 text-[11px] font-extrabold text-forest hover:bg-[#fceda4] cursor-pointer"
                        >
                          <CivicIcon name="shelter" size={12} strokeWidth={2.2} />
                          Nearest Shelter
                        </button>
                      )}
                      <a
                        href="tel:112"
                        className="inline-flex min-h-8 items-center gap-1 rounded border border-paper/55 bg-paper/15 px-2.5 text-[11px] font-extrabold text-paper hover:bg-paper/25"
                      >
                        <CivicIcon name="phone" size={12} />
                        Call 112
                      </a>
                    </div>
                  </div>
                )}

                {customRoute.status === 'unreachable' && (
                  <div
                    role="alert"
                    className="rounded-md border-2 border-[#6e172c] bg-hazard px-3 py-2.5 text-paper space-y-2 shadow-[2px_2px_0_rgba(24,46,38,0.2)]"
                  >
                    <div className="flex items-start gap-1.5 text-[12px] font-black leading-snug">
                      <CivicIcon name="alert" size={15} strokeWidth={2.4} className="mt-0.5 shrink-0 text-signal" />
                      <span>{customRoute.reason || tr(lang, 'noOpenRoute')}</span>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {onNearestShelter && (
                        <button
                          type="button"
                          onClick={onNearestShelter}
                          className="inline-flex min-h-8 items-center gap-1 rounded bg-signal px-2.5 text-[11px] font-extrabold text-forest hover:bg-[#fceda4] cursor-pointer"
                        >
                          <CivicIcon name="shelter" size={12} strokeWidth={2.2} />
                          Nearest Shelter
                        </button>
                      )}
                      <a
                        href="tel:112"
                        className="inline-flex min-h-8 items-center gap-1 rounded border border-paper/55 bg-paper/15 px-2.5 text-[11px] font-extrabold text-paper hover:bg-paper/25"
                      >
                        <CivicIcon name="phone" size={12} />
                        Call 112
                      </a>
                    </div>
                  </div>
                )}

                <div className="rounded-lg border border-teal/50 bg-mint/45 p-2.5 space-y-2 text-[11.5px]">
                  <div className="flex flex-col gap-1.5">
                    <div className="min-w-0">
                      <div className="font-extrabold text-ink leading-snug break-words">
                        {customFrom?.name ?? 'Start'} → {customTo?.name ?? 'Destination'}
                      </div>
                      <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-[10.5px] font-semibold text-muted tabular-nums">
                        {customRoute.time_s !== null && (
                          <span className="font-extrabold text-teal">{fmtMin(customRoute.time_s)}</span>
                        )}
                        {customRoute.distance_m !== null && (
                          <span>{(customRoute.distance_m / 1000).toFixed(2)} km</span>
                        )}
                        <span>· {activeRider.label}</span>
                        <span>· {customRoute.travel_mode === 'vehicle' ? 'Car' : 'Walk + Transit'}</span>
                      </div>
                    </div>
                    {customRoute.status === 'ok' &&
                      customRoute.path_crosses_red_zone &&
                      !customRoute.origin_in_red_zone && (
                        <span className="self-start max-w-full break-words rounded bg-hazard px-1.5 py-0.5 text-[9.5px] font-extrabold uppercase text-paper">
                          Red Zone{customRoute.crossed_red_wards.length > 0 ? `: ${customRoute.crossed_red_wards.slice(0, 2).join(', ')}` : ''}
                        </span>
                      )}
                  </div>

                  {(customRoute.steps_avoided > 0 || customRoute.slope_unknown_edges > 0) && (
                    <div className="flex flex-wrap gap-1">
                      {customRoute.steps_avoided > 0 && (
                        <span className="rounded border border-[#bdd9ce] bg-paper px-1.5 py-0.5 text-[10px] font-bold text-teal">
                          {customRoute.steps_avoided} {tr(lang, 'stepsAvoided')}
                        </span>
                      )}
                      {customRoute.slope_unknown_edges > 0 && (
                        <span className="rounded border border-[#e3c898] bg-[#fff4dc] px-1.5 py-0.5 text-[10px] font-bold text-[#794713]">
                          Check bridge slope
                        </span>
                      )}
                    </div>
                  )}

                  {Array.isArray(customRoute.legs) && customRoute.legs.length > 0 && (
                    <div className="border-t border-line/70 pt-1.5">
                      <button
                        type="button"
                        aria-expanded={customLegsOpen}
                        onClick={() => setCustomLegsOpen((v) => !v)}
                        className="flex w-full items-center justify-between text-[10.5px] font-extrabold uppercase tracking-wide text-forest hover:text-teal cursor-pointer"
                      >
                        <span>
                          Route steps ({customRoute.legs.length})
                        </span>
                        <CivicIcon name={customLegsOpen ? 'down' : 'right'} size={12} />
                      </button>
                      {customLegsOpen && (
                        <ol className="mt-1.5 space-y-1">
                          {customRoute.legs.map((leg, idx) => {
                            const theme = legChipTheme(leg.mode)
                            const legLabel = leg.routeLabel || theme.title
                            return (
                              <li
                                key={`${leg.mode}-${leg.routePatternId ?? 'x'}-${idx}`}
                                className="flex items-center justify-between gap-2 rounded border border-line/70 bg-paper px-2 py-1 text-[11px]"
                              >
                                <span className="flex items-center gap-1.5 min-w-0 font-semibold text-ink">
                                  <span
                                    className={`grid h-5 w-5 shrink-0 place-items-center rounded-full border border-line ${theme.chip}`}
                                  >
                                    <CivicIcon name={theme.icon} size={11} strokeWidth={2.2} />
                                  </span>
                                  <span className="truncate">{legLabel}</span>
                                </span>
                                <span className="shrink-0 font-bold text-muted tabular-nums">
                                  {fmtMin(leg.timeS)}
                                </span>
                              </li>
                            )
                          })}
                        </ol>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}

          <div className="grid grid-cols-4 gap-1.5">
            {(['hospital', 'shelter', 'market', 'school'] as FacilityType[]).map((ft) => {
              const active = selectedType === ft
              return (
                <button
                  key={ft}
                  type="button"
                  aria-pressed={active}
                  onClick={() => onSelectType(ft)}
                  className={`flex min-h-[64px] min-w-0 flex-col items-center justify-center gap-1 rounded-md border px-1 py-1.5 text-center text-[11.5px] font-bold leading-tight transition cursor-pointer ${
                    active
                      ? 'border-forest bg-forest text-paper'
                      : 'border-line bg-surface text-forest hover:border-teal hover:bg-mint/50'
                  }`}
                >
                  <CivicIcon
                    name={ft}
                    size={20}
                    className={active ? 'text-signal' : 'text-teal'}
                  />
                  <span className="truncate max-w-full">{tr(lang, ft)}</span>
                </button>
              )
            })}
          </div>
        </section>

        {/* Step 2: Who's travelling? */}
        <section className="mt-4" aria-labelledby="citizen-step-rider">
          <StepLabel id="citizen-step-rider" number="2">
            {tr(lang, 'whoIsTravelling')}
          </StepLabel>
          <div
            role="group"
            aria-label={tr(lang, 'whoIsTravelling')}
            className="mt-2 grid grid-cols-3 gap-1.5"
          >
            {riderMeta.map((r) => {
              const isActive = activeRider.id === r.id
              return (
                <button
                  key={r.id}
                  type="button"
                  aria-pressed={isActive}
                  onClick={() => handlePickProfile(r.id)}
                  className={`relative flex min-h-[58px] min-w-0 flex-col items-center justify-center gap-1 rounded-md border px-1 py-1.5 text-center text-[11.5px] font-bold leading-tight transition cursor-pointer ${
                    isActive
                      ? 'border-forest bg-signal text-forest'
                      : 'border-line bg-surface text-ink hover:border-teal hover:bg-mint/45'
                  }`}
                >
                  <RiderIcon profile={r.id} size={20} />
                  <span className="truncate max-w-full">{r.label}</span>
                  {isActive && (
                    <CivicIcon
                      name="check"
                      size={12}
                      strokeWidth={2.5}
                      className="absolute top-1 right-1 text-forest"
                    />
                  )}
                </button>
              )
            })}
          </div>
          <p className="mt-2 flex items-start gap-1.5 text-[11.5px] leading-snug text-muted">
            <CivicIcon name="info" size={14} className="mt-0.5 text-teal" />
            <span>{activeRider.note}</span>
          </p>
        </section>

        {/* Step 3: Your condition — 3-stage live & offline link to Admin */}
        <section className="mt-4" aria-labelledby="citizen-step-condition">
          <div className="flex items-center justify-between gap-2">
            <StepLabel id="citizen-step-condition" number="3">
              Your condition
            </StepLabel>
            {pendingHelpCount > 0 && (
              <span className="rounded-sm border border-[#e3c898] bg-[#fff4dc] px-1.5 py-0.5 text-[10px] font-bold text-[#794713] tabular-nums">
                {pendingHelpCount} queued offline
              </span>
            )}
          </div>
          <div
            role="group"
            aria-label="Your condition"
            className="mt-2 grid grid-cols-3 gap-1.5"
          >
            {(
              [
                {
                  id: 'safe' as CitizenConditionKind,
                  label: 'OK',
                  sub: "I'm safe",
                  icon: 'check' as const,
                  activeCls: 'border-teal bg-mint text-forest ring-1 ring-teal',
                  idleCls: 'border-line bg-surface text-ink hover:border-teal hover:bg-mint/45',
                  iconCls: 'text-teal',
                },
                {
                  id: 'transport' as CitizenConditionKind,
                  label: 'Need Transport',
                  sub: 'Alert admin',
                  icon: 'bus' as const,
                  activeCls: 'border-[#a05414] bg-[#fff4dc] text-[#794713] ring-1 ring-[#a05414]',
                  idleCls: 'border-line bg-surface text-ink hover:border-[#a05414] hover:bg-[#fff4dc]/60',
                  iconCls: 'text-[#a05414]',
                },
                {
                  id: 'emergency' as CitizenConditionKind,
                  label: 'Emergency',
                  sub: 'Urgent help',
                  icon: 'alert' as const,
                  activeCls: 'border-hazard bg-hazard text-paper ring-1 ring-hazard',
                  idleCls: 'border-hazard-line bg-hazard-soft/70 text-hazard hover:bg-hazard-soft',
                  iconCls: 'text-hazard',
                },
              ]
            ).map((opt) => {
              const active = citizenCondition === opt.id
              return (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => onSelectCondition?.(opt.id)}
                  className={`relative flex min-h-[60px] min-w-0 flex-col items-center justify-center gap-0.5 rounded-md border px-1 py-1.5 text-center transition cursor-pointer ${
                    active ? opt.activeCls : opt.idleCls
                  }`}
                >
                  <CivicIcon
                    name={opt.icon}
                    size={18}
                    strokeWidth={2.2}
                    className={active && opt.id === 'emergency' ? 'text-paper' : opt.iconCls}
                  />
                  <span className="text-[11px] font-extrabold leading-tight">{opt.label}</span>
                  <span
                    className={`text-[9.5px] font-semibold leading-tight ${
                      active && opt.id === 'emergency' ? 'text-paper/90' : 'text-muted'
                    }`}
                  >
                    {opt.sub}
                  </span>
                </button>
              )
            })}
          </div>

          {conditionStatus.state !== 'idle' && (
            <div
              role="status"
              aria-live="polite"
              className={`mt-2 flex items-start gap-1.5 rounded-md border px-2.5 py-1.5 text-[11px] font-semibold leading-snug ${
                conditionStatus.state === 'sent'
                  ? 'border-[#bdd9ce] bg-mint/80 text-teal'
                  : conditionStatus.state === 'queued'
                    ? 'border-[#e3c898] bg-[#fff4dc] text-[#794713]'
                    : 'border-line bg-surface text-ink'
              }`}
            >
              <CivicIcon
                name={
                  conditionStatus.state === 'sent'
                    ? 'check'
                    : conditionStatus.state === 'queued'
                      ? 'clock'
                      : 'gps'
                }
                size={13}
                strokeWidth={2.2}
                className="mt-0.5 shrink-0"
              />
              <span className="min-w-0 flex-1">{conditionStatus.msg}</span>
            </div>
          )}

          {(citizenCondition === 'transport' || citizenCondition === 'emergency') && (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {onOpenConditionSms && (
                <button
                  type="button"
                  onClick={() => onOpenConditionSms(citizenCondition)}
                  className="inline-flex min-h-9 flex-1 items-center justify-center gap-1.5 rounded-md border border-forest bg-signal px-2.5 text-[11.5px] font-extrabold text-forest hover:bg-[#fceda4] cursor-pointer whitespace-nowrap"
                >
                  <CivicIcon name="sms" size={14} strokeWidth={2.2} />
                  <span>Send via SMS (offline)</span>
                </button>
              )}
              {citizenCondition === 'emergency' && (
                <a
                  href="tel:112"
                  className="inline-flex min-h-9 items-center justify-center gap-1 rounded-md bg-hazard px-3 text-[11.5px] font-extrabold text-paper hover:bg-[#7d1d34] whitespace-nowrap"
                >
                  <CivicIcon name="phone" size={13} />
                  <span>Call 112</span>
                </a>
              )}
            </div>
          )}
        </section>

        {packError && (
          <div className="mt-2.5 rounded-md border border-[#e3c898] bg-[#fff4dc] px-2.5 py-1.5 text-[11px] font-medium text-[#794713]">
            {packError}
          </div>
        )}

        {/* GPS + Travel mode row */}
        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-line pt-3.5">
          <button
            type="button"
            disabled={gpsBusy}
            onClick={onUseGps}
            className={`${outlineButton} flex-1 whitespace-nowrap !border-[#bdd9ce] !text-teal disabled:opacity-60`}
          >
            <CivicIcon name="gps" size={16} />
            {gpsBusy ? tr(lang, 'gpsLocating') : tr(lang, 'myGps')}
          </button>
          <div
            role="group"
            aria-label="Travel mode"
            className="inline-flex flex-1 gap-0.5 rounded-md border border-line bg-surface p-0.5"
          >
            {(
              [
                ['walk_transit', 'bus', 'Transit'],
                ['vehicle', 'car', 'Car'],
              ] as const
            ).map(([tm, icon, shortLabel]) => {
              const active = travelMode === tm
              return (
                <button
                  key={tm}
                  type="button"
                  aria-pressed={active}
                  onClick={() => onTravelModeChange(tm)}
                  className={`flex min-h-9 flex-1 items-center justify-center gap-1 whitespace-nowrap rounded-sm px-2 text-[12px] font-bold transition cursor-pointer ${
                    active ? 'bg-forest text-paper' : 'text-muted hover:bg-mint'
                  }`}
                >
                  <CivicIcon name={icon} size={15} />
                  <span>{shortLabel}</span>
                </button>
              )
            })}
          </div>
        </div>

        {/* Collapsible Open Nearby list */}
        <div className="mt-3 border-t border-line pt-2.5">
          <button
            type="button"
            aria-expanded={nearbyOpen}
            onClick={() => setNearbyOpen((v) => !v)}
            className="flex w-full items-center justify-between rounded-md px-1 py-1 text-[12px] font-bold text-ink hover:text-teal cursor-pointer"
          >
            <span>
              {tr(lang, 'openList')} ({facilities.length.toLocaleString()})
            </span>
            <CivicIcon
              name={nearbyOpen ? 'down' : 'right'}
              size={14}
              className="text-muted"
            />
          </button>
          {nearbyOpen && (
            <div className="anvexa-scroll mt-1.5 flex max-h-[175px] flex-col gap-1 overflow-y-auto pr-0.5">
              {facilities.slice(0, 30).map((fac) => (
                <button
                  key={fac.id}
                  type="button"
                  onClick={() =>
                    hasValidCoords(fac.lon, fac.lat) && onSelectFacility(fac.lon, fac.lat)
                  }
                  className="flex items-center justify-between gap-2 rounded-md border border-line bg-surface px-2.5 py-1.5 text-left text-[11.5px] hover:border-teal hover:bg-mint/45 cursor-pointer"
                >
                  <span className="truncate font-semibold text-ink">{fac.name}</span>
                  <span
                    className={`shrink-0 rounded-sm border px-1.5 py-0.5 text-[9.5px] font-bold ${crowdingPillClass(
                      fac.crowding_level,
                    )}`}
                  >
                    {crowdLabel(fac.crowding_level, lang)}
                  </span>
                </button>
              ))}
              {facilities.length === 0 && (
                <p className="px-1 py-2 text-[11.5px] text-muted">{tr(lang, 'noMatchingFac')}</p>
              )}
            </div>
          )}
        </div>

        {/* Bottom row: Report Hazard + Offline Readiness + Emergency 112 */}
        <div className="mt-auto pt-2.5 flex flex-wrap items-center gap-1.5">
          {onOpenFlag && (
            <button
              type="button"
              onClick={onOpenFlag}
              className="inline-flex min-h-10 items-center justify-center gap-1.5 rounded-md border border-line bg-surface px-2.5 text-[12px] font-bold text-ink hover:border-teal hover:bg-mint/50 cursor-pointer shrink-0"
            >
              <CivicIcon name="flag" size={14} className="text-teal" />
              <span>Report hazard{localTotal > 0 ? ` (${localTotal})` : ''}</span>
            </button>
          )}
          <button
            type="button"
            onClick={onOpenNotes}
            className="flex min-h-10 flex-1 items-center gap-1.5 rounded-md px-1.5 text-left text-[12px] font-bold text-muted hover:bg-mint/45 hover:text-teal cursor-pointer min-w-[110px]"
          >
            <CivicIcon name="info" size={15} />
            <span className="truncate">Offline readiness</span>
          </button>
          <a
            href="tel:112"
            aria-label="Call emergency services at 112"
            className="inline-flex min-h-10 items-center justify-center gap-1.5 rounded-md bg-hazard px-3 text-[13px] font-extrabold text-paper hover:bg-[#7d1d34] transition shrink-0"
          >
            <CivicIcon name="phone" size={14} />
            112
          </a>
        </div>
      </div>
    </aside>
  )
}

function legChipTheme(mode: RouteLeg['mode']): { chip: string; icon: string; title: string } {
  switch (mode) {
    case 'bus':
      return { chip: 'bg-signal text-forest', icon: 'bus', title: 'Bus' }
    case 'metro':
      return { chip: 'bg-[#e3e0fa] text-[#352a8a]', icon: 'metro', title: 'Metro' }
    case 'transfer':
      return { chip: 'bg-surface text-forest', icon: 'transfer', title: 'Transfer' }
    case 'vehicle':
      return { chip: 'bg-[#d0e7f1] text-[#17465c]', icon: 'car', title: 'Car' }
    default:
      return { chip: 'bg-paper text-forest', icon: 'walk', title: 'Walk' }
  }
}

export function CitizenRouteTicket({
  citizenRoute,
  citizenRouteFastest,
  activeProfile,
  crowdingByPattern,
  closedBridgeCount = 0,
  originSource = 'tap',
  activeRedZone = null,
  lang,
  onOpenSms,
}: {
  citizenRoute: WorkerRouteView | null
  citizenRouteFastest?: WorkerRouteView | null
  activeProfile: CitizenProfileId
  crowdingByPattern?: Record<string, CrowdingLevel>
  closedBridgeCount?: number
  originSource?: 'tap' | 'gps'
  activeRedZone?: { hexId: string; ward: string } | null
  lang: Language
  onOpenSms: () => void
}) {
  const hasRoute = Boolean(citizenRoute?.found && citizenRoute.facility)
  const noRoute = Boolean(citizenRoute && !citizenRoute.found)
  const activeTimeS = hasRoute ? getRouteTimeS(citizenRoute!) : null
  const totalMin = activeTimeS !== null ? Math.max(1, Math.round(activeTimeS / 60)) : null
  const fastestTimeS = citizenRouteFastest?.found ? getRouteTimeS(citizenRouteFastest) : null
  const deltaMin =
    activeTimeS !== null && fastestTimeS !== null && activeProfile !== 'fastest'
      ? Math.round((activeTimeS - fastestTimeS) / 60)
      : null

  const riderMeta = useMemo(() => getRiderMeta(lang), [lang])
  const activeRider =
    riderMeta.find(
      (r) =>
        r.id === activeProfile ||
        (r.id === 'woman' && activeProfile === 'safety_proxy') ||
        (r.id === 'wheelchair' && activeProfile === 'step_free'),
    ) ?? riderMeta[0]

  const legs = hasRoute && Array.isArray(citizenRoute?.legs) ? citizenRoute!.legs : []

  return (
    <section
      aria-label="Route itinerary"
      aria-live="polite"
      className="grid min-w-0 grid-cols-[64px_minmax(0,1fr)] overflow-hidden rounded-lg border border-forest bg-forest text-paper shadow-[3px_3px_0_rgba(24,46,38,0.14)] sm:grid-cols-[100px_minmax(0,1fr)] xl:grid-cols-[118px_minmax(0,1fr)_auto] shrink-0"
    >
      {/* Left Signal-Yellow Perforated Stub */}
      <div className="row-span-2 xl:row-span-1 flex flex-col items-center justify-center gap-0.5 border-r-2 border-dashed border-[#5f5635] bg-signal px-1.5 sm:px-2 py-2 sm:py-2.5 text-forest">
        {noRoute ? (
          <CivicIcon name="alert" size={24} strokeWidth={2.2} />
        ) : totalMin !== null ? (
          <>
            <p className="text-[28px] leading-none font-black tracking-[-.06em] tabular-nums sm:text-[42px] xl:text-[46px]">
              {totalMin}
            </p>
            <p className="text-[10px] sm:text-[11px] font-extrabold tracking-wide">MIN</p>
          </>
        ) : (
          <>
            <CivicIcon name="pin" size={22} strokeWidth={2.2} />
            <p className="text-[9.5px] sm:text-[10px] font-extrabold uppercase tracking-wide">Tap</p>
          </>
        )}
      </div>

      {/* Main Ticket Body */}
      <div className="min-w-0 px-3 pt-2.5 pb-2 sm:px-4 sm:py-3 flex flex-col justify-center">
        <p className="flex flex-wrap items-center gap-1.5 text-[11.5px] font-bold text-signal">
          <CivicIcon name={noRoute || activeRedZone ? 'alert' : hasRoute ? 'clock' : 'map'} size={14} />
          {activeRedZone && (
            <span className="rounded-sm bg-hazard px-1.5 py-0 text-[10px] font-black uppercase text-paper">
              Red Zone · {activeRedZone.ward}
            </span>
          )}
          <span>
            {noRoute
              ? tr(lang, 'noOpenRoute')
              : hasRoute
                ? `${tr(lang, 'offlineRouteLabel')} · ${activeRider.label} · ${originSource === 'gps' ? 'GPS' : 'Map pin'}`
                : tr(lang, 'offlineRoutingTitle')}
          </span>
          {deltaMin !== null && deltaMin > 0 && (
            <span className="rounded-sm bg-paper/15 px-1.5 py-0 text-[10px] font-semibold text-paper">
              +{deltaMin} min vs fastest
            </span>
          )}
          {typeof citizenRoute?.stepsAvoided === 'number' && citizenRoute.stepsAvoided > 0 && (
            <span className="rounded-sm bg-paper/15 px-1.5 py-0 text-[10px] font-semibold text-paper">
              {citizenRoute.stepsAvoided} {tr(lang, 'stepsAvoided')}
            </span>
          )}
          {hasRoute && closedBridgeCount > 0 && (
            <span className="rounded-sm bg-[#97243e] px-1.5 py-0 text-[10px] font-bold text-paper">
              Avoids {closedBridgeCount} closed
            </span>
          )}
          {hasRoute &&
            citizenRoute?.mainRoadShare !== undefined &&
            citizenRoute.mainRoadShare !== null && (
              <span className="rounded-sm bg-paper/15 px-1.5 py-0 text-[10px] font-semibold text-paper">
                {Math.round(citizenRoute.mainRoadShare * 100)}% main road
              </span>
            )}
          {hasRoute &&
            typeof citizenRoute?.slopeUnknownEdges === 'number' &&
            citizenRoute.slopeUnknownEdges > 0 && (
              <span className="rounded-sm bg-[#fff4dc] px-1.5 py-0 text-[10px] font-bold text-[#794713]">
                Check bridge slope
              </span>
            )}
        </p>

        {noRoute ? (
          <div className="mt-1 space-y-1.5">
            <p className="text-[13px] text-paper/90 leading-snug">
              {citizenRoute?.reason || tr(lang, 'routeNoOpenFac')}
            </p>
            <a
              href="tel:112"
              className="inline-flex items-center gap-1.5 rounded-md bg-hazard px-2.5 py-1 text-[11.5px] font-extrabold text-paper hover:bg-[#7d1d34]"
            >
              <CivicIcon name="phone" size={13} />
              Call 112 Emergency
            </a>
          </div>
        ) : hasRoute && citizenRoute?.facility ? (
          <>
            <h2 className="mt-0.5 text-[17px] sm:text-[20px] leading-tight font-black tracking-tight truncate">
              {citizenRoute.facility.name}
            </h2>
            {legs.length > 0 && (
              <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1.5">
                {legs.map((leg, idx) => {
                  const st = legChipTheme(leg.mode)
                  const isTransit = leg.mode === 'bus' || leg.mode === 'metro'
                  const patternKey =
                    leg.routePatternId !== null && leg.routePatternId !== undefined
                      ? String(leg.routePatternId)
                      : null
                  const crowdLevel =
                    leg.crowding ??
                    (isTransit && patternKey && crowdingByPattern
                      ? crowdingByPattern[patternKey]
                      : undefined)
                  const label =
                    isTransit && leg.routeLabel
                      ? leg.routeLabel
                      : isTransit && patternKey
                        ? `${st.title} ${patternKey}`
                        : st.title
                  return (
                    <div
                      key={`${leg.mode}-${patternKey ?? 'x'}-${idx}`}
                      className="inline-flex items-center gap-1.5 text-[12px] font-semibold"
                    >
                      <span
                        className={`grid h-6 w-6 shrink-0 place-items-center rounded-full ${st.chip}`}
                      >
                        <CivicIcon name={st.icon} size={13} strokeWidth={2} />
                      </span>
                      <span className="truncate max-w-[140px]">{label}</span>
                      <span className="text-paper/80 tabular-nums">{fmtMin(leg.timeS)}</span>
                      {isTransit && (crowdLevel === 'amber' || crowdLevel === 'red') && (
                        <span
                          className={`inline-flex items-center gap-0.5 rounded-sm px-1 text-[9.5px] font-bold ${
                            crowdLevel === 'red'
                              ? 'bg-[#f9d6d8] text-[#7a172e]'
                              : 'bg-[#fff4dc] text-[#794713]'
                          }`}
                        >
                          <CautionIcon kind="crowd" size={9} />
                          {crowdLabel(crowdLevel, lang)}
                        </span>
                      )}
                      {leg.stepsCount > 0 && (
                        <span className="inline-flex items-center gap-0.5 rounded-sm bg-[#f9d6d8] px-1 text-[9.5px] font-bold text-[#7a172e]">
                          <CautionIcon kind="stairs" size={9} />
                          {leg.stepsCount}
                        </span>
                      )}
                      {leg.slopeUnknownEdges > 0 && (
                        <span className="inline-flex items-center gap-0.5 rounded-sm bg-[#fff4dc] px-1 text-[9.5px] font-bold text-[#794713]">
                          <CautionIcon kind="slope" size={9} />
                          {tr(lang, 'unknownSlope')}
                        </span>
                      )}
                      {idx < legs.length - 1 && (
                        <span
                          aria-hidden="true"
                          className="ml-0.5 hidden h-px w-3 border-t border-dashed border-[#8ba396] sm:inline-block"
                        />
                      )}
                    </div>
                  )
                })}
              </div>
            )}
          </>
        ) : (
          <p className="mt-1 text-[13px] font-medium text-paper/90 leading-snug">
            {tr(lang, 'clickMapRoute')}
          </p>
        )}
      </div>

      {/* Right Send Help SMS Action */}
      <div className="flex items-center px-3 pb-2.5 sm:px-4 xl:pl-0 xl:py-3">
        <button
          type="button"
          onClick={onOpenSms}
          className="inline-flex min-h-10 w-full sm:w-auto items-center justify-center gap-1.5 whitespace-nowrap rounded-md border border-[#9c884e] bg-signal px-3 text-[12px] sm:text-[12.5px] font-extrabold text-forest hover:bg-[#fceda4] transition cursor-pointer"
        >
          <CivicIcon name="sms" size={16} strokeWidth={2} />
          <span>{tr(lang, 'shareSms')}</span>
          <CivicIcon name="right" size={13} className="hidden sm:block" />
        </button>
      </div>
    </section>
  )
}
