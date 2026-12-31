import { useEffect, useRef, useState } from 'react'
import maplibregl from 'maplibre-gl'
import { Protocol } from 'pmtiles'
import type {
  BasemapResponse,
  BaseResponse,
  CitizenPointRouteResponse,
  CitizenReportItem,
  CitizenRouteResult,
  CrowdingCorridorItem,
  FacilityQuery,
  FocusTarget,
  HexEvalStatus,
  LayerVisibility,
  ShuttlePlacement,
  TransitResponse,
} from '../types'
import { type Language, tr } from '../i18n'
import { fmtMin, fmtNum, hasValidCoords } from '../utils'
import { CivicIcon } from './RiderIcons'

let pmtilesProtocolRegistered = false
function ensurePmtilesProtocol() {
  if (pmtilesProtocolRegistered) return
  const protocol = new Protocol()
  maplibregl.addProtocol('pmtiles', protocol.tile)
  pmtilesProtocolRegistered = true
}

function escHtml(s: unknown): string {
  return String(s ?? '').replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c] || c
  ))
}

function createCutoffHatchImage(): { width: number; height: number; data: Uint8Array } {
  const size = 12
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')
  if (!ctx) {
    return { width: size, height: size, data: new Uint8Array(size * size * 4) }
  }
  ctx.fillStyle = 'rgba(225, 29, 72, 0.16)'
  ctx.fillRect(0, 0, size, size)
  ctx.strokeStyle = 'rgba(190, 18, 60, 0.72)'
  ctx.lineWidth = 1.7
  ctx.beginPath()
  ctx.moveTo(-2, size)
  ctx.lineTo(size, -2)
  ctx.moveTo(0, size + 2)
  ctx.lineTo(size + 2, 0)
  ctx.stroke()
  const imgData = ctx.getImageData(0, 0, size, size)
  return { width: size, height: size, data: new Uint8Array(imgData.data.buffer) }
}

interface MapViewProps {
  base: BaseResponse
  basemap: BasemapResponse | null
  mode: 'citizen' | 'admin'
  lang: Language
  hexStatuses?: HexEvalStatus[]
  cutOffHexIds?: string[]
  closedBridgeIds: string[]
  localBlockedIds: string[]
  shuttles: ShuttlePlacement[]
  crowdedCorridors?: CrowdingCorridorItem[]
  shortTurnDetours?: [number, number][][]
  transit?: TransitResponse | null
  blockedStationIds?: string[]
  blockedRoutePatternIds?: string[]
  selectedFacilityType: FacilityQuery
  unreachableFacilityIds?: string[]
  citizenWellLit?: boolean
  citizenStepFree?: boolean
  citizenOrigin?: [number, number] | null
  citizenOriginSource?: 'tap' | 'gps'
  citizenRoute?: CitizenRouteResult | null
  customFrom?: { lon: number; lat: number; name?: string } | null
  customTo?: { lon: number; lat: number; name?: string } | null
  customRoute?: CitizenPointRouteResponse | null
  mapTapTarget?: null | 'from' | 'to'
  onCancelMapTap?: () => void
  markBlockMode?: boolean
  markReportMode?: 'block' | 'crowded' | 'dark'
  localFlagCount?: number
  smsReports?: CitizenReportItem[]
  advisoryLabel?: string
  hasAdvisoryAlert?: boolean
  onOpenAdvisory?: () => void
  onOpenFlag?: () => void
  onCancelFlag?: () => void
  focusTarget?: FocusTarget | null
  toast?: { msg: string; kind: 'info' | 'ok' | 'error' } | null
  onToggleBridge?: (bridgeId: string) => void
  onToggleStation?: (stationId: string) => void
  onToggleRoutePattern?: (patternId: string) => void
  onToggleLocalBlock?: (bridgeId: string) => void
  onMarkBlockMiss?: () => void
  onMapTap?: (lon: number, lat: number) => void
}

function makeHexFeatureCollection(
  base: BaseResponse,
  hexStatuses?: HexEvalStatus[],
  cutOffHexIds?: string[],
) {
  const statusMap = new Map<string, HexEvalStatus>()
  if (hexStatuses) {
    for (const h of hexStatuses) statusMap.set(h.hex_id, h)
  }
  const cutSet = new Set(cutOffHexIds ?? [])
  return {
    type: 'FeatureCollection' as const,
    features: base.hexes.map((hx) => {
      const st = statusMap.get(hx.hex_id)
      const cutOff = st ? st.cut_off : cutSet.has(hx.hex_id)
      const timeS = st && st.time_s !== null ? st.time_s : -1
      const deltaS = st && st.delta_s !== null ? st.delta_s : 0
      return {
        type: 'Feature' as const,
        properties: {
          hex_id: hx.hex_id,
          ward: hx.ward,
          population: hx.population,
          cut_off: cutOff ? 1 : 0,
          has_eval: st || cutSet.size > 0 ? 1 : 0,
          time_s: timeS,
          delta_s: deltaS,
        },
        geometry: {
          type: 'Polygon' as const,
          coordinates: [hx.polygon],
        },
      }
    }),
  }
}

function makeRiverFeatureCollection(base: BaseResponse): GeoJSON.FeatureCollection {
  const features: GeoJSON.Feature[] = []
  const gj = base.rivers_geojson as GeoJSON.GeoJSON | null | undefined
  if (gj && typeof gj === 'object') {
    if (gj.type === 'FeatureCollection') {
      for (const f of gj.features) {
        if (
          f.geometry &&
          (f.geometry.type === 'LineString' || f.geometry.type === 'MultiLineString') &&
          String((f.properties as Record<string, unknown> | null)?.waterway ?? 'river') !== 'canal'
        ) {
          features.push(f)
        }
      }
    } else if (gj.type === 'Feature' && gj.geometry) {
      features.push(gj)
    }
  }
  if (features.length === 0 && base.river_line.length >= 2) {
    features.push({
      type: 'Feature',
      properties: {},
      geometry: {
        type: 'LineString',
        coordinates: base.river_line,
      },
    })
  }
  return { type: 'FeatureCollection', features }
}

function makeBridgeFeatureCollection(
  base: BaseResponse,
  closedBridgeIds: string[],
  localBlockedIds: string[],
  isCitizen: boolean,
) {
  const closedSet = new Set(closedBridgeIds)
  const localSet = new Set(isCitizen ? localBlockedIds : [])
  return {
    type: 'FeatureCollection' as const,
    features: base.bridges.map((b) => {
      const isLocal = localSet.has(b.id)
      const isClosed = closedSet.has(b.id)
      const status = isLocal ? 'local' : isClosed ? 'closed' : b.kind
      return {
        type: 'Feature' as const,
        properties: {
          id: b.id,
          name: b.name,
          kind: b.kind,
          closed: isClosed || isLocal ? 1 : 0,
          is_local: isLocal ? 1 : 0,
          status,
          threshold: b.discharge_threshold,
        },
        geometry: {
          type: 'LineString' as const,
          coordinates: b.coordinates.length >= 2 ? b.coordinates : [[b.lon, b.lat], [b.lon, b.lat]],
        },
      }
    }),
  }
}

function makeBridgePoints(
  base: BaseResponse,
  closedBridgeIds: string[],
  localBlockedIds: string[],
  isCitizen: boolean,
) {
  const closedSet = new Set(closedBridgeIds)
  const localSet = new Set(isCitizen ? localBlockedIds : [])
  return {
    type: 'FeatureCollection' as const,
    features: base.bridges
      .filter((b) => {
        const isLocal = localSet.has(b.id)
        const isClosed = closedSet.has(b.id)
        return isLocal || (isClosed && b.kind === 'river_bridge') || b.kind === 'river_bridge'
      })
      .map((b) => {
        const isLocal = localSet.has(b.id)
        const isClosed = closedSet.has(b.id)
        return {
          type: 'Feature' as const,
          properties: {
            id: b.id,
            name: b.name,
            kind: b.kind,
            closed: isClosed ? 1 : 0,
            is_local: isLocal ? 1 : 0,
            threshold: b.discharge_threshold,
          },
          geometry: {
            type: 'Point' as const,
            coordinates: [b.lon, b.lat],
          },
        }
      }),
  }
}

function makeFacilityPoints(
  base: BaseResponse,
  selectedType: FacilityQuery,
  mode: 'citizen' | 'admin',
  unreachableIds: string[],
  citizenWellLit: boolean,
  citizenStepFree: boolean,
) {
  const unreachSet = new Set(mode === 'admin' ? unreachableIds : [])
  return {
    type: 'FeatureCollection' as const,
    features: base.facilities
      .filter((f) => selectedType === 'all' || f.type === selectedType)
      .filter((f) => {
        if (mode !== 'citizen') return true
        if (!f.open) return false
        if (citizenWellLit && !f.well_lit_access) return false
        if (citizenStepFree && !f.step_free_access) return false
        return true
      })
      .map((f) => ({
        type: 'Feature' as const,
        properties: {
          id: f.id,
          name: f.name,
          type: f.type,
          crowding: f.crowding_level,
          unreachable: unreachSet.has(f.id) ? 1 : 0,
        },
        geometry: {
          type: 'Point' as const,
          coordinates: [f.lon, f.lat],
        },
      })),
  }
}

function makeCrowdedCorridors(corridors: CrowdingCorridorItem[]) {
  return {
    type: 'FeatureCollection' as const,
    features: corridors
      .filter(
        (c) =>
          (c.crowding_flag === 'amber' || c.crowding_flag === 'red') &&
          Array.isArray(c.coords) &&
          c.coords.length >= 2,
      )
      .map((c) => ({
        type: 'Feature' as const,
        properties: {
          pattern_id: c.pattern_id,
          route_name: c.route_name,
          crowding: c.crowding_flag,
          ratio: Number(c.scen_ratio ?? c.max_segment_ratio ?? 0),
          headway_min: c.headway_min ?? -1,
          headway_source: c.headway_source ?? 'unknown',
          calibration_status: c.calibration_status ?? 'uncalibrated',
        },
        geometry: {
          type: 'LineString' as const,
          coordinates: c.coords as [number, number][],
        },
      })),
  }
}

function makeShortTurnDetours(detours: [number, number][][]) {
  return {
    type: 'FeatureCollection' as const,
    features: detours
      .filter((line) => Array.isArray(line) && line.length >= 2)
      .map((line, idx) => ({
        type: 'Feature' as const,
        properties: { idx },
        geometry: {
          type: 'LineString' as const,
          coordinates: line,
        },
      })),
  }
}

function makeTransitBusPatterns(
  transit: TransitResponse | null | undefined,
  blockedRoutePatternIds: string[],
) {
  const blockedSet = new Set(blockedRoutePatternIds)
  return {
    type: 'FeatureCollection' as const,
    features: (transit?.bus_patterns ?? [])
      .filter((b) => Array.isArray(b.coords) && b.coords.length >= 2)
      .map((b) => ({
        type: 'Feature' as const,
        properties: {
          route_pattern_id: b.route_pattern_id,
          label: b.label,
          edge_count: b.edge_count,
          blocked: blockedSet.has(b.route_pattern_id) ? 1 : 0,
        },
        geometry: {
          type: 'LineString' as const,
          coordinates: b.coords,
        },
      })),
  }
}

function makeTransitMetroStations(
  transit: TransitResponse | null | undefined,
  blockedStationIds: string[],
) {
  const blockedSet = new Set(blockedStationIds.map((id) => id.trim().toLowerCase()))
  return {
    type: 'FeatureCollection' as const,
    features: (transit?.metro_stations ?? [])
      .filter((s) => hasValidCoords(s.lon, s.lat))
      .map((s) => ({
        type: 'Feature' as const,
        properties: {
          id: s.id,
          name: s.name,
          underground: s.underground ? 1 : 0,
          blocked:
            blockedSet.has(s.id.trim().toLowerCase()) ||
            blockedSet.has(s.name.trim().toLowerCase())
              ? 1
              : 0,
        },
        geometry: {
          type: 'Point' as const,
          coordinates: [s.lon, s.lat],
        },
      })),
  }
}

function makeShuttleRoutes(shuttles: ShuttlePlacement[]) {
  return {
    type: 'FeatureCollection' as const,
    features: shuttles
      .filter((s) => Array.isArray(s.route_coords) && s.route_coords.length >= 2)
      .map((s) => ({
        type: 'Feature' as const,
        properties: {
          id: s.shuttle_id,
          name: s.name,
          crowding: s.crowding_flag,
        },
        geometry: {
          type: 'LineString' as const,
          coordinates: s.route_coords as [number, number][],
        },
      })),
  }
}

function makeShuttleRouteEnds(shuttles: ShuttlePlacement[]) {
  return {
    type: 'FeatureCollection' as const,
    features: shuttles
      .filter((s) => Array.isArray(s.route_coords) && s.route_coords.length >= 2)
      .map((s) => {
        const coords = s.route_coords as [number, number][]
        return {
          type: 'Feature' as const,
          properties: {
            id: s.shuttle_id,
            crowding: s.crowding_flag,
          },
          geometry: {
            type: 'Point' as const,
            coordinates: coords[coords.length - 1],
          },
        }
      }),
  }
}

function makeShuttlePoints(shuttles: ShuttlePlacement[]) {
  return {
    type: 'FeatureCollection' as const,
    features: shuttles.map((s) => ({
      type: 'Feature' as const,
      properties: {
        id: s.shuttle_id,
        name: s.name,
        corridor: s.corridor,
        crowding: s.crowding_flag,
        load_ratio: s.load_ratio,
        label: 'S',
      },
      geometry: {
        type: 'Point' as const,
        coordinates: [s.lon, s.lat],
      },
    })),
  }
}

function makeCitizenRouteLines(route?: CitizenRouteResult | null) {
  const path = route?.found && route.path && route.path.length >= 2 ? route.path : null
  return {
    type: 'FeatureCollection' as const,
    features: path
      ? [
          {
            type: 'Feature' as const,
            properties: {},
            geometry: {
              type: 'LineString' as const,
              coordinates: path,
            },
          },
        ]
      : [],
  }
}

function makeCitizenRouteLegs(route?: CitizenRouteResult | null) {
  if (!route?.found || !Array.isArray(route.legs) || route.legs.length === 0) {
    return { type: 'FeatureCollection' as const, features: [] as GeoJSON.Feature[] }
  }
  const features: GeoJSON.Feature[] = []
  for (let i = 0; i < route.legs.length; i++) {
    const leg = route.legs[i]
    if (!Array.isArray(leg.coords) || leg.coords.length < 2) continue
    features.push({
      type: 'Feature',
      properties: {
        idx: i,
        mode: leg.mode,
        label: leg.routeLabel || leg.mode,
        crowding: leg.crowding || 'none',
        is_crowded: leg.crowding === 'red' || leg.crowding === 'amber' ? 1 : 0,
      },
      geometry: {
        type: 'LineString',
        coordinates: leg.coords,
      },
    })
  }
  return { type: 'FeatureCollection' as const, features }
}

function makeCitizenTransfers(route?: CitizenRouteResult | null) {
  if (!route?.found || !Array.isArray(route.legs) || route.legs.length < 2) {
    return { type: 'FeatureCollection' as const, features: [] as GeoJSON.Feature[] }
  }
  const features: GeoJSON.Feature[] = []
  for (let i = 0; i < route.legs.length - 1; i++) {
    const cur = route.legs[i]
    const nxt = route.legs[i + 1]
    if (!Array.isArray(cur.coords) || cur.coords.length === 0) continue
    const pt = cur.coords[cur.coords.length - 1]
    if (!Array.isArray(pt) || pt.length < 2) continue
    features.push({
      type: 'Feature',
      properties: {
        label: `${cur.routeLabel || cur.mode} → ${nxt.routeLabel || nxt.mode}`,
        mode: nxt.mode,
      },
      geometry: { type: 'Point', coordinates: pt },
    })
  }
  return { type: 'FeatureCollection' as const, features }
}

function makeCitizenMarkers(
  origin?: [number, number] | null,
  originSource: 'tap' | 'gps' = 'tap',
  route?: CitizenRouteResult | null,
) {
  const features: GeoJSON.Feature[] = []
  if (origin) {
    features.push({
      type: 'Feature',
      properties: { kind: originSource === 'gps' ? 'origin-gps' : 'origin-tap' },
      geometry: { type: 'Point', coordinates: origin },
    })
  }
  if (route?.found && route.facility) {
    features.push({
      type: 'Feature',
      properties: { kind: 'dest', name: route.facility.name },
      geometry: { type: 'Point', coordinates: [route.facility.lon, route.facility.lat] },
    })
  }
  return { type: 'FeatureCollection' as const, features }
}

function makeCustomRouteLines(route?: CitizenPointRouteResponse | null) {
  const path =
    route &&
    (route.status === 'ok' || route.status === 'partial') &&
    Array.isArray(route.path) &&
    route.path.length >= 2
      ? route.path
      : null
  return {
    type: 'FeatureCollection' as const,
    features: path
      ? [
          {
            type: 'Feature' as const,
            properties: { status: route?.status ?? 'ok' },
            geometry: {
              type: 'LineString' as const,
              coordinates: path,
            },
          },
        ]
      : [],
  }
}

function makeCustomShortfallLines(
  route?: CitizenPointRouteResponse | null,
  customTo?: { lon: number; lat: number; name?: string } | null,
) {
  if (
    route?.status === 'partial' &&
    route.closest_reachable_point &&
    route.closest_reachable_point.length >= 2 &&
    customTo &&
    hasValidCoords(customTo.lon, customTo.lat) &&
    hasValidCoords(route.closest_reachable_point[0], route.closest_reachable_point[1])
  ) {
    return {
      type: 'FeatureCollection' as const,
      features: [
        {
          type: 'Feature' as const,
          properties: { shortfall_m: route.shortfall_m ?? 0 },
          geometry: {
            type: 'LineString' as const,
            coordinates: [route.closest_reachable_point, [customTo.lon, customTo.lat]],
          },
        },
      ],
    }
  }
  return { type: 'FeatureCollection' as const, features: [] as GeoJSON.Feature[] }
}

function makeCustomMarkers(
  customFrom?: { lon: number; lat: number; name?: string } | null,
  customTo?: { lon: number; lat: number; name?: string } | null,
) {
  const features: GeoJSON.Feature[] = []
  if (customFrom && hasValidCoords(customFrom.lon, customFrom.lat)) {
    features.push({
      type: 'Feature',
      properties: { kind: 'from', label: 'A', name: customFrom.name ?? 'From' },
      geometry: { type: 'Point', coordinates: [customFrom.lon, customFrom.lat] },
    })
  }
  if (customTo && hasValidCoords(customTo.lon, customTo.lat)) {
    features.push({
      type: 'Feature',
      properties: { kind: 'to', label: 'B', name: customTo.name ?? 'To' },
      geometry: { type: 'Point', coordinates: [customTo.lon, customTo.lat] },
    })
  }
  return { type: 'FeatureCollection' as const, features }
}

const EMPTY_FC: GeoJSON.FeatureCollection = { type: 'FeatureCollection', features: [] }

function applyLayerVisibility(
  map: maplibregl.Map,
  layers: LayerVisibility,
  showCrowded: boolean,
  showDetours: boolean,
  showMetro: boolean,
  showBus: boolean,
  isAdmin: boolean,
) {
  const setVis = (id: string, visible: boolean) => {
    if (map.getLayer(id)) {
      map.setLayoutProperty(id, 'visibility', visible ? 'visible' : 'none')
    }
  }
  setVis('pm-paths', layers.streets)
  setVis('pm-rail-base', layers.streets)
  setVis('pm-rail-dash', layers.streets)
  setVis('pm-roads-minor-casing', layers.streets)
  setVis('pm-roads-minor', layers.streets)
  setVis('pm-roads-major-casing', layers.streets)
  setVis('pm-roads-major', layers.streets)
  setVis('pm-roads-labels', layers.streets)

  setVis('pm-boundaries', layers.wards)
  setVis('wards-outline', layers.wards)

  setVis('hex-fill', layers.hexes)
  setVis('hex-cutoff-hatch', layers.hexes)
  setVis('hex-cutoff-outline', layers.hexes)
  setVis('hex-outline', layers.hexes)

  setVis('facility-dots', layers.facilities)
  setVis('pm-pois-icons', layers.facilities)
  setVis('pm-places-labels', layers.facilities)

  setVis('transit-bus-line', isAdmin && showBus)
  setVis('transit-bus-line-blocked', isAdmin && showBus)
  setVis('transit-metro-dots', isAdmin && showMetro)

  setVis('crowded-corridors-casing', isAdmin && showCrowded)
  setVis('crowded-corridors-line', isAdmin && showCrowded)
  setVis('short-turn-detours-casing', isAdmin && showDetours)
  setVis('short-turn-detours-line', isAdmin && showDetours)
}

export function MapView({
  base,
  basemap,
  mode,
  lang,
  hexStatuses,
  cutOffHexIds = [],
  closedBridgeIds,
  localBlockedIds,
  shuttles,
  crowdedCorridors = [],
  shortTurnDetours = [],
  transit = null,
  blockedStationIds = [],
  blockedRoutePatternIds = [],
  selectedFacilityType,
  unreachableFacilityIds = [],
  citizenWellLit = false,
  citizenStepFree = false,
  citizenOrigin = null,
  citizenOriginSource = 'tap',
  citizenRoute = null,
  customFrom = null,
  customTo = null,
  customRoute = null,
  mapTapTarget = null,
  onCancelMapTap,
  markBlockMode = false,
  markReportMode = 'block',
  localFlagCount = 0,
  smsReports = [],
  advisoryLabel,
  hasAdvisoryAlert = false,
  onOpenAdvisory,
  onOpenFlag,
  onCancelFlag,
  focusTarget = null,
  toast = null,
  onToggleBridge,
  onToggleStation,
  onToggleRoutePattern,
  onToggleLocalBlock,
  onMarkBlockMiss,
  onMapTap,
}: MapViewProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const mapRef = useRef<maplibregl.Map | null>(null)
  const popupRef = useRef<maplibregl.Popup | null>(null)
  const styleReadyRef = useRef(false)
  const [layers, setLayers] = useState<LayerVisibility>({
    streets: true,
    wards: true,
    hexes: true,
    facilities: true,
  })
  const [showCrowded, setShowCrowded] = useState(true)
  const [showDetours, setShowDetours] = useState(true)
  const [showMetro, setShowMetro] = useState(true)
  const [showBus, setShowBus] = useState(true)
  const [layerMenuOpen, setLayerMenuOpen] = useState(false)
  const [mobileLegendOpen, setMobileLegendOpen] = useState(false)

  const visRef = useRef({ layers, showCrowded, showDetours, showMetro, showBus, mode })
  visRef.current = { layers, showCrowded, showDetours, showMetro, showBus, mode }

  const latestRef = useRef({
    base,
    basemap,
    mode,
    hexStatuses,
    cutOffHexIds,
    closedBridgeIds,
    localBlockedIds,
    shuttles,
    crowdedCorridors,
    shortTurnDetours,
    transit,
    blockedStationIds,
    blockedRoutePatternIds,
    selectedFacilityType,
    unreachableFacilityIds,
    citizenWellLit,
    citizenStepFree,
    citizenOrigin,
    citizenOriginSource,
    citizenRoute,
    customFrom,
    customTo,
    customRoute,
  })
  latestRef.current = {
    base,
    basemap,
    mode,
    hexStatuses,
    cutOffHexIds,
    closedBridgeIds,
    localBlockedIds,
    shuttles,
    crowdedCorridors,
    shortTurnDetours,
    transit,
    blockedStationIds,
    blockedRoutePatternIds,
    selectedFacilityType,
    unreachableFacilityIds,
    citizenWellLit,
    citizenStepFree,
    citizenOrigin,
    citizenOriginSource,
    citizenRoute,
    customFrom,
    customTo,
    customRoute,
  }

  const modeRef = useRef(mode)
  modeRef.current = mode
  const markBlockModeRef = useRef(markBlockMode)
  markBlockModeRef.current = markBlockMode
  const mapTapTargetRef = useRef(mapTapTarget)
  mapTapTargetRef.current = mapTapTarget
  const lastFittedKeyRef = useRef<string>('')
  const localBlockedRef = useRef(localBlockedIds)
  localBlockedRef.current = localBlockedIds
  const blockedStationsRef = useRef(blockedStationIds)
  blockedStationsRef.current = blockedStationIds
  const blockedPatternsRef = useRef(blockedRoutePatternIds)
  blockedPatternsRef.current = blockedRoutePatternIds
  const onToggleBridgeRef = useRef(onToggleBridge)
  onToggleBridgeRef.current = onToggleBridge
  const onToggleStationRef = useRef(onToggleStation)
  onToggleStationRef.current = onToggleStation
  const onToggleRoutePatternRef = useRef(onToggleRoutePattern)
  onToggleRoutePatternRef.current = onToggleRoutePattern
  const onToggleLocalBlockRef = useRef(onToggleLocalBlock)
  onToggleLocalBlockRef.current = onToggleLocalBlock
  const onMarkBlockMissRef = useRef(onMarkBlockMiss)
  onMarkBlockMissRef.current = onMarkBlockMiss
  const onMapTapRef = useRef(onMapTap)
  onMapTapRef.current = onMapTap

  const fitCity = () => {
    const map = mapRef.current
    if (!map) return
    const [minLon, minLat, maxLon, maxLat] = base.city.bbox
    map.fitBounds(
      [
        [minLon, minLat],
        [maxLon, maxLat],
      ],
      { padding: 28, duration: 350 },
    )
  }

  useEffect(() => {
    if (!containerRef.current) return

    ensurePmtilesProtocol()
    const [minLon, minLat, maxLon, maxLat] = base.city.bbox
    const origin = window.location.origin
    const pmtilesUrl = `pmtiles://${origin}/tiles/${encodeURIComponent(base.city.id)}.pmtiles`

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: {
        version: 8,
        glyphs: `${origin}/fonts/{fontstack}/{range}.pbf`,
        sprite: `${origin}/sprites/light`,
        sources: {
          protomaps: {
            type: 'vector',
            url: pmtilesUrl,
          },
        },
        layers: [
          {
            id: 'background',
            type: 'background',
            paint: { 'background-color': '#F1EFE9' },
          },
          {
            id: 'pm-earth',
            type: 'fill',
            source: 'protomaps',
            'source-layer': 'earth',
            paint: { 'fill-color': '#F7F6F1' },
          },
          {
            id: 'pm-landcover',
            type: 'fill',
            source: 'protomaps',
            'source-layer': 'landcover',
            paint: {
              'fill-color': [
                'match',
                ['get', 'kind'],
                ['forest', 'wood'],
                '#C8E6C3',
                ['grass', 'grassland', 'meadow'],
                '#D7EED2',
                ['scrub', 'shrub'],
                '#DCEBD2',
                ['farmland'],
                '#EAF1DE',
                ['sand', 'beach'],
                '#F5EBD2',
                '#DAEED4',
              ],
              'fill-opacity': 0.88,
            },
          },
          {
            id: 'pm-landuse',
            type: 'fill',
            source: 'protomaps',
            'source-layer': 'landuse',
            paint: {
              'fill-color': [
                'match',
                ['get', 'kind'],
                ['park', 'nature_reserve', 'forest', 'wood', 'grass', 'garden', 'recreation_ground'],
                '#C7E8C2',
                ['playground', 'pitch', 'golf_course', 'stadium'],
                '#D2EED0',
                ['cemetery'],
                '#DDE6DA',
                ['hospital'],
                '#FBE4E4',
                ['school', 'university', 'college', 'kindergarten'],
                '#F3EEDB',
                ['commercial', 'retail'],
                '#EFE9E0',
                ['industrial', 'railway'],
                '#EAE8E4',
                ['aerodrome', 'runway'],
                '#E4E9F0',
                ['military'],
                '#EFECE6',
                '#F0EDE6',
              ],
              'fill-opacity': 0.78,
            },
          },
          // Only Polygon features go into fill — prevents unclosed river/canal LineStrings from creating blue blobs!
          {
            id: 'pm-water',
            type: 'fill',
            source: 'protomaps',
            'source-layer': 'water',
            filter: ['==', ['geometry-type'], 'Polygon'],
            paint: { 'fill-color': '#A8D5F7', 'fill-opacity': 0.96 },
          },
          {
            id: 'pm-water-lines',
            type: 'line',
            source: 'protomaps',
            'source-layer': 'water',
            filter: ['==', ['geometry-type'], 'LineString'],
            layout: { 'line-cap': 'round', 'line-join': 'round' },
            paint: {
              'line-color': '#92C7F2',
              'line-width': ['interpolate', ['linear'], ['zoom'], 10, 1.1, 14, 3.0, 16, 5.2],
              'line-opacity': 0.9,
            },
          },
          {
            id: 'pm-buildings',
            type: 'fill',
            source: 'protomaps',
            'source-layer': 'buildings',
            minzoom: 12,
            paint: {
              'fill-color': '#E8E3DA',
              'fill-outline-color': '#D4CCC0',
              'fill-opacity': ['interpolate', ['linear'], ['zoom'], 12, 0.55, 13.5, 0.82, 15.5, 0.95],
            },
          },
          {
            id: 'pm-paths',
            type: 'line',
            source: 'protomaps',
            'source-layer': 'roads',
            minzoom: 13.5,
            filter: ['==', ['get', 'kind'], 'path'],
            layout: { 'line-cap': 'round', 'line-join': 'round' },
            paint: {
              'line-color': '#C2BBAE',
              'line-width': ['interpolate', ['linear'], ['zoom'], 13.5, 0.9, 16, 1.8],
              'line-dasharray': [2, 2],
            },
          },
          {
            id: 'pm-rail-base',
            type: 'line',
            source: 'protomaps',
            'source-layer': 'roads',
            minzoom: 11,
            filter: ['==', ['get', 'kind'], 'rail'],
            paint: {
              'line-color': '#B5BDC7',
              'line-width': ['interpolate', ['linear'], ['zoom'], 11, 1.0, 15, 2.2],
            },
          },
          {
            id: 'pm-rail-dash',
            type: 'line',
            source: 'protomaps',
            'source-layer': 'roads',
            minzoom: 11,
            filter: ['==', ['get', 'kind'], 'rail'],
            paint: {
              'line-color': '#FFFFFF',
              'line-width': ['interpolate', ['linear'], ['zoom'], 11, 0.6, 15, 1.2],
              'line-dasharray': [3, 3],
            },
          },
          {
            id: 'pm-roads-minor-casing',
            type: 'line',
            source: 'protomaps',
            'source-layer': 'roads',
            minzoom: 12,
            filter: ['in', ['get', 'kind'], ['literal', ['minor_road', 'other']]],
            layout: { 'line-cap': 'round', 'line-join': 'round' },
            paint: {
              'line-color': '#DAD4C9',
              'line-width': ['interpolate', ['linear'], ['zoom'], 12, 1.4, 14, 3.2, 16, 6.2],
            },
          },
          {
            id: 'pm-roads-minor',
            type: 'line',
            source: 'protomaps',
            'source-layer': 'roads',
            filter: ['in', ['get', 'kind'], ['literal', ['minor_road', 'other']]],
            layout: { 'line-cap': 'round', 'line-join': 'round' },
            paint: {
              'line-color': '#FFFFFF',
              'line-width': ['interpolate', ['linear'], ['zoom'], 10, 0.5, 12, 0.9, 14, 2.2, 16, 4.6],
            },
          },
          {
            id: 'pm-roads-major-casing',
            type: 'line',
            source: 'protomaps',
            'source-layer': 'roads',
            filter: ['in', ['get', 'kind'], ['literal', ['highway', 'major_road', 'medium_road']]],
            layout: { 'line-cap': 'round', 'line-join': 'round' },
            paint: {
              'line-color': [
                'match',
                ['get', 'kind'],
                'highway',
                '#DC9E3C',
                'major_road',
                '#D7C89E',
                '#D5CEC1',
              ],
              'line-width': ['interpolate', ['linear'], ['zoom'], 9, 1.6, 12, 3.4, 14, 6.4, 16, 11.2],
            },
          },
          {
            id: 'pm-roads-major',
            type: 'line',
            source: 'protomaps',
            'source-layer': 'roads',
            filter: ['in', ['get', 'kind'], ['literal', ['highway', 'major_road', 'medium_road']]],
            layout: { 'line-cap': 'round', 'line-join': 'round' },
            paint: {
              'line-color': [
                'match',
                ['get', 'kind'],
                'highway',
                '#F9C96E',
                'major_road',
                '#FEEFA8',
                '#FFFFFF',
              ],
              'line-width': ['interpolate', ['linear'], ['zoom'], 9, 0.95, 12, 2.2, 14, 4.6, 16, 8.6],
            },
          },
          {
            id: 'pm-boundaries',
            type: 'line',
            source: 'protomaps',
            'source-layer': 'boundaries',
            paint: { 'line-color': '#9E978B', 'line-width': 1, 'line-dasharray': [3, 2] },
          },
          {
            id: 'pm-water-labels',
            type: 'symbol',
            source: 'protomaps',
            'source-layer': 'water',
            minzoom: 12,
            filter: ['has', 'name'],
            layout: {
              'symbol-placement': 'line',
              'text-field': ['get', 'name'],
              'text-font': ['Noto Sans Italic'],
              'text-size': ['interpolate', ['linear'], ['zoom'], 12, 9.5, 15, 12],
              'text-letter-spacing': 0.08,
            },
            paint: {
              'text-color': '#2B72AB',
              'text-halo-color': '#FFFFFF',
              'text-halo-width': 1.5,
            },
          },
          {
            id: 'pm-roads-labels',
            type: 'symbol',
            source: 'protomaps',
            'source-layer': 'roads',
            minzoom: 12,
            filter: ['has', 'name'],
            layout: {
              'symbol-placement': 'line',
              'text-field': ['get', 'name'],
              'text-font': ['Noto Sans Regular'],
              'text-size': ['interpolate', ['linear'], ['zoom'], 12, 9.0, 14, 10.5, 16, 12.2],
              'text-padding': 4,
              'text-max-angle': 35,
            },
            paint: {
              'text-color': '#4F463B',
              'text-halo-color': '#FFFFFF',
              'text-halo-width': 1.7,
            },
          },
          {
            id: 'pm-pois-icons',
            type: 'symbol',
            source: 'protomaps',
            'source-layer': 'pois',
            minzoom: 13.5,
            filter: [
              'in',
              ['get', 'kind'],
              [
                'literal',
                [
                  'bus_stop',
                  'train_station',
                  'school',
                  'university',
                  'supermarket',
                  'park',
                  'garden',
                  'stadium',
                  'museum',
                  'library',
                  'post_office',
                  'cafe',
                  'restaurant',
                  'attraction',
                  'aerodrome',
                ],
              ],
            ],
            layout: {
              'icon-image': ['get', 'kind'],
              'icon-size': ['interpolate', ['linear'], ['zoom'], 13.5, 0.72, 16, 0.96],
              'icon-padding': 4,
              'text-field': ['coalesce', ['get', 'name'], ''],
              'text-font': ['Noto Sans Regular'],
              'text-size': 9.5,
              'text-offset': [0, 1.05],
              'text-anchor': 'top',
              'text-max-width': 8,
              'text-optional': true,
            },
            paint: {
              'text-color': '#4F463B',
              'text-halo-color': '#FFFFFF',
              'text-halo-width': 1.4,
            },
          },
          {
            id: 'pm-places-labels',
            type: 'symbol',
            source: 'protomaps',
            'source-layer': 'places',
            filter: ['has', 'name'],
            layout: {
              'text-field': ['get', 'name'],
              'text-font': ['Noto Sans Medium'],
              'text-size': ['interpolate', ['linear'], ['zoom'], 10, 10, 12.5, 11.8, 15, 15],
              'text-padding': 5,
              'text-max-width': 9,
            },
            paint: {
              'text-color': '#2E2924',
              'text-halo-color': '#FAF8F3',
              'text-halo-width': 2.0,
            },
          },
        ],
      },
      center: base.city.center,
      zoom: 12,
      pitchWithRotate: false,
      dragRotate: false,
      attributionControl: false,
    })

    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right')
    map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }), 'bottom-right')
    map.fitBounds(
      [
        [minLon, minLat],
        [maxLon, maxLat],
      ],
      { padding: 28, duration: 0 },
    )

    const popup = new maplibregl.Popup({
      closeButton: false,
      closeOnClick: false,
      className: 'anvexa-popup',
      offset: 12,
      maxWidth: '280px',
    })
    popupRef.current = popup

    map.on('load', () => {
      styleReadyRef.current = true
      const cur = latestRef.current
      if (!map.hasImage('cutoff-hatch')) {
        map.addImage('cutoff-hatch', createCutoffHatchImage(), { pixelRatio: 1 })
      }

      map.addSource('wards', {
        type: 'geojson',
        data: (cur.basemap?.wards as GeoJSON.FeatureCollection | undefined) ?? EMPTY_FC,
      })
      map.addSource('hexes', {
        type: 'geojson',
        data: makeHexFeatureCollection(cur.base, cur.hexStatuses, cur.cutOffHexIds),
      })
      map.addSource('river', {
        type: 'geojson',
        data: makeRiverFeatureCollection(cur.base),
      })
      map.addSource('bridges', {
        type: 'geojson',
        data: makeBridgeFeatureCollection(
          cur.base,
          cur.closedBridgeIds,
          cur.localBlockedIds,
          cur.mode === 'citizen',
        ),
      })
      map.addSource('bridge-points', {
        type: 'geojson',
        data: makeBridgePoints(
          cur.base,
          cur.closedBridgeIds,
          cur.localBlockedIds,
          cur.mode === 'citizen',
        ),
      })
      map.addSource('crowded-corridors', {
        type: 'geojson',
        data: makeCrowdedCorridors(cur.crowdedCorridors),
      })
      map.addSource('short-turn-detours', {
        type: 'geojson',
        data: makeShortTurnDetours(cur.shortTurnDetours),
      })
      map.addSource('transit-bus-patterns', {
        type: 'geojson',
        data: makeTransitBusPatterns(cur.transit, cur.blockedRoutePatternIds),
      })
      map.addSource('transit-metro-stations', {
        type: 'geojson',
        data: makeTransitMetroStations(cur.transit, cur.blockedStationIds),
      })
      map.addSource('shuttle-routes', {
        type: 'geojson',
        data: makeShuttleRoutes(cur.shuttles),
      })
      map.addSource('shuttle-route-ends', {
        type: 'geojson',
        data: makeShuttleRouteEnds(cur.shuttles),
      })
      map.addSource('facilities', {
        type: 'geojson',
        data: makeFacilityPoints(
          cur.base,
          cur.selectedFacilityType,
          cur.mode,
          cur.unreachableFacilityIds,
          cur.citizenWellLit,
          cur.citizenStepFree,
        ),
      })
      map.addSource('shuttles', {
        type: 'geojson',
        data: makeShuttlePoints(cur.shuttles),
      })
      const hideOfflineRouteInit =
        cur.mode === 'citizen' &&
        (Boolean(cur.customRoute) || Boolean(cur.customFrom) || Boolean(cur.customTo))
      const showOfflineCitizenInit = cur.mode === 'citizen' && !hideOfflineRouteInit
      map.addSource('citizen-route', {
        type: 'geojson',
        data: makeCitizenRouteLines(showOfflineCitizenInit ? cur.citizenRoute : null),
      })
      map.addSource('citizen-route-legs', {
        type: 'geojson',
        data: makeCitizenRouteLegs(showOfflineCitizenInit ? cur.citizenRoute : null),
      })
      map.addSource('citizen-transfers', {
        type: 'geojson',
        data: makeCitizenTransfers(showOfflineCitizenInit ? cur.citizenRoute : null),
      })
      map.addSource('citizen-markers', {
        type: 'geojson',
        data: makeCitizenMarkers(
          showOfflineCitizenInit ? cur.citizenOrigin : null,
          cur.citizenOriginSource,
          showOfflineCitizenInit ? cur.citizenRoute : null,
        ),
      })
      map.addSource('custom-route', {
        type: 'geojson',
        data: makeCustomRouteLines(cur.mode === 'citizen' ? cur.customRoute : null),
      })
      map.addSource('custom-shortfall', {
        type: 'geojson',
        data: makeCustomShortfallLines(
          cur.mode === 'citizen' ? cur.customRoute : null,
          cur.mode === 'citizen' ? cur.customTo : null,
        ),
      })
      map.addSource('custom-markers', {
        type: 'geojson',
        data: makeCustomMarkers(
          cur.mode === 'citizen' ? cur.customFrom : null,
          cur.mode === 'citizen' ? cur.customTo : null,
        ),
      })
      map.addSource('sms-reports', {
        type: 'geojson',
        data: { type: 'FeatureCollection', features: [] },
      })

      map.addLayer({
        id: 'wards-outline',
        type: 'line',
        source: 'wards',
        paint: {
          'line-color': '#64748b',
          'line-width': 1.0,
          'line-opacity': 0.32,
          'line-dasharray': [4, 4],
        },
      })

      map.addLayer({
        id: 'hex-fill',
        type: 'fill',
        source: 'hexes',
        paint: {
          'fill-color': [
            'case',
            ['==', ['get', 'cut_off'], 1],
            'rgba(0,0,0,0)',
            ['>', ['get', 'delta_s'], 60],
            '#D97706',
            '#0D9488',
          ],
          'fill-opacity': [
            'case',
            ['==', ['get', 'cut_off'], 1],
            0,
            ['==', ['get', 'has_eval'], 0],
            0,
            ['>', ['get', 'delta_s'], 60],
            0.2,
            0.04,
          ],
        },
      })

      map.addLayer({
        id: 'hex-cutoff-hatch',
        type: 'fill',
        source: 'hexes',
        filter: ['==', ['get', 'cut_off'], 1],
        paint: {
          'fill-pattern': 'cutoff-hatch',
          'fill-opacity': 0.9,
        },
      })

      map.addLayer({
        id: 'hex-cutoff-outline',
        type: 'line',
        source: 'hexes',
        filter: ['==', ['get', 'cut_off'], 1],
        paint: {
          'line-color': '#BE123C',
          'line-width': 1.2,
          'line-opacity': 0.85,
        },
      })

      map.addLayer({
        id: 'hex-outline',
        type: 'line',
        source: 'hexes',
        paint: { 'line-color': '#64748b', 'line-width': 0.55, 'line-opacity': 0.14 },
      })

      map.addLayer({
        id: 'river-casing',
        type: 'line',
        source: 'river',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: { 'line-color': '#C9E6FA', 'line-width': 5.2, 'line-opacity': 0.55 },
      })
      map.addLayer({
        id: 'river-line',
        type: 'line',
        source: 'river',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: { 'line-color': '#4AA3DF', 'line-width': 2.6, 'line-opacity': 0.85 },
      })

      // Admin click-picker bus corridor patterns
      map.addLayer({
        id: 'transit-bus-line',
        type: 'line',
        source: 'transit-bus-patterns',
        filter: ['==', ['get', 'blocked'], 0],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#0284C7',
          'line-width': ['interpolate', ['linear'], ['zoom'], 10, 1.3, 14, 2.4],
          'line-opacity': 0.34,
        },
      })
      map.addLayer({
        id: 'transit-bus-line-blocked',
        type: 'line',
        source: 'transit-bus-patterns',
        filter: ['==', ['get', 'blocked'], 1],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#E11D48',
          'line-width': ['interpolate', ['linear'], ['zoom'], 10, 2.8, 14, 4.4],
          'line-opacity': 0.94,
        },
      })

      // Amber / Red Crowded Surviving Corridors (stress screening)
      map.addLayer({
        id: 'crowded-corridors-casing',
        type: 'line',
        source: 'crowded-corridors',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': 'rgba(255, 255, 255, 0.88)',
          'line-width': 5.6,
        },
      })
      map.addLayer({
        id: 'crowded-corridors-line',
        type: 'line',
        source: 'crowded-corridors',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': [
            'match',
            ['get', 'crowding'],
            'red',
            '#E11D48',
            '#D97706',
          ],
          'line-width': 3.4,
          'line-opacity': 0.88,
        },
      })

      // Dashed teal Plan C short-turn detours
      map.addLayer({
        id: 'short-turn-detours-casing',
        type: 'line',
        source: 'short-turn-detours',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': 'rgba(255, 255, 255, 0.82)',
          'line-width': 4.0,
        },
      })
      map.addLayer({
        id: 'short-turn-detours-line',
        type: 'line',
        source: 'short-turn-detours',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#0D9488',
          'line-width': 2.2,
          'line-dasharray': [2.5, 1.8],
          'line-opacity': 0.85,
        },
      })

      map.addLayer({
        id: 'bridge-lines-open',
        type: 'line',
        source: 'bridges',
        filter: ['==', ['get', 'closed'], 0],
        layout: { 'line-cap': 'round' },
        paint: {
          'line-color': [
            'match',
            ['get', 'kind'],
            'river_bridge',
            '#0D9488',
            'underpass',
            '#7C3AED',
            '#64748B',
          ],
          'line-width': [
            'match',
            ['get', 'kind'],
            'river_bridge',
            3.0,
            'underpass',
            2.2,
            1.6,
          ],
        },
      })

      map.addLayer({
        id: 'bridge-lines-closed',
        type: 'line',
        source: 'bridges',
        filter: ['all', ['==', ['get', 'closed'], 1], ['==', ['get', 'is_local'], 0]],
        layout: { 'line-cap': 'round' },
        paint: {
          'line-color': '#E11D48',
          'line-width': ['match', ['get', 'kind'], 'river_bridge', 4.4, 3.0],
        },
      })

      map.addLayer({
        id: 'bridge-lines-local',
        type: 'line',
        source: 'bridges',
        filter: ['==', ['get', 'is_local'], 1],
        layout: { 'line-cap': 'round' },
        paint: {
          'line-color': '#D97706',
          'line-width': 4.4,
          'line-dasharray': [2.2, 1.4],
        },
      })

      // Keep interpolate expression with zoom strictly top-level
      map.addLayer({
        id: 'bridge-dots',
        type: 'circle',
        source: 'bridge-points',
        paint: {
          'circle-radius': [
            'interpolate',
            ['linear'],
            ['zoom'],
            10,
            ['case', ['==', ['get', 'is_local'], 1], 4.8, ['==', ['get', 'closed'], 1], 3.2, 2.0],
            14,
            ['case', ['==', ['get', 'is_local'], 1], 4.8, ['==', ['get', 'closed'], 1], 5.0, 3.8],
          ],
          'circle-color': [
            'case',
            ['==', ['get', 'is_local'], 1],
            '#D97706',
            ['==', ['get', 'closed'], 1],
            '#E11D48',
            '#0D9488',
          ],
          'circle-stroke-color': '#FFFFFF',
          'circle-stroke-width': ['case', ['==', ['get', 'is_local'], 1], 1.4, 0.9],
          'circle-opacity': 0.94,
        },
      })

      // Road-following shuttle route polylines
      map.addLayer({
        id: 'shuttle-route-casing',
        type: 'line',
        source: 'shuttle-routes',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': 'rgba(255, 255, 255, 0.94)',
          'line-width': 5.8,
        },
      })
      map.addLayer({
        id: 'shuttle-route-line',
        type: 'line',
        source: 'shuttle-routes',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': [
            'match',
            ['get', 'crowding'],
            'red',
            '#E11D48',
            'amber',
            '#D97706',
            '#059669',
          ],
          'line-width': 3.3,
          'line-dasharray': [2.2, 1.3],
        },
      })
      map.addLayer({
        id: 'shuttle-route-ends',
        type: 'circle',
        source: 'shuttle-route-ends',
        paint: {
          'circle-radius': 4.5,
          'circle-color': [
            'match',
            ['get', 'crowding'],
            'red',
            '#E11D48',
            'amber',
            '#D97706',
            '#059669',
          ],
          'circle-stroke-color': '#FFFFFF',
          'circle-stroke-width': 1.5,
        },
      })

      map.addLayer({
        id: 'facility-dots',
        type: 'circle',
        source: 'facilities',
        paint: {
          'circle-radius': ['interpolate', ['linear'], ['zoom'], 10, 1.8, 13, 3.0, 15, 5.2],
          'circle-color': [
            'case',
            ['==', ['get', 'unreachable'], 1],
            '#94A3B8',
            [
              'match',
              ['get', 'type'],
              'hospital',
              '#0284C7',
              'school',
              '#0D9488',
              'market',
              '#D97706',
              'shelter',
              '#059669',
              '#334155',
            ],
          ],
          'circle-stroke-color': '#FFFFFF',
          'circle-stroke-width': ['interpolate', ['linear'], ['zoom'], 10, 0.5, 14, 1.4],
          'circle-opacity': ['interpolate', ['linear'], ['zoom'], 10, 0.48, 13, 0.72, 15, 0.94],
        },
      })

      // Keep interpolate expression with zoom strictly top-level
      map.addLayer({
        id: 'transit-metro-dots',
        type: 'circle',
        source: 'transit-metro-stations',
        paint: {
          'circle-radius': ['interpolate', ['linear'], ['zoom'], 10, 3.8, 14, 6.6],
          'circle-color': [
            'case',
            ['==', ['get', 'blocked'], 1],
            '#E11D48',
            ['==', ['get', 'underground'], 1],
            '#0F172A',
            '#FFFFFF',
          ],
          'circle-stroke-color': [
            'case',
            ['==', ['get', 'blocked'], 1],
            '#FFFFFF',
            ['==', ['get', 'underground'], 1],
            '#FFFFFF',
            '#0F172A',
          ],
          'circle-stroke-width': 2,
          'circle-opacity': 0.96,
        },
      })

      map.addLayer({
        id: 'shuttle-dots',
        type: 'circle',
        source: 'shuttles',
        paint: {
          'circle-radius': 9,
          'circle-color': [
            'match',
            ['get', 'crowding'],
            'red',
            '#E11D48',
            'amber',
            '#D97706',
            '#059669',
          ],
          'circle-stroke-color': '#FFFFFF',
          'circle-stroke-width': 2,
        },
      })
      map.addLayer({
        id: 'shuttle-labels',
        type: 'symbol',
        source: 'shuttles',
        layout: {
          'text-field': 'S',
          'text-font': ['Noto Sans Medium'],
          'text-size': 10,
          'text-allow-overlap': true,
          'text-ignore-placement': true,
        },
        paint: {
          'text-color': '#FFFFFF',
        },
      })

      // Citizen offline route fallback + styled multimodal legs + transfer rings
      map.addLayer({
        id: 'citizen-route-casing',
        type: 'line',
        source: 'citizen-route',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: { 'line-color': 'rgba(255, 255, 255, 0.92)', 'line-width': 6.6 },
      })
      map.addLayer({
        id: 'citizen-route-line',
        type: 'line',
        source: 'citizen-route',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: { 'line-color': '#94A3B8', 'line-width': 3.0, 'line-opacity': 0.35 },
      })
      map.addLayer({
        id: 'citizen-leg-crowding-halo',
        type: 'line',
        source: 'citizen-route-legs',
        filter: ['==', ['get', 'is_crowded'], 1],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': [
            'match',
            ['get', 'crowding'],
            'red',
            '#E11D48',
            '#D97706',
          ],
          'line-width': 9.5,
          'line-opacity': 0.42,
        },
      })
      map.addLayer({
        id: 'citizen-leg-casing',
        type: 'line',
        source: 'citizen-route-legs',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: { 'line-color': '#FFFFFF', 'line-width': 6.4 },
      })
      map.addLayer({
        id: 'citizen-leg-walk',
        type: 'line',
        source: 'citizen-route-legs',
        filter: ['in', ['get', 'mode'], ['literal', ['walk', 'transfer']]],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#263e36',
          'line-width': 3.6,
          'line-dasharray': [1.2, 1.8],
        },
      })
      map.addLayer({
        id: 'citizen-leg-transit',
        type: 'line',
        source: 'citizen-route-legs',
        filter: ['in', ['get', 'mode'], ['literal', ['bus', 'metro', 'vehicle']]],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': [
            'match',
            ['get', 'mode'],
            'metro',
            '#5145ba',
            'vehicle',
            '#0670a1',
            '#195842',
          ],
          'line-width': 5.0,
        },
      })
      map.addLayer({
        id: 'citizen-transfer-dots',
        type: 'circle',
        source: 'citizen-transfers',
        paint: {
          'circle-radius': 6,
          'circle-color': '#f9e276',
          'circle-stroke-color': '#195842',
          'circle-stroke-width': 2.4,
        },
      })
      map.addLayer({
        id: 'citizen-marker-dots',
        type: 'circle',
        source: 'citizen-markers',
        paint: {
          'circle-radius': ['case', ['==', ['get', 'kind'], 'dest'], 9, 7.5],
          'circle-color': [
            'match',
            ['get', 'kind'],
            'dest',
            '#f9e276',
            'origin-gps',
            '#2175c5',
            '#182e26',
          ],
          'circle-stroke-color': ['case', ['==', ['get', 'kind'], 'dest'], '#182e26', '#ffffff'],
          'circle-stroke-width': ['case', ['==', ['get', 'kind'], 'dest'], 2.5, 2.5],
        },
      })
      // Custom point-to-point route (solid open path + dashed crimson shortfall + A/B pins)
      map.addLayer({
        id: 'custom-route-casing',
        type: 'line',
        source: 'custom-route',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: { 'line-color': '#FAF8F3', 'line-width': 8.4 },
      })
      map.addLayer({
        id: 'custom-route-line',
        type: 'line',
        source: 'custom-route',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: { 'line-color': '#195842', 'line-width': 5.0 },
      })
      map.addLayer({
        id: 'custom-shortfall-casing',
        type: 'line',
        source: 'custom-shortfall',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': 'rgba(250, 248, 243, 0.9)',
          'line-width': 6.0,
        },
      })
      map.addLayer({
        id: 'custom-shortfall-line',
        type: 'line',
        source: 'custom-shortfall',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#97243e',
          'line-width': 3.6,
          'line-dasharray': [2, 2],
        },
      })
      map.addLayer({
        id: 'custom-marker-dots',
        type: 'circle',
        source: 'custom-markers',
        paint: {
          'circle-radius': ['case', ['==', ['get', 'kind'], 'to'], 10.5, 9.5],
          'circle-color': ['case', ['==', ['get', 'kind'], 'from'], '#195842', '#97243e'],
          'circle-stroke-color': ['case', ['==', ['get', 'kind'], 'from'], '#FAF8F3', '#f9e276'],
          'circle-stroke-width': 2.8,
        },
      })
      map.addLayer({
        id: 'custom-marker-labels',
        type: 'symbol',
        source: 'custom-markers',
        layout: {
          'text-field': ['get', 'label'],
          'text-font': ['Noto Sans Medium'],
          'text-size': 10.5,
          'text-allow-overlap': true,
          'text-ignore-placement': true,
        },
        paint: {
          'text-color': '#FFFFFF',
        },
      })
      map.addLayer({
        id: 'sms-reports-halo',
        type: 'circle',
        source: 'sms-reports',
        paint: {
          'circle-radius': [
            'match',
            ['get', 'kind'],
            'emergency',
            18,
            'assist',
            15,
            13,
          ],
          'circle-color': [
            'match',
            ['get', 'kind'],
            'emergency',
            'rgba(151, 36, 62, 0.30)',
            'assist',
            'rgba(151, 36, 62, 0.22)',
            'transport',
            'rgba(217, 119, 6, 0.26)',
            'safe',
            'rgba(25, 88, 66, 0.22)',
            'rgba(217, 119, 6, 0.22)',
          ],
        },
      })
      map.addLayer({
        id: 'sms-reports-dots',
        type: 'circle',
        source: 'sms-reports',
        paint: {
          'circle-radius': [
            'match',
            ['get', 'kind'],
            'emergency',
            8.5,
            7,
          ],
          'circle-color': [
            'match',
            ['get', 'kind'],
            'emergency',
            '#97243e',
            'assist',
            '#97243e',
            'blocked',
            '#97243e',
            'transport',
            '#d97706',
            'safe',
            '#195842',
            '#a05414',
          ],
          'circle-stroke-color': '#f9e276',
          'circle-stroke-width': 2.2,
        },
      })

      applyLayerVisibility(
        map,
        visRef.current.layers,
        visRef.current.showCrowded,
        visRef.current.showDetours,
        visRef.current.showMetro,
        visRef.current.showBus,
        visRef.current.mode === 'admin',
      )

      map.on('click', (ev) => {
        const bbox: [maplibregl.PointLike, maplibregl.PointLike] = [
          [ev.point.x - 8, ev.point.y - 8],
          [ev.point.x + 8, ev.point.y + 8],
        ]
        const bridgeHits = map.queryRenderedFeatures(bbox, {
          layers: ['bridge-dots', 'bridge-lines-closed', 'bridge-lines-local', 'bridge-lines-open'],
        })
        if (modeRef.current === 'admin') {
          const bid = bridgeHits[0]?.properties?.id
          if (typeof bid === 'string' && onToggleBridgeRef.current) {
            onToggleBridgeRef.current(bid)
            return
          }
          if (visRef.current.showMetro && map.getLayer('transit-metro-dots')) {
            const metroHits = map.queryRenderedFeatures(bbox, {
              layers: ['transit-metro-dots'],
            })
            const sid = metroHits[0]?.properties?.id
            if (sid !== undefined && sid !== null && onToggleStationRef.current) {
              onToggleStationRef.current(String(sid))
              return
            }
          }
          if (visRef.current.showBus && map.getLayer('transit-bus-line')) {
            const busLayers = ['transit-bus-line-blocked', 'transit-bus-line'].filter((id) =>
              Boolean(map.getLayer(id)),
            )
            const busHits = map.queryRenderedFeatures(bbox, { layers: busLayers })
            const pid = busHits[0]?.properties?.route_pattern_id
            if (pid !== undefined && pid !== null && onToggleRoutePatternRef.current) {
              onToggleRoutePatternRef.current(String(pid))
              return
            }
          }
          return
        }

        if (mapTapTargetRef.current !== null && onMapTapRef.current) {
          onMapTapRef.current(ev.lngLat.lng, ev.lngLat.lat)
          return
        }

        if (markBlockModeRef.current) {
          const bid = bridgeHits[0]?.properties?.id
          if (typeof bid === 'string' && onToggleLocalBlockRef.current) {
            onToggleLocalBlockRef.current(bid)
          } else {
            onMarkBlockMissRef.current?.()
          }
          return
        }

        if (onMapTapRef.current) {
          onMapTapRef.current(ev.lngLat.lng, ev.lngLat.lat)
        }
      })

      map.on('mousemove', (ev) => {
        if (modeRef.current === 'citizen' && mapTapTargetRef.current !== null) {
          map.getCanvas().style.cursor = 'crosshair'
          popup.remove()
          return
        }
        const bbox: [maplibregl.PointLike, maplibregl.PointLike] = [
          [ev.point.x - 6, ev.point.y - 6],
          [ev.point.x + 6, ev.point.y + 6],
        ]
        const bridgeHits = map.queryRenderedFeatures(bbox, {
          layers: ['bridge-dots', 'bridge-lines-closed', 'bridge-lines-local', 'bridge-lines-open'],
        })
        if (bridgeHits.length > 0) {
          const p = bridgeHits[0].properties || {}
          const id = String(p.id || '')
          const isLocal = localBlockedRef.current.includes(id)
          const hint =
            modeRef.current === 'admin'
              ? '<br/><em style="color:#475569">Click to toggle closure</em>'
              : markBlockModeRef.current
                ? `<br/><em style="color:#475569">Click to ${isLocal ? 'unblock' : 'mark blocked'} on this phone</em>`
                : isLocal
                  ? '<br/><span style="color:#B45309;font-weight:600">Blocked on this phone (local)</span>'
                  : ''
          map.getCanvas().style.cursor =
            modeRef.current === 'admin' || markBlockModeRef.current ? 'pointer' : 'crosshair'
          popup
            .setLngLat(ev.lngLat)
            .setHTML(
              `<strong>${escHtml(p.name)}</strong><br/>${escHtml(p.kind)} · threshold ${fmtNum(Number(p.threshold || 0))} cusecs${hint}`,
            )
            .addTo(map)
          return
        }

        if (modeRef.current === 'admin') {
          if (map.getLayer('sms-reports-dots')) {
            const smsHits = map.queryRenderedFeatures(bbox, { layers: ['sms-reports-dots'] })
            if (smsHits.length > 0) {
              const p = smsHits[0].properties || {}
              map.getCanvas().style.cursor = 'pointer'
              const kindText = String(p.kind || 'assist').toUpperCase()
              const srcLabel = String(p.source || '') === 'citizen_app' ? 'Citizen Live' : 'Help SMS'
              popup
                .setLngLat(ev.lngLat)
                .setHTML(
                  `<strong>${escHtml(srcLabel)} · ${escHtml(kindText)}</strong><br/>Profile: ${escHtml(p.profile || 'std')}${p.note ? `<br/>${escHtml(p.note)}` : ''}<br/><span style="color:#4f6157;font-size:10px">${escHtml(p.sender_hash || '')}</span>`,
                )
                .addTo(map)
              return
            }
          }
          if (visRef.current.showMetro && map.getLayer('transit-metro-dots')) {
            const metroHits = map.queryRenderedFeatures(bbox, { layers: ['transit-metro-dots'] })
            if (metroHits.length > 0) {
              const p = metroHits[0].properties || {}
              const sid = String(p.id || '')
              const isBlocked = blockedStationsRef.current.includes(sid)
              const kindLabel = Number(p.underground) === 1 ? 'Underground Metro' : 'Surface Metro'
              const statusHtml = isBlocked
                ? '<span style="color:#BE123C;font-weight:700">Closed</span>'
                : '<span style="color:#047857;font-weight:600">Open</span>'
              map.getCanvas().style.cursor = 'pointer'
              popup
                .setLngLat(ev.lngLat)
                .setHTML(
                  `<strong>${escHtml(p.name)}</strong><br/>${kindLabel} · ${statusHtml}<br/><em style="color:#475569">Click to toggle station closure</em>`,
                )
                .addTo(map)
              return
            }
          }

          if (visRef.current.showCrowded && map.getLayer('crowded-corridors-line')) {
            const crowdedHits = map.queryRenderedFeatures(bbox, { layers: ['crowded-corridors-line'] })
            if (crowdedHits.length > 0) {
              const p = crowdedHits[0].properties || {}
              const flag = String(p.crowding || 'amber')
              const ratio = Number(p.ratio)
              const ratioText = Number.isFinite(ratio) ? `${ratio.toFixed(2)}×` : '—'
              const hw = Number(p.headway_min)
              const hwText = Number.isFinite(hw) && hw > 0 ? `${hw.toFixed(0)}m` : '—'
              const color = flag === 'red' ? '#E11D48' : '#D97706'
              map.getCanvas().style.cursor = ''
              popup
                .setLngLat(ev.lngLat)
                .setHTML(
                  `<strong>${escHtml(p.route_name)}</strong><br/><span style="color:${color};font-weight:700;text-transform:uppercase">${escHtml(flag)}</span> · ${ratioText} · hw ${hwText} (${escHtml(p.headway_source)})<br/><span style="color:#64748B">${escHtml(String(p.calibration_status || 'uncalibrated').toUpperCase())} · stress screening</span>`,
                )
                .addTo(map)
              return
            }
          }

          if (visRef.current.showBus && map.getLayer('transit-bus-line')) {
            const busLayers = ['transit-bus-line-blocked', 'transit-bus-line'].filter((id) =>
              Boolean(map.getLayer(id)),
            )
            const busHits = map.queryRenderedFeatures(bbox, { layers: busLayers })
            if (busHits.length > 0) {
              const p = busHits[0].properties || {}
              const pid = String(p.route_pattern_id || '')
              const isBlocked = blockedPatternsRef.current.includes(pid)
              const statusHtml = isBlocked
                ? '<span style="color:#BE123C;font-weight:700">Closed</span>'
                : '<span style="color:#0284C7;font-weight:600">Open</span>'
              map.getCanvas().style.cursor = 'pointer'
              popup
                .setLngLat(ev.lngLat)
                .setHTML(
                  `<strong>${escHtml(p.label)}</strong><br/>${fmtNum(Number(p.edge_count || 0))} segments · ${statusHtml}<br/><em style="color:#475569">Click to toggle bus route closure</em>`,
                )
                .addTo(map)
              return
            }
          }

          const hexHits = map.queryRenderedFeatures(ev.point, { layers: ['hex-fill', 'hex-cutoff-hatch'] })
          if (hexHits.length > 0) {
            const p = hexHits[0].properties || {}
            const hasEval = Number(p.has_eval) === 1
            const cutOff = Number(p.cut_off) === 1
            const timeS = Number(p.time_s)
            const statusHtml = hasEval
              ? cutOff
                ? '<br/><span style="color:#BE123C;font-weight:700">CUT OFF</span>'
                : `<br/>Time: ${timeS >= 0 ? fmtMin(timeS) : '—'}`
              : ''
            map.getCanvas().style.cursor = ''
            popup
              .setLngLat(ev.lngLat)
              .setHTML(`<strong>${escHtml(p.ward)}</strong><br/>Pop: ${fmtNum(Number(p.population || 0))}${statusHtml}`)
              .addTo(map)
            return
          }
        }

        if (modeRef.current === 'citizen' && map.getLayer('hex-cutoff-hatch')) {
          const redHits = map.queryRenderedFeatures(ev.point, { layers: ['hex-cutoff-hatch'] })
          if (redHits.length > 0) {
            const p = redHits[0].properties || {}
            map.getCanvas().style.cursor = markBlockModeRef.current ? 'pointer' : 'crosshair'
            popup
              .setLngLat(ev.lngLat)
              .setHTML(
                `<strong style="color:#97243e">Red Cut-Off Zone</strong><br/>${escHtml(p.ward || 'Flooded area')}<br/><span style="color:#4f6157;font-size:10px">Tap for safest exit route</span>`,
              )
              .addTo(map)
            return
          }
        }

        map.getCanvas().style.cursor =
          modeRef.current === 'citizen' ? (markBlockModeRef.current ? 'pointer' : 'crosshair') : ''
        popup.remove()
      })

      map.on('mouseleave', () => {
        popup.remove()
      })
    })

    mapRef.current = map
    const el = containerRef.current
    const ro =
      typeof ResizeObserver === 'function' && el
        ? new ResizeObserver(() => {
            map.resize()
          })
        : null
    if (ro && el) ro.observe(el)
    return () => {
      ro?.disconnect()
      styleReadyRef.current = false
      popup.remove()
      popupRef.current = null
      map.remove()
      mapRef.current = null
    }
    // Only recreate map when switching city
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base.city.id])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const src = map.getSource('wards') as maplibregl.GeoJSONSource | undefined
    src?.setData((basemap?.wards as GeoJSON.FeatureCollection | undefined) ?? EMPTY_FC)
  }, [basemap])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const hexSrc = map.getSource('hexes') as maplibregl.GeoJSONSource | undefined
    hexSrc?.setData(makeHexFeatureCollection(base, hexStatuses, cutOffHexIds))
  }, [base, hexStatuses, cutOffHexIds])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const brSrc = map.getSource('bridges') as maplibregl.GeoJSONSource | undefined
    const brPtSrc = map.getSource('bridge-points') as maplibregl.GeoJSONSource | undefined
    brSrc?.setData(makeBridgeFeatureCollection(base, closedBridgeIds, localBlockedIds, mode === 'citizen'))
    brPtSrc?.setData(makeBridgePoints(base, closedBridgeIds, localBlockedIds, mode === 'citizen'))
  }, [base, closedBridgeIds, localBlockedIds, mode])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const fSrc = map.getSource('facilities') as maplibregl.GeoJSONSource | undefined
    fSrc?.setData(
      makeFacilityPoints(
        base,
        selectedFacilityType,
        mode,
        unreachableFacilityIds,
        citizenWellLit,
        citizenStepFree,
      ),
    )
  }, [base, selectedFacilityType, mode, unreachableFacilityIds, citizenWellLit, citizenStepFree])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const srSrc = map.getSource('shuttle-routes') as maplibregl.GeoJSONSource | undefined
    const seSrc = map.getSource('shuttle-route-ends') as maplibregl.GeoJSONSource | undefined
    const sSrc = map.getSource('shuttles') as maplibregl.GeoJSONSource | undefined
    srSrc?.setData(makeShuttleRoutes(shuttles))
    seSrc?.setData(makeShuttleRouteEnds(shuttles))
    sSrc?.setData(makeShuttlePoints(shuttles))
  }, [shuttles])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const ccSrc = map.getSource('crowded-corridors') as maplibregl.GeoJSONSource | undefined
    ccSrc?.setData(makeCrowdedCorridors(crowdedCorridors))
  }, [crowdedCorridors])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const stSrc = map.getSource('short-turn-detours') as maplibregl.GeoJSONSource | undefined
    stSrc?.setData(makeShortTurnDetours(shortTurnDetours))
  }, [shortTurnDetours])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const busSrc = map.getSource('transit-bus-patterns') as maplibregl.GeoJSONSource | undefined
    busSrc?.setData(makeTransitBusPatterns(transit, blockedRoutePatternIds))
  }, [transit, blockedRoutePatternIds])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const metroSrc = map.getSource('transit-metro-stations') as maplibregl.GeoJSONSource | undefined
    metroSrc?.setData(makeTransitMetroStations(transit, blockedStationIds))
  }, [transit, blockedStationIds])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const crSrc = map.getSource('citizen-route') as maplibregl.GeoJSONSource | undefined
    const clSrc = map.getSource('citizen-route-legs') as maplibregl.GeoJSONSource | undefined
    const ctSrc = map.getSource('citizen-transfers') as maplibregl.GeoJSONSource | undefined
    const cmSrc = map.getSource('citizen-markers') as maplibregl.GeoJSONSource | undefined
    const customActive = Boolean(customRoute) || Boolean(customFrom) || Boolean(customTo)
    const showOffline = mode === 'citizen' && !customActive
    const activeRoute = showOffline ? citizenRoute : null
    crSrc?.setData(makeCitizenRouteLines(activeRoute))
    clSrc?.setData(makeCitizenRouteLegs(activeRoute))
    ctSrc?.setData(makeCitizenTransfers(activeRoute))
    cmSrc?.setData(
      makeCitizenMarkers(
        showOffline ? citizenOrigin : null,
        citizenOriginSource,
        activeRoute,
      ),
    )
  }, [mode, citizenOrigin, citizenOriginSource, citizenRoute, customFrom, customTo, customRoute])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const crSrc = map.getSource('custom-route') as maplibregl.GeoJSONSource | undefined
    const sfSrc = map.getSource('custom-shortfall') as maplibregl.GeoJSONSource | undefined
    const cmSrc = map.getSource('custom-markers') as maplibregl.GeoJSONSource | undefined
    const isCitizen = mode === 'citizen'
    crSrc?.setData(makeCustomRouteLines(isCitizen ? customRoute : null))
    sfSrc?.setData(
      makeCustomShortfallLines(isCitizen ? customRoute : null, isCitizen ? customTo : null),
    )
    cmSrc?.setData(makeCustomMarkers(isCitizen ? customFrom : null, isCitizen ? customTo : null))
  }, [mode, customFrom, customTo, customRoute])

  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    if (mode === 'citizen' && mapTapTarget !== null) {
      map.getCanvas().style.cursor = 'crosshair'
    } else if (map.getCanvas().style.cursor === 'crosshair') {
      map.getCanvas().style.cursor = ''
    }
  }, [mode, mapTapTarget])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current || mode !== 'citizen') return
    if (!customRoute || customRoute.status === 'confirm_red_zone') {
      lastFittedKeyRef.current = ''
      return
    }
    const fitKey = `${customFrom?.lon ?? ''},${customFrom?.lat ?? ''}->${customTo?.lon ?? ''},${customTo?.lat ?? ''}:${customRoute.status}:${customRoute.path?.length ?? 0}`
    if (lastFittedKeyRef.current === fitKey) return
    lastFittedKeyRef.current = fitKey
    const pts: [number, number][] = []
    if (customFrom && hasValidCoords(customFrom.lon, customFrom.lat)) {
      pts.push([customFrom.lon, customFrom.lat])
    }
    if (Array.isArray(customRoute.path)) {
      for (const p of customRoute.path) {
        if (Array.isArray(p) && p.length >= 2 && hasValidCoords(p[0], p[1])) {
          pts.push([p[0], p[1]])
        }
      }
    }
    if (
      customRoute.closest_reachable_point &&
      customRoute.closest_reachable_point.length >= 2 &&
      hasValidCoords(customRoute.closest_reachable_point[0], customRoute.closest_reachable_point[1])
    ) {
      pts.push([customRoute.closest_reachable_point[0], customRoute.closest_reachable_point[1]])
    }
    if (customTo && hasValidCoords(customTo.lon, customTo.lat)) {
      pts.push([customTo.lon, customTo.lat])
    }
    if (pts.length < 2) return
    let minLon = Infinity
    let minLat = Infinity
    let maxLon = -Infinity
    let maxLat = -Infinity
    for (const [lon, lat] of pts) {
      if (lon < minLon) minLon = lon
      if (lat < minLat) minLat = lat
      if (lon > maxLon) maxLon = lon
      if (lat > maxLat) maxLat = lat
    }
    if (minLon === maxLon && minLat === maxLat) {
      map.easeTo({ center: [minLon, minLat], zoom: Math.min(15, Math.max(map.getZoom(), 14)), duration: 450 })
    } else {
      map.fitBounds(
        [
          [minLon, minLat],
          [maxLon, maxLat],
        ],
        { padding: 56, maxZoom: 15, duration: 450 },
      )
    }
    // Only auto-fit when a new custom route result arrives
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [customRoute, mode])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const smsSrc = map.getSource('sms-reports') as maplibregl.GeoJSONSource | undefined
    const features =
      mode === 'admin'
        ? smsReports
            .filter((r) => r.status === 'open' && hasValidCoords(r.lon, r.lat))
            .map((r) => ({
              type: 'Feature' as const,
              geometry: { type: 'Point' as const, coordinates: [r.lon, r.lat] },
              properties: {
                id: r.id,
                kind: r.kind,
                source: r.source ?? 'httpsms',
                profile: r.profile,
                note: r.note ?? '',
                sender_hash: r.sender_hash,
              },
            }))
        : []
    smsSrc?.setData({ type: 'FeatureCollection', features })
  }, [mode, smsReports])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    applyLayerVisibility(map, layers, showCrowded, showDetours, showMetro, showBus, mode === 'admin')
  }, [layers, showCrowded, showDetours, showMetro, showBus, mode])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !focusTarget || !hasValidCoords(focusTarget.lon, focusTarget.lat)) return
    map.easeTo({
      center: [focusTarget.lon, focusTarget.lat],
      zoom: Math.max(map.getZoom(), focusTarget.zoom ?? 14),
      duration: 450,
    })
  }, [focusTarget])

  const toggleLayer = (key: keyof LayerVisibility) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }))
  }

  const flagBannerLabel =
    markReportMode === 'crowded'
      ? 'Crowded'
      : markReportMode === 'dark'
        ? 'Dark / Unsafe'
        : 'Blocked'

  return (
    <div
      className={`relative h-full w-full min-h-[260px] bg-[#eeeade] overflow-hidden rounded-lg border border-[#bcbfb0] ${
        mode === 'citizen' ? 'citizen-map' : ''
      }`}
    >
      <div ref={containerRef} className="h-full w-full" />

      {/* Top Overlay Row: Editorial Atlas Badge (left) + Advisory / Scenario Trigger (right) */}
      <div className="pointer-events-none absolute inset-x-2 top-2 sm:inset-x-3 sm:top-3 z-10 flex items-start justify-between gap-1.5 sm:gap-2 pr-[38px] sm:pr-[40px]">
        <div className="rounded-md border border-line bg-paper/95 px-2 py-1 shadow-[2px_2px_0_rgba(24,46,38,0.12)] sm:shadow-[3px_3px_0_rgba(24,46,38,0.12)] backdrop-blur-xs sm:px-3 sm:py-2">
          <div className="flex items-center gap-1 text-[9.5px] sm:text-[10.5px] font-bold leading-tight text-teal">
            <CivicIcon name={mode === 'admin' ? 'map' : 'alert'} size={12} />
            <span>{mode === 'admin' ? 'Impact map' : 'Survival map'}</span>
          </div>
          <p className="mt-0.5 text-[18px] sm:text-[26px] leading-none font-black tracking-[-.06em] text-ink">
            {base.city.name}
            <span className="text-teal">.</span>
          </p>
          <p className="mt-0.5 hidden min-[400px]:block text-[9.5px] sm:text-[10px] font-semibold text-muted">
            {mode === 'admin' ? 'Live & saved runs' : 'Flood & route layer'}
          </p>
        </div>

        {onOpenAdvisory && advisoryLabel && (
          <button
            type="button"
            onClick={onOpenAdvisory}
            className={`pointer-events-auto inline-flex min-h-8 sm:min-h-9 items-center gap-1 sm:gap-1.5 rounded-md border-2 px-2 sm:px-2.5 text-left text-[10.5px] sm:text-[11.5px] font-black shadow-[2px_2px_0_rgba(24,46,38,0.2)] sm:shadow-[3px_3px_0_rgba(24,46,38,0.2)] transition cursor-pointer ${
              hasAdvisoryAlert && mode === 'citizen'
                ? 'border-[#6e172c] bg-hazard text-paper hover:bg-[#821e35]'
                : mode === 'admin'
                  ? 'border-[#9c884e] bg-signal text-forest hover:bg-[#fceda4]'
                  : 'border-line bg-paper/95 text-teal hover:bg-mint'
            }`}
          >
            <CivicIcon
              name={hasAdvisoryAlert || mode === 'admin' ? 'alert' : 'check'}
              size={14}
              className={hasAdvisoryAlert && mode === 'citizen' ? 'text-signal' : ''}
            />
            <span className="max-w-[140px] min-[420px]:max-w-[185px] sm:max-w-[240px] truncate">
              {advisoryLabel}
            </span>
            <CivicIcon name="right" size={13} className="hidden sm:block" />
          </button>
        )}
      </div>

      {/* Right Rail: Fit City + Collapsible Layers Popover (under MapLibre zoom controls) */}
      <div className="absolute top-[74px] right-[10px] z-10 flex flex-col items-end gap-1.5">
        <button
          type="button"
          onClick={fitCity}
          title="Fit city"
          aria-label="Fit city"
          className="flex h-[29px] w-[29px] items-center justify-center rounded-[6px] border border-line bg-paper text-ink shadow-[2px_2px_0_rgba(24,46,38,0.12)] hover:bg-mint cursor-pointer"
        >
          <CivicIcon name="gps" size={14} strokeWidth={2.1} />
        </button>

        <div className="relative">
          <button
            type="button"
            onClick={() => setLayerMenuOpen((v) => !v)}
            aria-expanded={layerMenuOpen}
            aria-label="Map layers"
            title="Map layers"
            className={`flex h-[29px] w-[29px] items-center justify-center rounded-[6px] border shadow-[2px_2px_0_rgba(24,46,38,0.12)] cursor-pointer ${
              layerMenuOpen
                ? 'border-forest bg-forest text-signal'
                : 'border-line bg-paper text-ink hover:bg-mint'
            }`}
          >
            <CivicIcon name="layers" size={14} strokeWidth={2} />
          </button>

          {layerMenuOpen && (
            <div
              role="group"
              aria-label="Map layers"
              className="absolute top-0 right-[36px] w-40 rounded-lg border border-line bg-paper p-2 shadow-[4px_4px_0_rgba(24,46,38,0.15)]"
            >
              <p className="px-1.5 pb-1 text-[10.5px] font-extrabold uppercase tracking-wider text-muted">
                Map layers
              </p>
              {(
                [
                  ['streets', 'Streets'],
                  ['wards', 'Wards'],
                  ['hexes', 'Zones'],
                  ['facilities', 'Places'],
                ] as [keyof LayerVisibility, string][]
              ).map(([key, label]) => (
                <label
                  key={key}
                  className="flex items-center gap-2 rounded px-1.5 py-1 text-[11.5px] font-semibold text-ink hover:bg-mint/50 cursor-pointer"
                >
                  <input
                    type="checkbox"
                    checked={layers[key]}
                    onChange={() => toggleLayer(key)}
                    className="h-3.5 w-3.5 accent-[#195842]"
                  />
                  <span>{label}</span>
                </label>
              ))}
              {mode === 'admin' && (
                <div className="mt-1 border-t border-line pt-1">
                  <label className="flex items-center gap-2 rounded px-1.5 py-1 text-[11.5px] font-semibold text-ink hover:bg-mint/50 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={showCrowded}
                      onChange={() => setShowCrowded((v) => !v)}
                      className="h-3.5 w-3.5 accent-[#a05414]"
                    />
                    <span>Crowded</span>
                  </label>
                  <label className="flex items-center gap-2 rounded px-1.5 py-1 text-[11.5px] font-semibold text-ink hover:bg-mint/50 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={showDetours}
                      onChange={() => setShowDetours((v) => !v)}
                      className="h-3.5 w-3.5 accent-[#0670a1]"
                    />
                    <span>Detours</span>
                  </label>
                  <label className="flex items-center gap-2 rounded px-1.5 py-1 text-[11.5px] font-semibold text-ink hover:bg-mint/50 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={showMetro}
                      onChange={() => setShowMetro((v) => !v)}
                      className="h-3.5 w-3.5 accent-[#182e26]"
                    />
                    <span>Metro</span>
                  </label>
                  <label className="flex items-center gap-2 rounded px-1.5 py-1 text-[11.5px] font-semibold text-ink hover:bg-mint/50 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={showBus}
                      onChange={() => setShowBus((v) => !v)}
                      className="h-3.5 w-3.5 accent-[#195842]"
                    />
                    <span>Bus</span>
                  </label>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Active map-tap picker banner for custom From / To */}
      {mode === 'citizen' && mapTapTarget !== null && (
        <div
          role="status"
          aria-live="polite"
          className="absolute top-[74px] left-3 z-20 flex items-center gap-2 rounded-md border border-forest bg-forest px-3 py-1.5 text-[11.5px] font-bold text-paper shadow-[3px_3px_0_rgba(24,46,38,0.2)]"
        >
          <CivicIcon name="pin" size={14} className="text-signal" />
          <span>
            Tap map to set {mapTapTarget === 'from' ? tr(lang, 'routeFromLabel') : tr(lang, 'routeToLabel')}
          </span>
          {onCancelMapTap && (
            <button
              type="button"
              aria-label="Cancel map pin selection"
              onClick={onCancelMapTap}
              className="ml-1 flex h-6 w-6 items-center justify-center rounded hover:bg-teal cursor-pointer"
            >
              <CivicIcon name="close" size={14} />
            </button>
          )}
        </div>
      )}

      {/* Active offline road-flag banner */}
      {mode === 'citizen' && markBlockMode && mapTapTarget === null && (
        <div className="absolute top-[74px] left-3 z-20 flex items-center gap-2 rounded-md border border-forest bg-teal px-3 py-1.5 text-[11.5px] font-bold text-paper shadow-[3px_3px_0_rgba(24,46,38,0.2)]">
          <CivicIcon name="flag" size={14} className="text-signal" />
          <span>Tap a crossing to flag: {flagBannerLabel}</span>
          {onCancelFlag && (
            <button
              type="button"
              aria-label="Cancel flag placement"
              onClick={onCancelFlag}
              className="ml-1 flex h-6 w-6 items-center justify-center rounded hover:bg-forest cursor-pointer"
            >
              <CivicIcon name="close" size={14} />
            </button>
          )}
        </div>
      )}

      {/* Toast notification */}
      {toast && (
        <div
          role="status"
          aria-live="polite"
          className={`absolute bottom-[56px] left-1/2 -translate-x-1/2 z-20 flex max-w-[min(440px,88%)] items-center gap-2 rounded-lg border-2 px-3.5 py-2 text-[11.5px] font-bold shadow-[3px_3px_0_rgba(24,46,38,0.2)] ${
            toast.kind === 'error'
              ? 'border-[#6e172c] bg-hazard text-paper'
              : toast.kind === 'ok'
                ? 'border-[#bdd9ce] bg-paper text-teal'
                : 'border-line bg-paper text-ink'
          }`}
        >
          <CivicIcon
            name={toast.kind === 'error' ? 'alert' : toast.kind === 'ok' ? 'check' : 'info'}
            size={15}
            className={toast.kind === 'error' ? 'text-signal shrink-0' : 'shrink-0'}
          />
          <span>{toast.msg}</span>
        </div>
      )}

      {/* Bottom Bar: Collapsible Legend on Mobile, Full Paper Legend on sm+, + Citizen Report Button */}
      <div className="pointer-events-none absolute inset-x-2 bottom-2 sm:inset-x-3 sm:bottom-3 z-10 flex flex-wrap items-end justify-between gap-1.5 sm:gap-2">
        <div className="pointer-events-auto flex flex-col items-start gap-1 max-w-full sm:max-w-[calc(100%-150px)]">
          <button
            type="button"
            aria-expanded={mobileLegendOpen}
            onClick={() => setMobileLegendOpen((v) => !v)}
            className="sm:hidden inline-flex min-h-8 items-center gap-1.5 rounded-md border border-line bg-paper/95 px-2.5 text-[11px] font-bold text-ink shadow-[2px_2px_0_rgba(24,46,38,0.12)] cursor-pointer"
          >
            <CivicIcon name="info" size={13} className="text-teal" />
            <span>Legend</span>
            <CivicIcon name={mobileLegendOpen ? 'down' : 'right'} size={12} className="text-muted" />
          </button>

          <div
            className={`${
              mobileLegendOpen ? 'flex' : 'hidden'
            } sm:flex max-w-[min(calc(100vw-44px),560px)] sm:max-w-full flex-wrap items-center gap-x-2.5 gap-y-1 rounded-md border border-line bg-paper/95 px-2.5 py-1.5 text-[10px] sm:text-[10.5px] font-bold text-muted shadow-[2px_2px_0_rgba(24,46,38,0.1)] backdrop-blur-xs`}
          >
          {mode === 'admin' ? (
            <>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="hatch-swatch" /> Cut-off hex
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-1 w-3.5 rounded bg-[#0670a1]" /> River
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-2 w-2 rounded-full bg-[#195842]" /> Open
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-2 w-2 rounded-full bg-[#97243e]" /> Closed
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-2 w-2 rounded-full bg-[#5145ba]" /> Underpass
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-[3px] w-3.5 rounded bg-[#059669]" /> Shuttle
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-[3px] w-3 rounded bg-[#d97706]" />
                <span className="inline-block h-[3px] w-2 rounded bg-[#97243e] -ml-1" /> Crowded
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block w-3.5 border-t-2 border-dashed border-[#195842]" /> Detour
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-2 w-2 rounded-full bg-[#182e26]" /> Metro
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-[2px] w-3.5 rounded bg-[#0670a1]/65" /> Bus
              </span>
              {smsReports.some((r) => r.status === 'open') && (
                <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                  <span className="inline-block h-2.5 w-2.5 rounded-full border-2 border-[#f9e276] bg-[#97243e]" /> Help SMS
                </span>
              )}
            </>
          ) : (
            <>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block w-4 border-t-[3px] border-dotted border-[#263e36]" /> Walk
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-[3px] w-4 rounded bg-[#195842]" /> Bus
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-[3px] w-4 rounded bg-[#5145ba]" /> Metro
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-[3px] w-4 rounded bg-[#0670a1]" /> Car
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-2.5 w-2.5 rounded-full border-2 border-[#195842] bg-[#f9e276]" /> Transfer
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-2 w-2 rounded-full bg-[#0284C7]" /> {tr(lang, 'hospital')}
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-2 w-2 rounded-full bg-[#195842]" /> {tr(lang, 'school')}
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-2 w-2 rounded-full bg-[#d97706]" /> {tr(lang, 'market')}
              </span>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block h-2 w-2 rounded-full bg-[#059669]" /> {tr(lang, 'shelter')}
              </span>
              {cutOffHexIds.length > 0 && (
                <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-hazard">
                  <span className="hatch-swatch" /> Red zone ({cutOffHexIds.length})
                </span>
              )}
              {(customFrom || customTo || customRoute) && (
                <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-forest">
                  <span className="inline-block h-[4px] w-4 rounded bg-[#195842]" /> Custom
                </span>
              )}
              {customRoute?.status === 'partial' && (
                <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-hazard">
                  <span className="inline-block w-4 border-t-[3px] border-dashed border-[#97243e]" /> Cut-off gap
                </span>
              )}
            </>
          )}
          </div>
        </div>

        {mode === 'citizen' && onOpenFlag && (
          <button
            type="button"
            onClick={onOpenFlag}
            className="pointer-events-auto inline-flex min-h-8 sm:min-h-9 items-center gap-1.5 rounded-md border border-line bg-paper/95 px-2.5 sm:px-3 text-[11px] sm:text-[12px] font-bold text-ink shadow-[2px_2px_0_rgba(24,46,38,0.12)] hover:bg-mint transition cursor-pointer"
          >
            <CivicIcon name="flag" size={14} />
            <span>
              Report hazard{localFlagCount > 0 ? ` (${localFlagCount})` : ''}
            </span>
          </button>
        )}
      </div>
    </div>
  )
}
