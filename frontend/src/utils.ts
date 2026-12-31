import type { CrowdingLevel, TagCoverage } from './types'
import { type Language, tr } from './i18n'

export function fmtNum(n: number | null | undefined): string {
  return Number(n || 0).toLocaleString('en-IN', { maximumFractionDigits: 0 })
}

/** Format seconds as signed min (or signed s when |s| < 60). Preserves `-` sign. */
export function fmtMin(s: number | null | undefined): string {
  if (s === null || s === undefined || Number.isNaN(Number(s))) return '—'
  const raw = Number(s)
  if (!Number.isFinite(raw)) return '—'
  const v = Object.is(raw, -0) ? 0 : raw
  if (Math.abs(v) > 0 && Math.abs(v) < 60) {
    return `${v.toFixed(1)} s`
  }
  const mins = v / 60
  const normalized = Math.abs(mins) < 0.05 ? 0 : mins
  return `${normalized.toFixed(1)} min`
}

export function fmtPctFrac(v: number | undefined | null): string | null {
  if (v === undefined || v === null) return null
  const n = Number(v)
  if (!Number.isFinite(n)) return null
  const pct = n <= 1 ? n * 100 : n
  if (pct === 0) return '0%'
  if (pct < 0.1) return `${pct.toFixed(2)}%`
  if (pct < 10) return `${pct.toFixed(1)}%`
  return `${Math.round(pct)}%`
}

export function fmtPctShare(frac: number | null | undefined): string {
  if (frac === null || frac === undefined) return '—'
  const n = Number(frac)
  if (!Number.isFinite(n)) return '—'
  return `${Math.round(n * 100)}%`
}

export function getRouteTimeS(
  route: { timeS?: number | null; time_s?: number | null } | null | undefined,
): number | null {
  if (!route) return null
  if (typeof route.timeS === 'number' && Number.isFinite(route.timeS)) return route.timeS
  if (typeof route.time_s === 'number' && Number.isFinite(route.time_s)) return route.time_s
  return null
}

export function shortDischarge(v: number): string {
  return v === 0 ? 'Dry' : `${Math.round(v / 1000)}k`
}

export function shortLocality(s: string | undefined | null): string {
  const clean = String(s || '')
    .trim()
    .replace(/\s+and\s+.*/i, '')
    .replace(/\s*[-–/].*/, '')
    .trim()
  const parts = clean.split(/\s+/).filter(Boolean)
  const two = parts.slice(0, 2).join(' ')
  return two.replace(/\s+(and|of|&)$/i, '').trim()
}

export function crowdLabel(level: CrowdingLevel | string | null | undefined, lang: Language = 'en'): string {
  if (level === 'red') return tr(lang, 'crowdCrowded')
  if (level === 'amber') return tr(lang, 'crowdBusy')
  if (level === 'green') return tr(lang, 'crowdOpen')
  const raw = String(level ?? '').trim()
  return raw || '—'
}

export function hasValidCoords(lon?: number | null, lat?: number | null): boolean {
  return (
    typeof lon === 'number' &&
    typeof lat === 'number' &&
    Number.isFinite(lon) &&
    Number.isFinite(lat) &&
    (lon !== 0 || lat !== 0)
  )
}

/** Clean schedule label while always preserving explicit "Saved, not live" wording. */
export function cleanScheduleLabel(raw: string | undefined | null, fallback: string): string {
  const fb = /saved.*not live/i.test(fallback) ? fallback : 'Saved, not live (static)'
  if (!raw) return fb
  const cleaned = String(raw).replace(/\(GTFS\)/gi, '').trim()
  if (!cleaned) return fb
  if (/saved,?\s*not live/i.test(cleaned)) return cleaned
  if (/not live/i.test(cleaned)) return `Saved, not live · ${cleaned}`
  return `${cleaned} · Saved, not live (static)`
}

export function formatTagCoverage(tc?: TagCoverage): string | null {
  const tf = tc?.tag_fraction
  if (!tf || typeof tf !== 'object') return null
  const parts: string[] = []
  const lit = fmtPctFrac(tf.lit)
  const wc = fmtPctFrac(tf.wheelchair)
  const sf = fmtPctFrac(tf.surface)
  const inc = fmtPctFrac(tf.incline)
  if (lit !== null) parts.push(`lit: ${lit}`)
  if (wc !== null) parts.push(`wheelchair: ${wc}`)
  if (sf !== null) parts.push(`surface: ${sf}`)
  if (inc !== null) parts.push(`incline: ${inc}`)
  return parts.length > 0 ? parts.join(' · ') : null
}

export function extractWayIds(ids?: string[]): number[] {
  const out: number[] = []
  for (const id of ids || []) {
    const str = String(id)
    if (str.startsWith('way:')) {
      const n = Number(str.slice(4))
      if (Number.isFinite(n) && n > 0) out.push(n)
    }
  }
  return out
}

export function extractEdgeIds(ids?: string[]): number[] {
  const out: number[] = []
  for (const id of ids || []) {
    const str = String(id)
    if (str.startsWith('edge:')) {
      const n = Number(str.slice(5))
      if (Number.isFinite(n) && n >= 0) out.push(Math.trunc(n))
    }
  }
  return out
}

export function extractPatternIds(ids?: string[]): number[] {
  const out: number[] = []
  for (const id of ids || []) {
    const str = String(id).replace(/^pattern:/i, '').trim()
    if (!str) continue
    const n = Number(str)
    if (Number.isFinite(n) && n >= 0) out.push(Math.trunc(n))
  }
  return out
}

/** Ray-casting point-in-polygon test for [lon, lat] inside a closed GeoJSON ring. */
export function isPointInPolygon(point: [number, number], ring: [number, number][]): boolean {
  if (!Array.isArray(point) || point.length < 2 || !Array.isArray(ring) || ring.length < 3) return false
  const [x, y] = point
  if (!Number.isFinite(x) || !Number.isFinite(y)) return false
  let inside = false
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const pi = ring[i]
    const pj = ring[j]
    if (!Array.isArray(pi) || !Array.isArray(pj) || pi.length < 2 || pj.length < 2) continue
    const xi = pi[0]
    const yi = pi[1]
    const xj = pj[0]
    const yj = pj[1]
    if (!Number.isFinite(xi) || !Number.isFinite(yi) || !Number.isFinite(xj) || !Number.isFinite(yj)) continue
    const intersects = yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi || 1e-12) + xi
    if (intersects) inside = !inside
  }
  return inside
}

export function localBlocksKey(cityId: string): string {
  return `anvexa_local_blocks_${cityId}`
}

export function loadLocalBlocks(cityId: string): string[] {
  try {
    const raw = window.localStorage.getItem(localBlocksKey(cityId))
    const arr: unknown = raw ? JSON.parse(raw) : []
    return Array.isArray(arr) ? arr.map(String) : []
  } catch {
    return []
  }
}

export function saveLocalBlocks(cityId: string, ids: string[]): void {
  try {
    window.localStorage.setItem(localBlocksKey(cityId), JSON.stringify(ids))
  } catch {
    // ignore storage quota errors
  }
}
