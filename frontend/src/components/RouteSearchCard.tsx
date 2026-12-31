import { useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { searchCityPlaces } from '../api'
import { type Language, tr } from '../i18n'
import type { PlaceKind, PlaceSearchResult } from '../types'
import { CivicIcon } from './RiderIcons'

export interface SelectedPlace {
  name: string
  subtitle?: string
  lat: number
  lon: number
  source: 'gps' | 'tap' | 'local' | 'osm'
  in_red_zone?: boolean
  is_closed_or_flooded?: boolean
  status_reason?: string | null
  ward?: string | null
}

export interface RouteSearchCardProps {
  cityId: string
  isOnline: boolean
  lang: Language
  fromPlace: SelectedPlace | null
  toPlace: SelectedPlace | null
  tapTarget: null | 'from' | 'to'
  gpsBusy: boolean
  routeBusy?: boolean
  onSelectFrom: (place: SelectedPlace | null) => void
  onSelectTo: (place: SelectedPlace | null) => void
  onUseGpsFrom: () => void
  onSwap: () => void
  onSetTapTarget: (target: null | 'from' | 'to') => void
  onClear: () => void
}

const KNOWN_FACILITY_SUBTITLES = new Set(['Hospital', 'School', 'Market', 'Shelter'])

function formatKindLabel(kind: PlaceKind, subtitle: string, lang: Language): string {
  switch (kind) {
    case 'facility':
      return KNOWN_FACILITY_SUBTITLES.has(subtitle) ? subtitle : tr(lang, 'placeKindFacility')
    case 'bridge':
      return tr(lang, 'placeKindBridge')
    case 'metro':
      return tr(lang, 'placeKindMetro')
    case 'ward':
      return tr(lang, 'placeKindWard')
    case 'place':
    default:
      return tr(lang, 'placeKindPlace')
  }
}

function toSelectedPlace(item: PlaceSearchResult): SelectedPlace {
  return {
    name: item.name,
    subtitle: item.subtitle,
    lat: item.lat,
    lon: item.lon,
    source: item.source,
    in_red_zone: item.in_red_zone,
    is_closed_or_flooded: item.is_closed_or_flooded,
    status_reason: item.status_reason,
    ward: item.ward,
  }
}

interface PlaceAutocompleteFieldProps {
  label: string
  placeholder: string
  cityId: string
  isOnline: boolean
  lang: Language
  value: SelectedPlace | null
  disabled: boolean
  onSelect: (place: SelectedPlace | null) => void
  trailingAction?: ReactNode
}

function PlaceAutocompleteField({
  label,
  placeholder,
  cityId,
  isOnline,
  lang,
  value,
  disabled,
  onSelect,
  trailingAction,
}: PlaceAutocompleteFieldProps) {
  const inputId = useId()
  const listboxId = useId()
  const containerRef = useRef<HTMLDivElement>(null)
  const lastPropValueRef = useRef<SelectedPlace | null>(value)

  const [query, setQuery] = useState<string>(value?.name ?? '')
  const [shouldSearch, setShouldSearch] = useState(false)
  const [dropdownOpen, setDropdownOpen] = useState(false)
  const [loading, setLoading] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [results, setResults] = useState<PlaceSearchResult[]>([])
  const [activeIndex, setActiveIndex] = useState<number>(-1)

  useEffect(() => {
    setQuery(value?.name ?? '')
    setShouldSearch(false)
    setDropdownOpen(false)
    setResults([])
    setActiveIndex(-1)
    setErrorMsg(null)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cityId])

  useEffect(() => {
    if (value !== lastPropValueRef.current) {
      lastPropValueRef.current = value
      setQuery(value?.name ?? '')
      setShouldSearch(false)
      setDropdownOpen(false)
      setResults([])
      setActiveIndex(-1)
      setErrorMsg(null)
    }
  }, [value])

  useEffect(() => {
    const trimmed = query.trim()
    if (!isOnline || disabled || !shouldSearch || trimmed.length < 2) {
      setLoading(false)
      if (!shouldSearch || trimmed.length < 2 || !isOnline) {
        setResults([])
        setErrorMsg(null)
      }
      return
    }

    const controller = new AbortController()
    setLoading(true)
    setErrorMsg(null)

    const timer = window.setTimeout(() => {
      searchCityPlaces(cityId, trimmed, 8, controller.signal)
        .then((res) => {
          if (controller.signal.aborted) return
          const items = res.results ?? []
          setResults(items)
          setActiveIndex(items.length > 0 ? 0 : -1)
          setDropdownOpen(true)
          setLoading(false)
        })
        .catch((err: unknown) => {
          if (controller.signal.aborted) return
          if (err instanceof DOMException && err.name === 'AbortError') return
          setResults([])
          setActiveIndex(-1)
          setErrorMsg(tr(lang, 'routeSearchFailed'))
          setDropdownOpen(true)
          setLoading(false)
        })
    }, 300)

    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [cityId, disabled, isOnline, lang, query, shouldSearch])

  useEffect(() => {
    function handleDocMouseDown(e: MouseEvent) {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setDropdownOpen(false)
      }
    }
    document.addEventListener('mousedown', handleDocMouseDown)
    return () => document.removeEventListener('mousedown', handleDocMouseDown)
  }, [])

  function handleSelectResult(item: PlaceSearchResult) {
    const next = toSelectedPlace(item)
    lastPropValueRef.current = next
    setQuery(next.name)
    setShouldSearch(false)
    setDropdownOpen(false)
    setResults([])
    setActiveIndex(-1)
    setErrorMsg(null)
    onSelect(next)
  }

  function handleInputChange(nextText: string) {
    setQuery(nextText)
    setShouldSearch(true)
    setDropdownOpen(nextText.trim().length >= 2)
    if (value !== null) {
      lastPropValueRef.current = null
      onSelect(null)
    }
  }

  function handleKeyDown(e: KeyboardEvent<HTMLInputElement>) {
    if (!dropdownOpen && (e.key === 'ArrowDown' || e.key === 'ArrowUp') && results.length > 0) {
      e.preventDefault()
      setDropdownOpen(true)
      setActiveIndex(e.key === 'ArrowDown' ? 0 : results.length - 1)
      return
    }
    if (!dropdownOpen) return

    if (e.key === 'ArrowDown') {
      e.preventDefault()
      if (results.length > 0) {
        setActiveIndex((prev) => (prev + 1) % results.length)
      }
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      if (results.length > 0) {
        setActiveIndex((prev) => (prev <= 0 ? results.length - 1 : prev - 1))
      }
    } else if (e.key === 'Enter') {
      if (activeIndex >= 0 && activeIndex < results.length) {
        e.preventDefault()
        handleSelectResult(results[activeIndex])
      }
    } else if (e.key === 'Escape') {
      e.preventDefault()
      setDropdownOpen(false)
      setActiveIndex(-1)
    }
  }

  const showList = dropdownOpen && isOnline && !disabled && query.trim().length >= 2
  const activeOptionId =
    showList && activeIndex >= 0 && activeIndex < results.length
      ? `${listboxId}-opt-${activeIndex}`
      : undefined

  return (
    <div ref={containerRef} className="relative">
      <div className="flex items-center justify-between gap-2 mb-1">
        <label htmlFor={inputId} className="text-[11px] font-extrabold uppercase tracking-wide text-muted">
          {label}
        </label>
        {value && (
          <div className="flex flex-wrap items-center gap-1">
            <span className="rounded bg-surface px-1.5 py-0.5 text-[10px] font-bold text-muted border border-line">
              {value.source === 'gps'
                ? tr(lang, 'routeGpsShort')
                : value.source === 'tap'
                  ? tr(lang, 'routeSourceTap')
                  : value.source === 'osm'
                    ? tr(lang, 'routeSourceOsm')
                    : tr(lang, 'routeSourceLocal')}
            </span>
            {value.in_red_zone && (
              <span className="rounded bg-hazard px-1.5 py-0.5 text-[10px] font-extrabold uppercase text-paper">
                {tr(lang, 'routeRedZoneBadge')}
              </span>
            )}
            {value.is_closed_or_flooded && (
              <span className="rounded bg-hazard px-1.5 py-0.5 text-[10px] font-extrabold uppercase text-signal">
                {tr(lang, 'routeClosedFloodedBadge')}
              </span>
            )}
          </div>
        )}
      </div>

      <div className="flex items-center gap-1.5">
        <div className="relative flex-1 min-w-0">
          <input
            id={inputId}
            type="text"
            role="combobox"
            aria-expanded={showList}
            aria-controls={listboxId}
            aria-activedescendant={activeOptionId}
            aria-autocomplete="list"
            autoComplete="off"
            value={query}
            disabled={disabled}
            placeholder={placeholder}
            onFocus={() => {
              if (isOnline && !disabled && query.trim().length >= 2 && (results.length > 0 || errorMsg)) {
                setDropdownOpen(true)
              }
            }}
            onBlur={(e) => {
              if (!containerRef.current || !containerRef.current.contains(e.relatedTarget as Node | null)) {
                setDropdownOpen(false)
              }
            }}
            onChange={(e) => handleInputChange(e.target.value)}
            onKeyDown={handleKeyDown}
            className="w-full rounded-md border border-line bg-paper px-2.5 py-2 pr-7 text-[12.5px] font-medium text-ink placeholder:text-muted/70 disabled:cursor-not-allowed disabled:bg-surface disabled:text-muted"
          />
          {query && !disabled && (
            <button
              type="button"
              aria-label={tr(lang, 'routeClearLabel')}
              onClick={() => {
                lastPropValueRef.current = null
                setQuery('')
                setShouldSearch(false)
                setDropdownOpen(false)
                setResults([])
                setActiveIndex(-1)
                setErrorMsg(null)
                onSelect(null)
              }}
              className="absolute right-1.5 top-1/2 -translate-y-1/2 flex h-5 w-5 items-center justify-center rounded text-muted hover:bg-mint hover:text-ink cursor-pointer"
            >
              <CivicIcon name="close" size={12} />
            </button>
          )}
        </div>
        {trailingAction}
      </div>

      {showList && (
        <div
          id={listboxId}
          role="listbox"
          aria-label={label}
          className="anvexa-scroll absolute left-0 right-0 z-30 mt-1 max-h-60 overflow-y-auto rounded-md border border-line bg-paper shadow-[3px_3px_0_rgba(24,46,38,0.16)]"
        >
          {loading && (
            <div className="px-3 py-2 text-[11.5px] font-medium text-muted">
              {tr(lang, 'routeSearching')}
            </div>
          )}

          {!loading && errorMsg && (
            <div className="px-3 py-2 text-[11.5px] font-medium text-hazard">
              {errorMsg}
            </div>
          )}

          {!loading && !errorMsg && results.length === 0 && (
            <div className="px-3 py-2 text-[11.5px] font-medium text-muted">
              {tr(lang, 'routeNoPlacesFound')}
            </div>
          )}

          {!loading &&
            !errorMsg &&
            results.map((item, idx) => {
              const isActive = idx === activeIndex
              const kindChip = formatKindLabel(item.kind, item.subtitle, lang)
              return (
                <button
                  key={item.id}
                  id={`${listboxId}-opt-${idx}`}
                  type="button"
                  role="option"
                  aria-selected={isActive}
                  onMouseDown={(e) => e.preventDefault()}
                  onMouseEnter={() => setActiveIndex(idx)}
                  onClick={() => handleSelectResult(item)}
                  className={`w-full border-b border-line/70 last:border-b-0 px-2.5 py-2 text-left transition cursor-pointer ${
                    isActive ? 'bg-mint' : 'bg-paper hover:bg-surface'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-[12.5px] font-bold leading-snug text-ink">
                      {item.name}
                    </span>
                    <div className="flex flex-wrap items-center justify-end gap-1 shrink-0">
                      <span className="rounded border border-line bg-surface px-1.5 py-0.5 text-[10px] font-bold text-ink">
                        {kindChip}
                      </span>
                      <span className="rounded bg-forest/10 px-1.5 py-0.5 text-[10px] font-bold text-forest">
                        {item.source === 'osm'
                          ? tr(lang, 'routeSourceOsm')
                          : tr(lang, 'routeSourceLocal')}
                      </span>
                    </div>
                  </div>

                  {(item.subtitle || item.ward || item.in_red_zone || item.is_closed_or_flooded) && (
                    <div className="mt-1 flex flex-wrap items-center gap-1.5">
                      {item.subtitle && (
                        <span className="text-[11px] text-muted">{item.subtitle}</span>
                      )}
                      {item.ward && (
                        <span className="text-[10.5px] font-medium text-muted">
                          · {item.ward}
                        </span>
                      )}
                      {item.in_red_zone && (
                        <span className="rounded bg-hazard px-1.5 py-0.5 text-[9.5px] font-extrabold uppercase tracking-wide text-paper">
                          {tr(lang, 'routeRedZoneBadge')}
                        </span>
                      )}
                      {item.is_closed_or_flooded && (
                        <span className="rounded bg-hazard px-1.5 py-0.5 text-[9.5px] font-extrabold uppercase tracking-wide text-signal">
                          {tr(lang, 'routeClosedFloodedBadge')}
                        </span>
                      )}
                    </div>
                  )}

                  {item.status_reason && (
                    <div className="mt-0.5 text-[10.5px] font-medium text-hazard">
                      {item.status_reason}
                    </div>
                  )}
                </button>
              )
            })}
        </div>
      )}
    </div>
  )
}

export function RouteSearchCard({
  cityId,
  isOnline,
  lang,
  fromPlace,
  toPlace,
  tapTarget,
  gpsBusy,
  routeBusy = false,
  onSelectFrom,
  onSelectTo,
  onUseGpsFrom,
  onSwap,
  onSetTapTarget,
  onClear,
}: RouteSearchCardProps) {
  const canSwap = Boolean(fromPlace && toPlace) && !routeBusy
  const hasAnySelection = fromPlace !== null || toPlace !== null

  return (
    <section
      aria-label={tr(lang, 'routeSearchTitle')}
      className="rounded-lg border border-line bg-surface p-3 space-y-2.5 shadow-[1px_1px_0_rgba(24,46,38,0.05)]"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <CivicIcon name="pin" size={14} className="text-teal" />
          <span className="text-[11.5px] font-extrabold uppercase tracking-wide text-ink truncate">
            {tr(lang, 'routeSearchTitle')}
          </span>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            disabled={!canSwap}
            onClick={onSwap}
            title={tr(lang, 'routeSwapLabel')}
            aria-label={tr(lang, 'routeSwapLabel')}
            className="inline-flex h-7 items-center justify-center rounded border border-line bg-paper px-2 text-[12px] font-bold text-ink hover:bg-mint disabled:cursor-not-allowed disabled:opacity-45 cursor-pointer"
          >
            ⇅
          </button>
          {hasAnySelection && (
            <button
              type="button"
              onClick={onClear}
              className="inline-flex h-7 items-center justify-center rounded border border-line bg-paper px-2 text-[11px] font-bold text-muted hover:bg-mint hover:text-ink cursor-pointer"
            >
              {tr(lang, 'routeClearLabel')}
            </button>
          )}
        </div>
      </div>

      {!isOnline && (
        <div
          role="status"
          className="flex items-start gap-1.5 rounded-md border border-line bg-paper px-2.5 py-2 text-[11px] font-bold text-muted"
        >
          <CivicIcon name="info" size={13} className="mt-0.5 text-teal" />
          <span>{tr(lang, 'routeOnlineOnlyBadge')}</span>
        </div>
      )}

      <div className="space-y-2">
        <PlaceAutocompleteField
          label={tr(lang, 'routeFromLabel')}
          placeholder={tr(lang, 'routeFromPlaceholder')}
          cityId={cityId}
          isOnline={isOnline}
          lang={lang}
          value={fromPlace}
          disabled={!isOnline}
          onSelect={onSelectFrom}
          trailingAction={
            <button
              type="button"
              disabled={gpsBusy || !isOnline}
              onClick={onUseGpsFrom}
              className="inline-flex h-[38px] shrink-0 items-center gap-1 rounded-md border border-line bg-paper px-2.5 text-[11.5px] font-extrabold text-teal hover:bg-mint disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
            >
              <CivicIcon name="gps" size={13} />
              <span>{gpsBusy ? '…' : tr(lang, 'routeGpsShort')}</span>
            </button>
          }
        />

        <PlaceAutocompleteField
          label={tr(lang, 'routeToLabel')}
          placeholder={tr(lang, 'routeToPlaceholder')}
          cityId={cityId}
          isOnline={isOnline}
          lang={lang}
          value={toPlace}
          disabled={!isOnline}
          onSelect={onSelectTo}
        />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
        <div className="flex items-center gap-1.5">
          <span className="text-[11px] font-bold text-muted">{tr(lang, 'routeTapMapPrompt')}</span>
          <button
            type="button"
            disabled={!isOnline}
            aria-pressed={tapTarget === 'from'}
            onClick={() => onSetTapTarget(tapTarget === 'from' ? null : 'from')}
            className={`inline-flex h-7 items-center rounded border px-2 text-[11px] font-extrabold transition cursor-pointer disabled:cursor-not-allowed disabled:opacity-45 ${
              tapTarget === 'from'
                ? 'border-teal bg-teal text-paper'
                : 'border-line bg-paper text-ink hover:bg-mint'
            }`}
          >
            {tr(lang, 'routeFromLabel')}
          </button>
          <button
            type="button"
            disabled={!isOnline}
            aria-pressed={tapTarget === 'to'}
            onClick={() => onSetTapTarget(tapTarget === 'to' ? null : 'to')}
            className={`inline-flex h-7 items-center rounded border px-2 text-[11px] font-extrabold transition cursor-pointer disabled:cursor-not-allowed disabled:opacity-45 ${
              tapTarget === 'to'
                ? 'border-teal bg-teal text-paper'
                : 'border-line bg-paper text-ink hover:bg-mint'
            }`}
          >
            {tr(lang, 'routeToLabel')}
          </button>
        </div>
      </div>
    </section>
  )
}
