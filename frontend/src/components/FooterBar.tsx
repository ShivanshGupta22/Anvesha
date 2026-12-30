import { CivicIcon } from './RiderIcons'

interface FooterBarProps {
  cityName?: string
  dataMode?: string
  popSource?: string
  dataYear?: number
  assumptionsHash?: string
  timingMs?: number
  isSynthetic?: boolean
}

export function FooterBar({
  cityName,
  dataMode,
  popSource,
  dataYear,
  assumptionsHash,
  timingMs,
  isSynthetic,
}: FooterBarProps) {
  return (
    <footer className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-t border-line bg-surface px-3 pt-2 pb-[max(0.5rem,env(safe-area-inset-bottom))] text-[10px] sm:px-4 sm:py-1.5 sm:text-[11px] text-muted shrink-0">
      <div className="flex flex-wrap items-center gap-2 tabular-nums">
        <span className="inline-flex items-center gap-1.5 font-semibold text-ink">
          <CivicIcon name="lock" size={13} className="text-teal" />
          Location stays on this device
        </span>
        {cityName && (
          <span className="rounded-sm border border-line bg-paper px-1.5 py-0.5 text-[10px] font-bold text-ink">
            {cityName}
          </span>
        )}
        {dataMode && (
          <span className="rounded-sm border border-teal/25 bg-mint px-1.5 py-0.5 text-[10px] font-bold uppercase text-teal">
            {dataMode}
          </span>
        )}
        {(popSource || dataYear) && (
          <span className="text-[10.5px] font-medium text-muted">
            {popSource || 'WorldPop'} {dataYear ?? ''}
          </span>
        )}
        {isSynthetic && (
          <span className="rounded-sm border border-[#e3c898] bg-[#fff4dc] px-1.5 py-0.5 text-[10px] font-bold text-[#794713]">
            TOY FIXTURE
          </span>
        )}
        {assumptionsHash && (
          <span className="hidden sm:inline text-[10px] text-muted/85">
            hash {assumptionsHash}
            {timingMs !== undefined ? ` · ${timingMs.toFixed(1)} ms` : ''}
          </span>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[10.5px] text-muted">
        <strong className="font-semibold text-ink">OpenStreetMap (ODbL)</strong>
        <span aria-hidden="true">·</span>
        <span>WorldPop (CC BY 4.0)</span>
        <span aria-hidden="true">·</span>
        <span>Copernicus GLO-30</span>
        <span aria-hidden="true">·</span>
        <span>DataMeet</span>
        <span aria-hidden="true">·</span>
        <span>
          GTFS (PMPML MIT-0 · Metro tracks ODbL /{' '}
          <span className="font-semibold text-[#794713]">
            pune_metro.zip times &amp; fares unstated
          </span>
          )
        </span>
      </div>
    </footer>
  )
}
