import { type Language, tr } from '../i18n'
import type { RedZoneContext, RedZoneTrigger } from '../types'
import { CivicModal } from './CivicModal'
import { CivicIcon } from './RiderIcons'

export interface RedZoneConfirmModalProps {
  context: RedZoneContext
  destName: string
  busy: boolean
  onConfirm: () => void
  onCancel: () => void
  lang?: Language
}

function getTriggerTitle(trigger: RedZoneTrigger, lang: Language): string {
  switch (trigger) {
    case 'dest_closed_or_flooded':
      return tr(lang, 'redZoneTitleClosed')
    case 'path_enters_red_zone':
      return tr(lang, 'redZoneTitlePath')
    case 'dest_red_zone':
    default:
      return tr(lang, 'redZoneTitleDest')
  }
}

export function RedZoneConfirmModal({
  context,
  destName,
  busy,
  onConfirm,
  onCancel,
  lang = 'en',
}: RedZoneConfirmModalProps) {
  const title = getTriggerTitle(context.trigger, lang)
  const dischargeK = Math.round(context.discharge_cusecs / 1000)
  const stageFormatted = context.stage_m.toFixed(1)

  return (
    <CivicModal title={title} onClose={onCancel}>
      <div className="space-y-4">
        <div
          role="alert"
          className="rounded-lg border-2 border-[#6e172c] bg-hazard p-3.5 text-paper shadow-[2px_2px_0_rgba(24,46,38,0.2)] space-y-2.5"
        >
          <div className="flex items-start gap-2.5">
            <CivicIcon
              name="alert"
              size={20}
              strokeWidth={2.4}
              className="mt-0.5 text-signal shrink-0"
            />
            <div className="min-w-0 space-y-1">
              <div className="text-[13px] font-black leading-snug text-paper break-words">
                {destName}
              </div>
              {context.ward && (
                <div className="text-[11.5px] font-bold text-signal">
                  {context.trigger === 'path_enters_red_zone' ? 'Route enters ward: ' : 'Ward: '}
                  {context.ward}
                  {context.hex_id ? ` · Zone ${context.hex_id}` : ''}
                </div>
              )}
              {!context.ward && context.hex_id && (
                <div className="text-[11.5px] font-bold text-signal">
                  Zone: {context.hex_id}
                </div>
              )}
            </div>
          </div>

          <div className="grid grid-cols-3 gap-1.5 rounded-md bg-[#6e172c]/45 px-2.5 py-2 text-[11px] tabular-nums">
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wide text-paper/80">
                Discharge
              </div>
              <div className="font-extrabold text-paper">{dischargeK}k cusecs</div>
            </div>
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wide text-paper/80">
                Stage
              </div>
              <div className="font-extrabold text-paper">{stageFormatted} m</div>
            </div>
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wide text-paper/80">
                Crossings
              </div>
              <div className="font-extrabold text-paper">
                {context.closed_bridge_count} closed
              </div>
            </div>
          </div>

          {(context.metro_closed.length > 0 || context.bus_routes_suspended > 0) && (
            <div className="text-[11.5px] font-semibold leading-snug text-signal">
              {context.metro_closed.length > 0 && (
                <div>
                  Metro closed: {context.metro_closed.join(', ')}
                </div>
              )}
              {context.bus_routes_suspended > 0 && (
                <div>
                  Bus routes suspended: {context.bus_routes_suspended}
                </div>
              )}
            </div>
          )}

          {context.status_reason && (
            <p className="text-[11.5px] font-medium leading-snug text-paper/95">
              {context.status_reason}
            </p>
          )}

          {context.is_dest_flooded_or_isolated && (
            <p className="rounded border border-signal/50 bg-[#6e172c]/55 px-2.5 py-2 text-[11.5px] font-semibold leading-snug text-signal">
              {tr(lang, 'redZoneCutoffNotice')}
            </p>
          )}
        </div>

        <p className="text-center text-[13.5px] font-bold text-ink">
          {tr(lang, 'redZoneConfirmQuestion')}
        </p>

        <div className="flex items-center justify-center gap-3">
          <button
            type="button"
            disabled={busy}
            onClick={onConfirm}
            className="inline-flex min-h-10 min-w-24 items-center justify-center rounded-md bg-hazard px-5 text-[13px] font-extrabold text-paper hover:bg-[#821e35] disabled:cursor-not-allowed disabled:opacity-55 cursor-pointer"
          >
            {busy ? '…' : tr(lang, 'redZoneProceedYes')}
          </button>
          <button
            type="button"
            onClick={onCancel}
            className="inline-flex min-h-10 min-w-24 items-center justify-center rounded-md border border-line bg-paper px-5 text-[13px] font-bold text-ink hover:bg-mint cursor-pointer"
          >
            {tr(lang, 'redZoneCancelNo')}
          </button>
        </div>
      </div>
    </CivicModal>
  )
}
