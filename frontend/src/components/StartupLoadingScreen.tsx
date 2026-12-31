import { useEffect, useState } from 'react'

interface StartupLoadingScreenProps {
  error?: string
  onRetry?: () => void
}

export function StartupLoadingScreen({ error = '', onRetry }: StartupLoadingScreenProps) {
  const [elapsedS, setElapsedS] = useState(0)

  useEffect(() => {
    if (error) return
    setElapsedS(0)
    const started = Date.now()
    const timer = window.setInterval(() => {
      setElapsedS(Math.floor((Date.now() - started) / 1000))
    }, 1000)
    return () => window.clearInterval(timer)
  }, [error])

  const statusText = error
    ? 'Could not reach the live mobility server.'
    : elapsedS >= 12
      ? 'Waking live server — first load after idle can take ~30–45 s…'
      : elapsedS >= 4
        ? 'Loading road graph, flood layer, and active closures…'
        : 'Connecting to ANVEXA survival mobility network…'

  const progressPct = error ? 100 : Math.min(94, 18 + elapsedS * 2.2)

  return (
    <div
      role="status"
      aria-live="polite"
      aria-label="ANVEXA startup status"
      className="relative isolate flex h-[46dvh] min-h-[290px] w-full flex-col items-center justify-center overflow-hidden rounded-lg border border-line bg-paper px-5 py-8 text-center lg:h-auto lg:flex-1 shadow-[2px_2px_0_rgba(24,46,38,0.06)]"
    >
      {/* Subtle topographic street-contour watermark matching Civic Atlas */}
      <svg
        viewBox="0 0 420 260"
        className="pointer-events-none absolute inset-0 -z-10 h-full w-full text-mint opacity-70"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.2"
        preserveAspectRatio="xMidYMid slice"
        aria-hidden="true"
      >
        {[20, 48, 76, 104, 132, 160, 188, 216, 244].map((y) => (
          <path key={y} d={`M-20 ${y} C 90 ${y - 26}, 210 ${y + 34}, 440 ${y - 12}`} />
        ))}
        {[60, 130, 200, 270, 340].map((x) => (
          <path key={x} d={`M${x} -10 C ${x - 24} 90, ${x + 30} 170, ${x - 10} 270`} opacity="0.45" />
        ))}
      </svg>

      {/* Crest badge */}
      <div className="relative flex h-16 w-16 items-center justify-center rounded-2xl border-2 border-forest bg-signal text-forest shadow-[3px_3px_0_rgba(24,46,38,0.16)]">
        {!error && (
          <span
            aria-hidden="true"
            className="absolute inset-0 rounded-2xl border-2 border-teal/50 animate-ping motion-reduce:hidden"
            style={{ animationDuration: '2.2s' }}
          />
        )}
        <svg viewBox="0 0 32 32" className="h-9 w-9" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M5 23h22" />
          <path d="M7 23c2-7 5-10 9-10s7 3 9 10" />
          <path d="M16 7v6" />
          <path d="M11 10l5-3 5 3" />
        </svg>
      </div>

      <div className="mt-4 inline-flex items-center gap-1.5 rounded-sm bg-forest px-2.5 py-0.5 text-[10.5px] font-extrabold uppercase tracking-widest text-signal">
        ANVEXA · SC-1
      </div>

      <h2 className="mt-2.5 text-[24px] sm:text-[28px] font-black tracking-[-.04em] text-ink leading-tight">
        {error ? 'Connection paused' : 'Preparing your safe map'}
        {!error && <span className="text-teal">.</span>}
      </h2>

      <p className="mt-1.5 max-w-md text-[13px] font-medium leading-snug text-muted">
        {statusText}
      </p>

      {/* Progress bar */}
      <div className="mt-5 w-full max-w-xs overflow-hidden rounded-full border border-line bg-surface p-0.5">
        <div
          className={`h-2 rounded-full transition-all duration-700 ease-out ${
            error ? 'bg-hazard' : 'bg-teal'
          }`}
          style={{ width: `${progressPct}%` }}
        />
      </div>

      {/* Live elapsed counter & status chips */}
      <div className="mt-3.5 flex flex-wrap items-center justify-center gap-1.5">
        {!error && (
          <span className="inline-flex items-center gap-1.5 rounded-sm border border-[#bdd9ce] bg-mint px-2 py-0.5 text-[10.5px] font-bold text-teal tabular-nums">
            <span className="h-1.5 w-1.5 rounded-full bg-teal" aria-hidden="true" />
            Connecting · {elapsedS}s
          </span>
        )}
        <span className={`inline-flex items-center rounded-sm border px-2 py-0.5 text-[10.5px] font-bold ${
          elapsedS >= 4 && !error ? 'border-[#bdd9ce] bg-mint/70 text-teal' : 'border-line bg-surface text-muted'
        }`}>
          Map tiles
        </span>
        <span className={`inline-flex items-center rounded-sm border px-2 py-0.5 text-[10.5px] font-bold ${
          elapsedS >= 8 && !error ? 'border-[#bdd9ce] bg-mint/70 text-teal' : 'border-line bg-surface text-muted'
        }`}>
          Flood model
        </span>
        <span className={`inline-flex items-center rounded-sm border px-2 py-0.5 text-[10.5px] font-bold ${
          elapsedS >= 12 && !error ? 'border-[#bdd9ce] bg-mint/70 text-teal' : 'border-line bg-surface text-muted'
        }`}>
          Route engine
        </span>
      </div>

      {error && (
        <div className="mt-4 flex flex-col items-center gap-2">
          <p className="max-w-md rounded-md border border-hazard-line bg-hazard-soft px-3 py-1.5 text-[11.5px] font-semibold text-hazard">
            {error}
          </p>
          <button
            type="button"
            onClick={() => (onRetry ? onRetry() : window.location.reload())}
            className="inline-flex min-h-9 items-center gap-1.5 rounded-md border border-forest bg-forest px-4 text-[12px] font-extrabold text-signal hover:bg-teal hover:text-paper cursor-pointer"
          >
            Try again
          </button>
        </div>
      )}

      <p className="mt-5 text-[10.5px] font-semibold text-muted">
        Offline-first · Location stays on your device
      </p>
    </div>
  )
}
