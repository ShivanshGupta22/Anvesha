import type { ReactNode } from 'react'
import type { RouteProfileKind } from '../types'

interface IconProps {
  className?: string
  size?: number
}

const CIVIC_PATHS: Record<string, ReactNode> = {
  bridge: (
    <>
      <path d="M2 16h20M3 15a9 9 0 0 1 18 0M7 8v8m5-11v11m5-8v8M3 20c2 0 2-1 4-1s2 1 5 1 3-1 5-1 2 1 4 1" />
    </>
  ),
  map: (
    <>
      <path d="m3 5 6-2 6 2 6-2v16l-6 2-6-2-6 2zM9 3v16m6-14v16" />
    </>
  ),
  grid: (
    <>
      <rect x="3" y="3" width="7" height="7" rx="1" />
      <rect x="14" y="3" width="7" height="7" rx="1" />
      <rect x="3" y="14" width="7" height="7" rx="1" />
      <rect x="14" y="14" width="7" height="7" rx="1" />
    </>
  ),
  globe: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M3 12h18M12 3c5 5 5 13 0 18-5-5-5-13 0-18Z" />
    </>
  ),
  down: <path d="m6 9 6 6 6-6" />,
  right: <path d="m9 6 6 6-6 6" />,
  left: <path d="m15 6-6 6 6 6" />,
  arrow: <path d="M4 12h15m-6-6 6 6-6 6" />,
  pin: (
    <>
      <path d="M20 10c0 5-8 11-8 11S4 15 4 10a8 8 0 1 1 16 0Z" />
      <circle cx="12" cy="10" r="2.5" />
    </>
  ),
  hospital: (
    <>
      <rect x="4" y="4" width="16" height="16" rx="4" />
      <path d="M8 12h8m-4-4v8" />
    </>
  ),
  school: (
    <>
      <path d="m2 9 10-5 10 5-10 5zM6 11v6c3 3 9 3 12 0v-6m4-2v7" />
    </>
  ),
  market: (
    <>
      <rect x="4" y="8" width="16" height="13" rx="2" />
      <path d="M8 10V7a4 4 0 0 1 8 0v3" />
    </>
  ),
  shelter: (
    <>
      <path d="m3 11 9-8 9 8M5 10v10h14V10m-9 10v-6h4v6" />
    </>
  ),
  walk: (
    <>
      <circle cx="13" cy="4" r="2" />
      <path d="m6 13 3-4 4-1 3 4 3 1m-7-4-2 7-4 5m4-5 5 1 2 4" />
    </>
  ),
  woman: (
    <>
      <circle cx="12" cy="4" r="2" />
      <path d="m6 14 3-6h6l3 6m-8-5-2 7h8l-2-7m-4 7v5m4-5v5" />
    </>
  ),
  senior: (
    <>
      <circle cx="11" cy="4" r="2" />
      <path d="m7 21 3-7 1-6 3 4h4m-8 2 4 2 1 5m3 0v-9" />
    </>
  ),
  pregnant: (
    <>
      <circle cx="11" cy="4" r="2" />
      <path d="M10 8c4 0 3 3 5 4 4 2 1 6-3 5H8l2-9Zm0 9-1 4m4-4 1 4" />
    </>
  ),
  child: (
    <>
      <path d="M3 5h3l4 12h8l3-8h-8v6m0-6V5a6 6 0 0 1 7 4" />
      <circle cx="10" cy="20" r="1" />
      <circle cx="18" cy="20" r="1" />
    </>
  ),
  wheelchair: (
    <>
      <circle cx="11" cy="4" r="2" />
      <path d="m10 8 1 6h6l3 5m-9-8h5m-7 1a5 5 0 1 0 7 6" />
    </>
  ),
  gps: (
    <>
      <circle cx="12" cy="12" r="7" />
      <circle cx="12" cy="12" r="2" />
      <path d="M12 1v4m0 14v4M1 12h4m14 0h4" />
    </>
  ),
  bus: (
    <>
      <rect x="4" y="3" width="16" height="16" rx="4" />
      <path d="M4 12h16M7 19v2m10-2v2M8 16h1m6 0h1M8 7h8" />
    </>
  ),
  metro: (
    <>
      <rect x="5" y="3" width="14" height="15" rx="4" />
      <path d="M5 11h14m-7-7v7m-4 4h1m6 0h1M8 18l-2 3m10-3 2 3" />
    </>
  ),
  car: (
    <>
      <path d="m4 11 2-5h12l2 5M3 17v3m18-3v3" />
      <rect x="3" y="11" width="18" height="6" rx="2" />
      <path d="M6 14h2m8 0h2" />
    </>
  ),
  transfer: (
    <>
      <path d="M17 3l4 4-4 4M3 7h18M7 21l-4-4 4-4M21 17H3" />
    </>
  ),
  clock: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7v5l3 2" />
    </>
  ),
  sms: (
    <path d="M21 15a2 2 0 0 1-2 2H8l-5 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2zM7 8h10M7 12h6" />
  ),
  phone: (
    <path d="M8 3H5a2 2 0 0 0-2 2c0 9 7 16 16 16a2 2 0 0 0 2-2v-3l-5-2-2 2a13 13 0 0 1-6-6l2-2z" />
  ),
  info: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 11v5m0-8h.01" />
    </>
  ),
  alert: (
    <>
      <path d="M10 4 2 18a1.5 1.5 0 0 0 1.4 2h17.2a1.5 1.5 0 0 0 1.4-2L14 4a2.3 2.3 0 0 0-4 0ZM12 9v4m0 3h.01" />
    </>
  ),
  layers: (
    <>
      <path d="m2 8 10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5" />
    </>
  ),
  plus: <path d="M12 5v14M5 12h14" />,
  minus: <path d="M5 12h14" />,
  close: <path d="m6 6 12 12M6 18 18 6" />,
  flag: <path d="M5 22V3c6-4 8 4 14 0v11c-6 4-8-4-14 0" />,
  lock: (
    <>
      <rect x="5" y="10" width="14" height="11" rx="2" />
      <path d="M8 10V7a4 4 0 0 1 8 0v3m-4 4v3" />
    </>
  ),
  download: <path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4" />,
  check: <path d="m5 12 4 4L19 6" />,
  refresh: (
    <>
      <path d="M20 11a8.1 8.1 0 0 0-15.5-2m-.5-4v4h4M4 13a8.1 8.1 0 0 0 15.5 2m.5 4v-4h-4" />
    </>
  ),
  panel: (
    <>
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <path d="M9 4v16" />
    </>
  ),
}

export type CivicIconName = keyof typeof CIVIC_PATHS

export function CivicIcon({
  name,
  size = 18,
  className = '',
  strokeWidth = 1.8,
}: {
  name: string
  size?: number
  className?: string
  strokeWidth?: number
}) {
  return (
    <svg
      className={`shrink-0 ${className}`}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={strokeWidth}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {CIVIC_PATHS[name] ?? CIVIC_PATHS.info}
    </svg>
  )
}

export function RiderIcon({
  profile,
  className = '',
  size = 20,
}: {
  profile: RouteProfileKind
  className?: string
  size?: number
}) {
  const iconName =
    profile === 'woman' || profile === 'safety_proxy'
      ? 'woman'
      : profile === 'senior'
        ? 'senior'
        : profile === 'pregnant'
          ? 'pregnant'
          : profile === 'child'
            ? 'child'
            : profile === 'wheelchair' || profile === 'step_free'
              ? 'wheelchair'
              : 'walk'
  return <CivicIcon name={iconName} size={size} className={className} />
}

export function CautionIcon({
  kind,
  className = '',
  size = 12,
}: {
  kind: 'stairs' | 'crowd' | 'dark' | 'slope' | 'sms'
  className?: string
  size?: number
}) {
  if (kind === 'sms') {
    return <CivicIcon name="sms" size={size} className={className} strokeWidth={2} />
  }
  const common = {
    width: size,
    height: size,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 2.1,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    className: `shrink-0 ${className}`,
    'aria-hidden': true as const,
  }
  switch (kind) {
    case 'stairs':
      return (
        <svg {...common}>
          <path d="M4 19h5v-5h5V9h6" />
        </svg>
      )
    case 'crowd':
      return (
        <svg {...common}>
          <circle cx="9" cy="8" r="2.6" />
          <circle cx="16.5" cy="9" r="2.1" />
          <path d="M4.5 19c0-2.6 2-4.6 4.5-4.6s4.5 2 4.5 4.6" />
          <path d="M14.5 19c.2-2 1.6-3.4 3.4-3.4 1.3 0 2.4.7 2.9 1.8" />
        </svg>
      )
    case 'dark':
      return (
        <svg {...common}>
          <path d="M20 14.5A8.5 8.5 0 1 1 9.5 4a6.6 6.6 0 0 0 10.5 10.5z" />
        </svg>
      )
    case 'slope':
      return (
        <svg {...common}>
          <path d="M3 18h18L3 7v11z" />
        </svg>
      )
  }
}

export function RiderBadgeStrip({
  label,
  className = '',
}: {
  label?: string
  className?: string
}) {
  return (
    <span className={`inline-flex items-center gap-1 ${className}`}>
      <RiderIcon profile="woman" size={11} />
      <RiderIcon profile="senior" size={11} />
      <RiderIcon profile="pregnant" size={11} />
      <RiderIcon profile="child" size={11} />
      {label && <span>{label}</span>}
    </span>
  )
}

export type RiderIconProps = IconProps
