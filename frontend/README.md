# Frontend (`frontend/`)

React 19 + TypeScript + Tailwind CSS v4 + MapLibre GL + PMTiles offline-first web app.

## Key Files

| Path | Role |
|---|---|
| `src/main.tsx` | Entry point mounting `<App />` |
| `src/App.tsx` | Main state orchestrator — routing (`/` vs `/admin`), real-time Admin→Citizen `Auto ON` sync (`BroadcastChannel` + 4s polling), red-zone detection, Citizen offline help queue, resizable split layout (`280–620px`), modals |
| `src/api.ts` | Typed REST client with per-request timeouts (`10s` reads / `30s` compute), circuit breaker (`4` consecutive 5xx/network errors → `15s` cooldown), pagination params |
| `src/types.ts` | Re-exports canonical contracts from `../contracts/types.ts` + frontend preset/report types |
| `src/i18n.ts` | `EN` / `HI` / `MR` survival-mobility UI copy |
| `src/utils.ts` | Formatting, coordinate validation, way ID extraction, `isPointInPolygon` red-zone check, local block storage |
| `src/index.css` | Civic Atlas design tokens (`#f6f4e9` surface, `#182e26` forest, `#195842` teal, `#f9e276` signal, `#97243e` hazard), focus rings, smooth transitions, skeleton shimmer, `prefers-reduced-motion` |
| `index.html` | HTML shell |
| `vite.config.ts` | Vite config + local dev proxy (`/api`, `/tiles` → `http://127.0.0.1:8000`) |
| `vercel.json` | Vercel SPA rewrites (`/admin` → `/index.html`), immutable `/assets/*` caching, security headers |

## Components (`src/components/`)

| Component | Role |
|---|---|
| `CitizenPanel.tsx` | Survival masthead, unified solid-crimson Red-Alert stack, `1` Essential lifeline, `2` Rider safety profile, `3` Your condition (`OK` / `Need Transport` / `Emergency`), `CitizenRouteTicket` |
| `AdminPanel.tsx` | 4-tab workspace (`Overview`, `Impact`, `Help SMS`, `Settings`), Auto-Sync bar, bridge `Open`/`Close` + live running timer pill, collapsible sections, paginated Help Inbox with optimistic `Acknowledge`/`Dismiss` |
| `MapView.tsx` | Crisp 2D MapLibre GL map (local PMTiles + sprites + fonts), red cut-off hex zones (mirrored to Citizen), bridges, shuttles, crowded corridors, Metro/bus click-pickers, live Help pins, legend |
| `CivicModal.tsx` | Accessible native `<dialog>` wrapper for Offline Pack, Help SMS, Readiness Notes, Report Hazard, and Advisory modals |
| `FooterBar.tsx` | Attribution, data mode badge, assumptions hash, safe-area footer |
| `RiderIcons.tsx` | Unified inline SVG icon set (zero external icon fonts or image CDNs) |

## Static Offline Assets (`public/`)

- `worker_router.js` — In-browser offline Dijkstra Web Worker router.
- `sw.js` — Service worker for offline shell caching.
- `sprites/` — MapLibre PNG sprite sheets (`light.png`, `light@2x.png`, `light.json` — keep as PNG, MapLibre requires it).
- `fonts/` — Self-hosted Noto Sans / Devanagari `.pbf` glyphs (zero Google Fonts calls).

## Commands

```powershell
npm run dev                                        # Dev server on :5173
node .\node_modules\typescript\bin\tsc -b --noEmit # Typecheck
node .\node_modules\vite\bin\vite.js build --outDir dist
```
*(Use `node` directly if `npx` has a broken shim on Node 26 Windows.)*
