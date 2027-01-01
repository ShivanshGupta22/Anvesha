# ANVEXA (SC-1) — Resilient Urban Mobility

ANVEXA is an offline-first evacuation and transit resilience planner for flood- and disruption-hit cities. Pune has a full, verified city snapshot ready to test; Surat is scaffolded as a second-city profile.

When floods submerge crossings or transit corridors go down, static navigation apps stop being reliable—especially when mobile data drops. ANVEXA combines a Python CSR multimodal routing engine and HAND flood model with a browser-based Citizen PWA (`/`) that still routes offline, paired with an Admin control room (`/admin`) for emergency planners.

## Live Prototype

- **Live Prototype App (Primary):** [https://anvexa-omega.vercel.app/](https://anvexa-omega.vercel.app/) ([Citizen](https://anvexa-omega.vercel.app/) | [Admin](https://anvexa-omega.vercel.app/admin))
- **Live Prototype App (Mirror):** [https://anvesha-theta.vercel.app/](https://anvesha-theta.vercel.app/) ([Citizen](https://anvesha-theta.vercel.app/) | [Admin](https://anvesha-theta.vercel.app/admin))

Vercel serves the static React app and forwards `/api/*`, `/tiles/*`, and `/phone-pack/*` to `BACKEND_URL` via middleware when configured. If you want to test the full backend, live flood slider, and recovery optimizer without depending on a remote server, launch everything locally on `http://127.0.0.1:8000` using the Quick Start below.

## Demo Prototype Video

- **Demo Prototype Video:** [Google Drive Folder](https://drive.google.com/drive/folders/1QLSINBahRRd77x-VVUycm-bBKgK2JBww?usp=sharing)


## Judge Walkthrough

If you have five minutes to evaluate the app, here is the fastest path through the main features:

1. **Try the Citizen app (`/`)**
   - Pick a lifeline (`Hospital`, `Relief Camp`, `Food / Water`, or `Shelter`) and toggle `Well-lit safe path` or `Step-free access`.
   - Switch between the six rider profiles (`Standard`, `Woman`, `Senior`, `Pregnant`, `Child`, `Wheelchair`), or plan a custom `From` → `To` trip using search, map tap, or `Use My GPS`.
   - Click `Download Offline Map Pack` to load routing into the in-browser Web Worker, mark a local road closure with `Mark Blocked Road`, and check `Call 112`, condition reporting (`OK` / `Need Transport` / `Emergency`), and the offline `sms:` draft (`EN` / `HI` / `MR`).

2. **Break infrastructure in Admin (`/admin` → `Overview`)**
   - Test the built-in outage presets (`Flood 40k`, `Critical Bridges`, `Metro Outage`, `Combined Hub+Bridge`) or drag the flood discharge slider (`0–60k` cusecs).
   - Click river bridges, Metro stations, or bus routes directly on the map to block them, or override a flooded bridge open (`override_open_bridge_ids`).

3. **Compare recovery plans (`/admin` → `Overview`)**
   - Compare **Plan A** (do nothing), **Plan B** (naive top-K shuttles), and **Plan C** (bus short-turn detours plus CELF shuttle placement for `K = 3, 5, 10`). Open `Plan C fleet details` to see short-turns vs. shuttle gains separately.

4. **Check crowding, criticality, and live sync (`/admin` → `Impact` and `Help SMS`)**
   - Look at surviving bus and Metro corridors shaded `Green` / `Amber` / `Red` by load ratio, along with bridge criticality rankings and Monte Carlo confidence intervals.
   - Leave `Auto ON` enabled so Admin closures sync straight to Citizen `/`, then send a test condition alert from Citizen and resolve it inside `Help SMS`.

5. **Run the offline browser check and test suite**
   - Run `uv run python -m pytest -q` and `uv run python backend/scripts/audit_offline.py`. The audit script launches headless Chrome with external hosts blocked and verifies both `/` and `/admin` load with zero console errors or external requests.

## Pune Snapshot & Verified Benchmarks

All figures below come directly from the compiled Pune snapshot, prebaked presets, and benchmark reports in this repo:

- **Graph & Population:** 142,350 nodes and 619,603 edges across walk, vehicle, bus, Metro, board, alight, and transfer layers, covering 848 H3 hexes (6.35M WorldPop 2020 residents), 58 wards, and 1,705 facilities (1,160 hospitals, 319 schools, 185 markets, 41 shelters).
- **GTFS Transit:** 641 bus corridors (99.78% stop snap rate, 902,966 road-to-bus links) and 6 Metro patterns (100% stop snap rate).
- **40k Flood Preset (8.009 m stage):** 351 closed crossings, 3.45% of population cut off (216,909.7 residents), and 94.24% retaining access to all three essential services.
- **Offline Phone Pack:** 7.31 MB gzipped total (`worker_router.js`, `sw.js`, self-hosted `pune.pmtiles`, map sprites, and Noto Sans / Devanagari glyphs).
- **Server Performance:** 490.9 ms snapshot load, 773.7 ms median 3-view `/evaluate`, 1,021.4 ms median `/recover`, and 266.6 MB peak RSS.
- **Honest Caveats:** OpenStreetMap attributes in Pune are sparse (`lit`: 0.68%, `sidewalk`: 0.37%, `incline`: 0.17%, `width`: 0.08%, `wheelchair`: 0.04%), so the UI flags `Observed` vs. `Assumed` values and clearly marks transit times as `Saved, not live (static)`.

## Repository Layout

| Folder | What is inside | Docs |
|---|---|---|
| [`frontend/`](frontend/) | React 19, TypeScript, Tailwind CSS v4, MapLibre GL, PMTiles, offline Web Worker (`worker_router.js`), and Vercel proxy (`middleware.js`) | [frontend/README.md](frontend/README.md) |
| [`backend/`](backend/) | FastAPI server, CSR router, HAND flood engine, crowding & CELF recovery, httpSMS webhook, city configs, scripts, and pytest suite | [backend/README.md](backend/README.md) |
| [`contracts/`](contracts/) | Shared TypeScript types, worker messages, and Pydantic-generated `api_schemas.json` | [contracts/README.md](contracts/README.md) |
| [`docs/`](docs/) | Offline Chrome audit screenshots (`docs/evidence/`) and engineering proposal (`docs/presentations/`) | [docs/README.md](docs/README.md) |
| `data/` *(gitignored)* | Local runtime artifacts (`basemap/`, `benchmarks/`, `phone_packs/`, `presets/`, `published/`, `snapshots/`) | — |

Inside `backend/` and root:

- [`backend/src/anvexa/`](backend/src/anvexa/) — FastAPI endpoints, httpSMS gateway, CSR router, flood model, crowding, and recovery ([guide](backend/src/anvexa/README.md))
- [`backend/config/`](backend/config/) — City configs (`pune.yaml`, `surat.yaml`) and `assumptions.default.json` ([guide](backend/config/README.md))
- [`backend/scripts/`](backend/scripts/) — Local launcher, offline Chrome audit, preset baker, benchmarks, and exports ([guide](backend/scripts/README.md))
- [`backend/tests/`](backend/tests/) — Automated pytest suites ([guide](backend/tests/README.md))
- [`pyproject.toml`](pyproject.toml) / `uv.lock` — Python 3.11 configuration (`packages = ["backend/src/anvexa"]`, `testpaths = ["backend/tests"]`)

`frontend/` and `contracts/` stay at the repository root so Vercel (`Root Directory: frontend`) and `frontend/src/types.ts` (`../../contracts/types`) work without extra path mapping.

## Quick Start

### 1. Run the Full App Locally
```powershell
.\backend\scripts\start_local.ps1
```
Serves the API, tiles, offline packs, and built frontend at `http://127.0.0.1:8000` (`/` for Citizen, `/admin` for Admin). If `ANVEXA_ADMIN_TOKEN` is not set, it automatically enables `ANVEXA_ALLOW_INSECURE_LOCAL_ADMIN=1` for localhost.

### 2. Frontend Hot Reload (Optional)
```powershell
Set-Location frontend
npm install
npm run dev
```
Runs Vite on `http://localhost:5173` and proxies `/api` and `/tiles` to `http://127.0.0.1:8000`.

### 3. Build Frontend Production Bundle
```powershell
Set-Location frontend
node .\node_modules\typescript\bin\tsc -b --noEmit
node .\node_modules\vite\bin\vite.js build --outDir dist
```

### 4. Run Tests & Offline Audit
```powershell
uv run python -m pytest -q
uv run python backend/scripts/audit_offline.py
```

## Environment Variables

### Backend (FastAPI)

| Variable | Required | Purpose |
|---|---|---|
| `ANVEXA_ADMIN_TOKEN` | Yes (prod) | Protects Admin publish, assumptions, and reports inbox |
| `ANVEXA_SMS_WEBHOOK_SECRET` | Yes (SMS) | Authenticates incoming `POST /api/sms/webhook` (httpSMS) |
| `ANVEXA_SMS_HASH_SALT` | Recommended | Salt for SHA-256 hashing sender phone numbers and device IDs |
| `ANVEXA_SMS_GATEWAY_NUMBER` | Optional | Control-room phone number pre-filled in Citizen `sms:` drafts |
| `ANVEXA_RATE_LIMIT_WRITE_PER_MIN` | Optional (`60`) | Per-IP POST limit on `help-request` and `sms/webhook` |
| `ANVEXA_RATE_LIMIT_COMPUTE_PER_MIN` | Optional (`180`) | Per-IP POST limit on `evaluate` and `recover` |
| `ANVEXA_RATE_LIMIT_SEARCH_PER_MIN` | Optional (`30`) | Per-IP GET limit on place search |
| `ANVEXA_ENABLE_EXTERNAL_GEOCODE` | Optional (`1`) | Enables Nominatim fallback geocoding (`0` for strict offline) |
| `ANVEXA_ALLOW_INSECURE_LOCAL_ADMIN` | Local dev only (`1`) | Allows loopback Admin access without token (**never set in prod**) |

### Frontend (Vercel Middleware)

| Variable | Required | Purpose |
|---|---|---|
| `BACKEND_URL` | Yes (Vercel proxy) | Origin URL used by `frontend/middleware.js` to rewrite `/api/*`, `/tiles/*`, and `/phone-pack/*` |
