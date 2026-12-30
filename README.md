# ANVEXA (SC-1) — Resilient Urban Mobility

Offline-first, open-data multimodal **survival mobility** planner for flood-affected cities (Pune live snapshot, Surat scaffolded).

- **Citizen view (`/`):** Offline evacuation routing (6 rider safety profiles), live red cut-off zone alerts, `3 Your condition` (`OK` / `Need Transport` / `Emergency`), offline queue + SMS backup, `Call 112`.
- **Admin Planner (`/admin`):** Flood discharge slider (`0–60k`), scenario presets, per-bridge `Open` / `Close` + flood-bridge re-open overrides (`override_open_bridge_ids`), clickable Metro/bus closures, Plan A/B/C recovery optimizer, real-time `Auto ON` sync to Citizens, Help Inbox (Live + httpSMS).
- **Live Frontend (Vercel):** https://anvexa-omega.vercel.app *(static frontend; requires FastAPI backend URL for live `/api/*`, `/tiles/*`, and `/phone-pack/*`)*

---

## Systematic Folder Map

| Folder | Purpose | Guide |
|---|---|---|
| [`frontend/`](frontend/) | **Frontend** — React 19, TypeScript, Tailwind CSS v4, MapLibre GL, PMTiles, offline Web Worker router (`worker_router.js`), Vercel config | [frontend/README.md](frontend/README.md) |
| [`backend/`](backend/) | **Backend & Engine** — FastAPI server, httpSMS gateway, CSR graph router, flood HAND model, metrics, recovery optimizer, city configs, CLI scripts, and pytest suite | [backend/README.md](backend/README.md) |
| [`contracts/`](contracts/) | **Shared TypeScript API contracts** shared between backend schema and frontend | [contracts/README.md](contracts/README.md) |
| [`docs/`](docs/) | **Documentation & decks** — architecture, notes, archive, specs, licences, validation, evidence, `presentations/` | [docs/README.md](docs/README.md) |
| `data/` *(gitignored)* | Local runtime data: `raw/`, `snapshots/`, `basemap/`, `phone_packs/`, `presets/`, `published/`, `reports/` | — |

### Inside `backend/`
- [`backend/src/anvexa/`](backend/src/anvexa/) — FastAPI server, httpSMS gateway, CSR graph router, flood HAND model, metrics, CELF recovery optimizer ([guide](backend/src/anvexa/README.md))
- [`backend/config/`](backend/config/) — City profiles & assumptions (`pune.yaml`, `surat.yaml`, `assumptions.default.json`) ([guide](backend/config/README.md))
- [`backend/scripts/`](backend/scripts/) — Local launcher, offline Chrome audit, preset baker, benchmarks, exports ([guide](backend/scripts/README.md))
- [`backend/tests/`](backend/tests/) — Automated pytest suites ([guide](backend/tests/README.md))

### Root Reference Files
- **`README.md`** — Project overview, folder map, and quick start (start here).
- **`AGENTS.md`** / **`GEMINI.md`** — Engineering conventions and agent guardrails.
- **`pyproject.toml`** / **`uv.lock`** — Python 3.11 package config (`packages = ["backend/src/anvexa"]`, `testpaths = ["backend/tests"]`).

> **Note:** `frontend/` stays at the repo root so Vercel (`Root Directory: frontend`) works unchanged, and `contracts/` stays at the repo root so `frontend/src/types.ts` resolves `../../contracts/types` unchanged.

---

## Quick Start (Local)

### 1. Run Backend + Serve Built Frontend
```powershell
.\backend\scripts\start_local.ps1
```
Opens on **`http://127.0.0.1:8000`** (Citizen: `/`, Admin: `/admin`).

### 2. Frontend Development Server (Optional Hot Reload)
```powershell
Set-Location frontend
npm install
npm run dev
```
Runs at `http://localhost:5173` and proxies `/api` and `/tiles` to `http://127.0.0.1:8000`.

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

---

## Backend Environment Variables

*(Frontend on Vercel needs **no** environment variables.)*

| Variable | Required | Purpose |
|---|---|---|
| `ANVEXA_ADMIN_TOKEN` | Yes (prod) | Protects Admin publish, assumptions, and reports inbox |
| `ANVEXA_SMS_WEBHOOK_SECRET` | Yes (SMS) | Authenticates incoming `POST /api/sms/webhook` (httpSMS) |
| `ANVEXA_SMS_HASH_SALT` | Recommended | Salt for SHA-256 hashing sender phone numbers & device IDs |
| `ANVEXA_SMS_GATEWAY_NUMBER` | Optional | Control-room phone number pre-filled in Citizen `sms:` drafts |
| `ANVEXA_RATE_LIMIT_WRITE_PER_MIN` | Optional (`60`) | Per-IP POST limit on `help-request` & `sms/webhook` |
| `ANVEXA_RATE_LIMIT_COMPUTE_PER_MIN` | Optional (`180`) | Per-IP POST limit on `evaluate` & `recover` |
| `ANVEXA_ALLOW_INSECURE_LOCAL_ADMIN` | Local dev only (`1`) | Allows localhost Admin access without token (**never set in prod**) |
