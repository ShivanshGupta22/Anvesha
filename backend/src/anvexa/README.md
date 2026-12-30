# Backend & Resilience Engine (`backend/src/anvexa/`)

City-agnostic Python 3.11 package managed with `uv` (`pyproject.toml`).

## Package Structure

| Package / File | Role |
|---|---|
| `api/main.py` | FastAPI server: `/api/health`, `/api/cities`, `/api/city/{id}/{base,basemap,presets,evaluate,recover,criticality,transit,assumptions,publish,citizen/closures,help-request,reports,report.csv}`, `/api/sms/webhook`, `/tiles/*`, `/phone-pack/*`, plus `GZipMiddleware`, structured JSON request logging, `X-Request-ID`, `traceparent` passthrough, security headers, and sliding-window rate limiter |
| `api/loader.py` | Loads live city snapshots, runs `evaluate_live_v2` / `recover_live_v2` with `override_open_bridge_ids` unmasking, computes facility/crowding/transit picker views |
| `api/schemas.py` | Pydantic v2 request/response contracts (mirrored in `contracts/types.ts`) |
| `api/sms_gateway.py` | `httpSMS` CloudEvents parser (`ANVEXA|CITY|lat,lon|PROFILE|KIND|NOTE`), fail-closed webhook secret verification, salted SHA-256 sender/device hashing, atomic JSON inbox store |
| `api/tiles.py` | HTTP `206 Partial Content` byte-range server for local `.pmtiles` vector tiles |
| `flood/` | HAND elevation model, depth-speed degradation, flood calibration, bridge/underpass closure masking (`scenarios.py`) |
| `graph/` | Immutable CSR graph engine (`MIN_W=0.001`, `np.inf` masks, `float64` weights), multimodal views (`VEHICLE`, `WALK_TRANSIT`, `WALK`), reverse multi-source Dijkstra router |
| `ingest/` | Streaming OSM PBF (`osmium`), bridge/flyover/underpass classifier, GTFS validator, WorldPop H3 demand aggregation |
| `metrics/` | Bias-free accessibility KPIs, bridge/arterial/transit criticality (`Kendall tau-b`), link-load crowding (`uncalibrated`) |
| `recovery/` | Plans A/B/C recovery baselines, short-turn overlay patching, CELF shuttle optimizer |
| `config.py` | Loads `backend/config/cities/*.yaml` and `backend/config/assumptions.default.json` |
| `ingest_snapshot.py` | CLI pipeline building `data/snapshots/<city>/` |
| `phone_pack.py` | Builds chunked offline citizen packs in `data/phone_packs/<city>/` |

## Key Invariants
- Never hardcode city names or `EPSG:\d+` codes inside `backend/src/anvexa/`.
- Never store raw phone numbers, IPs, or device IDs on disk (always salted SHA-256 hash).
- Fail closed (`503` / `401`) when `ANVEXA_ADMIN_TOKEN` or `ANVEXA_SMS_WEBHOOK_SECRET` is unset (loopback dev bypass requires `ANVEXA_ALLOW_INSECURE_LOCAL_ADMIN=1`).
- Keep `MIN_W = 0.001`, `np.inf` masking, `float64` weights, and deterministic seed `20270101`.
