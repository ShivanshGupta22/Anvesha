# Anvexa Shared Contracts (`contracts/`)

**One owner; both frontends import from `contracts/`.**

This directory holds the single canonical interface contract between:
- FastAPI backend (`src/anvexa/api/schemas.py`)
- Offline Web Worker (`frontend/public/worker_router.js`)
- Admin frontend & Citizen frontend (both import shared TypeScript types from `contracts/`)

## Files

| File | Purpose | Source of Truth |
|---|---|---|
| `types.ts` | Canonical TypeScript interfaces matching `src/anvexa/api/schemas.py` + `frontend/src/types.ts` plus additive optional v2 fields for Tracks 0–4 | Hand-maintained in lockstep with `api_schemas.json` |
| `worker_messages.ts` | Typed discriminated unions for Web Worker messages (`loadPack`, `route`, `routeCompare`, `progress`, `error`) + legacy v1 wire types matching current `worker_router.js` | Matches `frontend/public/worker_router.js` + Track 4 additions |
| `api_schemas.json` | JSON Schema Draft 2020-12 bundle generated directly from Pydantic `models_json_schema()` | **Generated** from `src/anvexa/api/schemas.py` — never hand-edit |

## Ownership & Rules

1. **Single owner:** Contract changes are made here first (by the contracts owner or the Track owner touching an API/worker boundary), reviewed against `api_schemas.json`, and then consumed by downstream code.
2. **Both frontends import from `contracts/`:** Neither the Admin frontend nor the Citizen frontend should fork or redeclare API response types or Web Worker message envelopes locally.
3. **Additive-first evolution:** All v2 fields introduced ahead of backend implementation are optional (`?`) so existing pre-v2 endpoints and prebaked JSON remain type-valid during phased rollout.
4. **Zero hand-written schema drift:** Whenever `src/anvexa/api/schemas.py` changes, regenerate `contracts/api_schemas.json` directly from Pydantic (`models_json_schema()`):

   ```powershell
   uv run python -c "
   import json, inspect
   from pathlib import Path
   from pydantic import BaseModel
   from pydantic.json_schema import models_json_schema
   from anvexa.api import schemas

   models = [
       (obj, 'validation')
       for name, obj in inspect.getmembers(schemas, inspect.isclass)
       if issubclass(obj, BaseModel) and obj is not BaseModel and not name.startswith('_')
   ]
   key_map, top_schema = models_json_schema(models, ref_template='#/$defs/{model}')
   doc = {
       '$schema': 'https://json-schema.org/draft/2020-12/schema',
       '$id': 'https://anvexa.local/contracts/api_schemas.json',
       'title': 'Anvexa API Schemas',
       'description': 'Generated directly from src/anvexa/api/schemas.py via Pydantic models_json_schema(). Do not hand-edit.',
       'models': {cls.__name__: ref for (cls, _mode), ref in sorted(key_map.items(), key=lambda x: x[0][0].__name__)},
       '$defs': top_schema.get('$defs', {}),
   }
   Path('contracts/api_schemas.json').write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n', encoding='utf-8')
   "
   ```
5. **No external dependencies in `contracts/*.ts`:** Keep `types.ts` and `worker_messages.ts` free of third-party imports so they type-check cleanly standalone (`cd frontend && npx tsc --noEmit --strict --target ES2022 --lib ES2022 --skipLibCheck ../contracts/types.ts ../contracts/worker_messages.ts`).
6. **Legacy compatibility note:** `frontend/src/` and `frontend/public/worker_router.js` are wired to import/use `contracts/` after Track 0 lands (per W0-3 sequencing). `LegacyWorkerRequest` / `LegacyWorkerResponse` reflect the live v1 `action: 'load' | 'route'` wire format until Track 4 migrates the worker.
