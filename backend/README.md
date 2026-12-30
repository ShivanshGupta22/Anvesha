# ANVEXA Backend (`backend/`)

All Python backend, simulation engine, configuration, CLI scripts, and automated tests live here.

| Folder | Purpose | Guide |
|---|---|---|
| [`src/anvexa/`](src/anvexa/) | **FastAPI API & Engine** — server, httpSMS gateway, CSR graph router, flood HAND model, metrics, recovery optimizer | [src/anvexa/README.md](src/anvexa/README.md) |
| [`config/`](config/) | **City profiles & assumptions** (`pune.yaml`, `surat.yaml`, `assumptions.default.json`) | [config/README.md](config/README.md) |
| [`scripts/`](scripts/) | **CLI tools & audits** — local launcher, offline Chrome audit, preset baker, benchmarks, exports | [scripts/README.md](scripts/README.md) |
| [`tests/`](tests/) | **Automated test suites** — API, hardening, SMS webhook, router parity, flood, engine, recovery | [tests/README.md](tests/README.md) |

## Quick Commands (run from repo root)

```powershell
# Start FastAPI server (serves API, tiles, phone packs, and built frontend/dist)
.\backend\scripts\start_local.ps1

# Run full test suite
uv run python -m pytest -q

# Run offline Chrome verification audit
uv run python backend/scripts/audit_offline.py
```

> Shared data (`data/`, gitignored), TypeScript contracts (`contracts/`), documentation (`docs/`), and Python project config (`pyproject.toml`, `uv.lock`, `.venv/`) remain at the repository root.
