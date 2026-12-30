# Tests (`backend/tests/`)

Run all tests:
```powershell
uv run python -m pytest -q
```

Run fast API + SMS + hardening tests:
```powershell
uv run python -m pytest backend/tests/test_hardening.py backend/tests/test_sms_webhook.py backend/tests/test_api_live.py -q
```

## Suites by Area
- **API, Sync, SMS & Hardening:** `test_api.py`, `test_api_live.py`, `test_sms_webhook.py`, `test_hardening.py`, `test_remaining_features.py`, `test_wave2_api_short_turns.py`
- **Offline Router Parity:** `test_router_parity.py`
- **Flood & Ingest:** `test_ingest_flood.py`, `test_track0_flood.py`, `test_track0_origins_fac.py`, `test_track0_limits.py`
- **Graph Engine & Recovery:** `test_smoke_csr.py`, `test_engine_and_recovery.py`, `test_wave1_engine.py`, `test_track2_plan_c.py`
- **Metrics & Analytics:** `test_track1_criticality.py`, `test_track3_crowding.py`, `test_track0_perf_depth.py`, `test_sc1_v2_reconcile.py`
- **Config & End-to-End Slices:** `test_config.py`, `test_slice3.py`, `test_slice4.py`, `test_slice5_e2e.py`, `test_wave2_t21_t24.py`
