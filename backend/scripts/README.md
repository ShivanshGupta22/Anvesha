# Scripts (`backend/scripts/`)

| Script | Purpose |
|---|---|
| `start_local.ps1` | Starts the local FastAPI server on `http://127.0.0.1:8000` with local dev admin flag |
| `audit_offline.py` | 2× cold headless Chrome offline audit (`--host-resolver-rules`), external URL scan, fresh screenshots in `docs/evidence/` |
| `prebake_presets.py` | Generates prebaked scenario JSONs in `data/presets/<city>/` |
| `export_city_extras.py` | Exports city-specific extras and overlays |
| `export_basemap_roads.py` | Exports basemap road GeoJSON helpers |
| `run_criticality_extras.py` | Computes Monte Carlo & Kendall `tau-b` resilience analytics |
| `run_vertical_slice.py` | Runs end-to-end vertical slice pipeline |
| `profile_baseline.py` | Profiles baseline accessibility metrics |
| `bench_pune.py` | Performance benchmark on Pune snapshot |
| `audit_track0_flood.py` / `audit_track0_origins_fac.py` / `extract_incline_cov.py` | Data quality and OSM tag-coverage audits |
