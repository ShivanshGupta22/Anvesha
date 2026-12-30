# Start ANVEXA locally (FastAPI serves API, tiles, offline packs, and built frontend/dist)
$ErrorActionPreference = 'Stop'
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..')
Set-Location $RepoRoot

if (-not $env:ANVEXA_ADMIN_TOKEN) {
    $env:ANVEXA_ALLOW_INSECURE_LOCAL_ADMIN = '1'
    Write-Host 'ANVEXA local dev mode enabled (loopback Admin allowed without token).' -ForegroundColor Yellow
}

Write-Host 'Starting ANVEXA at http://127.0.0.1:8000 (Citizen: / | Admin: /admin)...' -ForegroundColor Green
uv run uvicorn anvexa.api.main:app --host 127.0.0.1 --port 8000
