$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Write-Host "Verification de Docker..."
docker info --format "{{.ServerVersion}}"
if ($LASTEXITCODE -ne 0) { throw "Ouvrir Docker Desktop et relancer." }
docker compose config --quiet
if ($LASTEXITCODE -ne 0) { throw "Configuration Docker Compose invalide." }
Write-Host "Construction des deux services (le premier telechargement peut etre long)..."
docker compose up -d --build --wait --wait-timeout 120
if ($LASTEXITCODE -ne 0) { throw "Construction Docker echouee. Envoyer la console." }
docker compose ps
Write-Host "Dashboard Docker : http://127.0.0.1:8502"
Write-Host "API documentation : http://127.0.0.1:8766/docs"
Start-Process "http://127.0.0.1:8502"
