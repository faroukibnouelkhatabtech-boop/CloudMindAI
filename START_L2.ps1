$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:CLOUDMIND_MODE = "live"
$env:CLOUDMIND_ALLOW_LOAD = "1"
$env:CLOUDMIND_API_URL = "http://127.0.0.1:8765"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Executer START_L1.ps1 avant L2." }
function Check-Exit([string]$Message) {
    if ($LASTEXITCODE -ne 0) { throw "$Message (code $LASTEXITCODE)." }
}
$installed = Join-Path $PSScriptRoot ".venv\cloudmind-l2-ready-1"
if (-not (Test-Path $installed)) {
    Write-Host "[1/3] Installation des bibliotheques L2..."
    & $python -m pip install --disable-pip-version-check -r requirements_ml.txt -r requirements_live.txt
    Check-Exit "Installation L2 echouee"
    New-Item -ItemType File -Path $installed -Force | Out-Null
}
Write-Host "[2/3] Tests du monitoring..."
& $python -m unittest discover -s tests_live -v
Check-Exit "Tests L2 echoues"
Write-Host "[3/3] Lancement API et dashboard..."
New-Item -ItemType Directory -Path logs -Force | Out-Null
$api = $null
try {
    $existing = $null
    try { $existing = Invoke-RestMethod -Uri "http://127.0.0.1:8765/health" -TimeoutSec 1 } catch {}
    if ($existing -and $existing.service -ne "cloudmind-live") { throw "Port 8765 occupe." }
    if (-not $existing) {
        $api = Start-Process -FilePath $python -ArgumentList @("-m","uvicorn","cloudmind.api:app","--host","127.0.0.1","--port","8765") -WorkingDirectory $PSScriptRoot -RedirectStandardOutput "logs\api-out.log" -RedirectStandardError "logs\api-err.log" -PassThru
    }
    $ready = $false
    for ($i=0; $i -lt 30; $i++) {
        try {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:8765/health" -TimeoutSec 1
            if ($r.service -eq "cloudmind-live") { $ready = $true; break }
        } catch {}
        Start-Sleep -Seconds 1
    }
    if (-not $ready) { throw "API non disponible. Consulter logs\api-err.log." }
    Write-Host "API: http://127.0.0.1:8765/docs"
    Write-Host "Dashboard: http://127.0.0.1:8501"
    & $python -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501 --server.headless false
    Check-Exit "Dashboard interrompu"
} finally {
    if ($api -and -not $api.HasExited) { Stop-Process -Id $api.Id -ErrorAction SilentlyContinue }
}
