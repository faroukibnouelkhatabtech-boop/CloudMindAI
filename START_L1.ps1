param(
    [ValidateSet("pilot", "full")][string]$Mode = "pilot",
    [ValidateRange(1, 16)][int]$Threads = 4
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "$Threads"
$env:MKL_NUM_THREADS = "$Threads"
$env:OPENBLAS_NUM_THREADS = "$Threads"
function Check-Exit([string]$Message) {
    if ($LASTEXITCODE -ne 0) { throw "$Message (code $LASTEXITCODE)." }
}
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "[1/4] Creation de l'environnement Python 3.11..."
    & py -3.11 -m venv ".venv"
    Check-Exit "Creation de l'environnement impossible"
}
Write-Host "[2/4] Verification des bibliotheques..."
$installed = Join-Path $PSScriptRoot ".venv\cloudmind-l1-ready-1"
if (-not (Test-Path $installed)) {
    & $python -m pip install --disable-pip-version-check -r requirements_ml.txt
    Check-Exit "Installation des bibliotheques echouee"
    & $python -m pip install --disable-pip-version-check --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1+cpu"
    Check-Exit "Installation PyTorch CPU echouee"
    & $python -c "import torch, numpy, sklearn, pandas, matplotlib; print('PyTorch:', torch.__version__)"
    Check-Exit "Verification Python echouee"
    New-Item -ItemType File -Path $installed -Force | Out-Null
}
Write-Host "[3/4] Tests automatiques..."
& $python -m unittest discover -s tests -v
Check-Exit "Tests echoues"
Write-Host "[4/4] Benchmark SMD ($Mode)..."
& $python -m cloudmind.benchmark --mode $Mode --threads $Threads
Check-Exit "Benchmark echoue"
Write-Host "TERMINE. Consultez results\$Mode\results.csv et summary.csv"
& $python -m cloudmind.export_results --mode $Mode
Check-Exit "Export des resultats echoue"
Write-Host "Envoyez L1_resultats_$Mode.zip a votre assistant."
