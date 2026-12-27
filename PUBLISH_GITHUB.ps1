$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
function Check-Exit([string]$Message) {
    if ($LASTEXITCODE -ne 0) { throw "$Message (code $LASTEXITCODE)." }
}
Write-Host "Publication du dossier public prepare. Il ne contient pas de donnees privees."
$repo = (Read-Host "Colle l'URL HTTPS de ton depot GitHub vide (https://github.com/TON-NOM/CloudMindAI.git)").Trim()
if ($repo -notmatch '^https://github\.com/[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+(\.git)?/?$') { throw "URL GitHub non valide." }
$repo = $repo.TrimEnd('/')
if (-not $repo.EndsWith('.git')) { $repo += '.git' }
if (-not (Test-Path ".git")) {
    git init -b main
    Check-Exit "Initialisation Git impossible"
}
$name = Read-Host "Nom d'auteur du commit (par ex. votre nom GitHub)"
$email = Read-Host "Adresse de commit GitHub (adresse noreply recommandee dans Settings > Emails)"
if ([string]::IsNullOrWhiteSpace($name) -or $email -notmatch '^[^\s@]+@[^\s@]+\.[^\s@]+$') { throw "Nom ou adresse de commit invalide." }
git config user.name "$name"
Check-Exit "Configuration Git impossible"
git config user.email "$email"
Check-Exit "Configuration Git impossible"
$remotes = @(git remote)
Check-Exit "Lecture des remotes impossible"
if ($remotes -contains "origin") {
    $existing = git remote get-url origin
    Check-Exit "Lecture de origin impossible"
    if ($existing.TrimEnd('/') -ne $repo) { throw "Un autre origin existe. Arret sans remplacement." }
} else {
    git remote add origin $repo
    Check-Exit "Ajout du depot impossible"
}
git add --all
Check-Exit "Ajout des fichiers impossible"
git status --short
$result = Read-Host "Confirmer la publication des fichiers affiches dans ce depot PUBLIC (taper OUI)"
if ($result -ne "OUI") { Write-Host "Publication annulee."; exit 0 }
git diff --cached --quiet
if ($LASTEXITCODE -eq 1) {
    git commit -m "CloudMind AI: reproducible monitoring and SMD benchmark"
    Check-Exit "Commit impossible"
} elseif ($LASTEXITCODE -ne 0) { throw "Erreur Git." }
git push -u origin main
Check-Exit "Publication impossible. Envoyer le message d'erreur."
Write-Host "Depot publie : $repo"
