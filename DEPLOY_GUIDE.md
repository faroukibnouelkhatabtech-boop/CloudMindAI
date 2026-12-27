# L3 — Docker, GitHub et cloud gratuitement

Le ZIP L3 est **un dossier public séparé**, prêt pour GitHub, sans modifier le dossier CloudMindAI_L1. Les 84 résultats SMD transmis par le porteur du projet sont intégrés. Pas de fichier .venv, données hôte live, modèles pickle, mot de passe ou données SMD brutes. Il n'est pas nécessaire de recopier les résultats.

## Étape 1 — Après la démonstration L2

Arrêter le dashboard live avec Ctrl+C (dans sa fenêtre PowerShell), puis extraire le ZIP L3 :

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\CloudMindAI_L3_v2.zip" -DestinationPath "$HOME\Documents"
Set-Location "$HOME\Documents\CloudMindAI_Public_v2"
```

## Étape 2 — GitHub (environ 5 à 10 minutes)

- Se connecter sur https://github.com/new.
- Repository name: CloudMindAI (ou autre nom choisi). Visibility: Public.
- Ne pas précréer README, licence ou .gitignore : le dossier local contient déjà le README et .gitignore. Aucune licence n'est imposée au code original ; choisissez-en une si nécessaire.
- Cliquer Create repository. Copier l'URL HTTPS du dépôt.
- Dans PowerShell :

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\PUBLISH_GITHUB.ps1
```

Le script demande l'URL, le nom et l'adresse de commit (utiliser l'adresse noreply fournie dans GitHub Settings > Emails pour ne pas publier son e-mail personnel). Il affiche la liste des fichiers à publier et demande une confirmation. Une fenêtre de connexion GitHub peut s'ouvrir. Ne jamais coller de mot de passe ou de token dans le chat, ni dans le code. En cas de dépôt non vide ou d'erreur de push, ne pas forcer le push.

## Étape 3 — Démo cloud gratuite

- Se connecter sur https://share.streamlit.io/ via GitHub.
- Créer une app à partir du dépôt public créé.
- Branch: main.
- Main file path: dashboard.py.
- Choisir Python 3.11 ou 3.12 si l'interface le propose.
- Déployer. Attendre l'installation.
- Envoyer le lien public réel de démonstration.

Aucune VM Azure ni abonnement cloud payant n'est nécessaire. Les limites et la disponibilité du service restent dépendantes de Streamlit Community Cloud.

## Étape 4 — Docker Compose

Ouvrir Docker Desktop, attendre que le moteur soit prêt. Libérer de la mémoire en fermant les applications non utilisées. Le premier build peut prendre plusieurs minutes selon la connexion.

```powershell
Set-Location "$HOME\Documents\CloudMindAI_Public_v2"
powershell -NoProfile -ExecutionPolicy Bypass -File .\START_DOCKER.ps1
```

Le script vérifie la configuration, crée deux conteneurs et lance le dashboard de rejeu. URL Docker : http://127.0.0.1:8502. API Swagger : http://127.0.0.1:8766/docs.

Capturer la sortie de `docker compose ps` et le dashboard Docker. Pour arrêter :

```powershell
docker compose down
```

**Limite à présenter au jury :** la surveillance live réelle tourne sur Windows ou dans l'environnement Linux distant de Codespaces. Docker et Streamlit Cloud hébergent la démo SMD et le service de consultation des résultats, pas le collecteur Windows. Cette séparation protège les données personnelles et rend la démo publique reproductible.

Ne pas publier le dossier privé CloudMindAI_L1 entier. Utiliser uniquement le nouveau dossier public vérifié.
