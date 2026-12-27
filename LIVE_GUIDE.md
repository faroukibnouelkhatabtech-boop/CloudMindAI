# CloudMind AI — L2 | Plateforme de monitoring

L2 est un **complément** du dossier L1. Ne pas supprimer, déplacer ou remplacer les données et résultats déjà calculés. Le ZIP L2 contient uniquement de nouveaux fichiers (et le thème Streamlit).

## Installation Windows ultra-simple

**Attendre que L1 affiche FIN DU BENCHMARK et que PowerShell rende la main.** Ne pas installer L2 dans le même environnement Python pendant le benchmark.

Télécharger CloudMindAI_L2.zip dans Téléchargements, puis dans PowerShell :

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\CloudMindAI_L2.zip" -DestinationPath "$HOME\Documents" -Force
Set-Location "$HOME\Documents\CloudMindAI_L1"
powershell -NoProfile -ExecutionPolicy Bypass -File .\START_L2.ps1
```

Le script installe les bibliothèques L2 dans l'environnement virtuel de L1, exécute les tests, lance une API locale et Streamlit. Le navigateur devrait s'ouvrir automatiquement. Sinon :

- Dashboard : http://127.0.0.1:8501
- Documentation interactive API : http://127.0.0.1:8765/docs

## Démonstration live : environ deux minutes de calibration

1. Sélectionner « Monitoring local », garder le PC au repos (ne pas lancer de benchmark pendant la calibration).
2. Attendre les 90 échantillons normaux (~90 secondes), puis « Surveillance active ».
3. Observer CPU, mémoire, débit disque et débit réseau, ainsi que le score et son seuil.
4. Cliquer « Tester une charge CPU ». Le test est volontaire, limité à 20 secondes et douze processus au maximum (75 % des processeurs logiques, plafonnés à douze). Il est désactivé avant la calibration et ne peut pas être relancé pendant son exécution. Aucune écriture disque ni trafic réseau de stress.
5. Observer les éventuelles alertes et contributions, puis l'historique. La détection dépend du comportement de la baseline et de la variation réelle du CPU. **Une charge ne garantit pas automatiquement une alerte ; ne rien inventer.** Si la calibration était perturbée, laisser le PC se stabiliser et recalibrer.
6. Exporter les métriques et alertes en CSV lorsqu'une démonstration pertinente a été observée ; prendre les captures demandées pour le rapport.
7. Arrêter le dashboard avec Ctrl+C dans PowerShell.

## Architecture

- Collecteur local `psutil` : vrais relevés du poste qui exécute l'API ; CPU et RAM en %, variations des compteurs cumulés disque et réseau en MB/s (1 MB = 1 000 000 octets). Si l'OS n'expose pas les compteurs d'I/O, leur débit est à zéro.
- Fréquence ~1 s. Historique de session borné à 1 800 échantillons et 250 alertes en mémoire, exportable. Pas d'historique persistant après un redémarrage.
- Autoencodeur live séparé : fenêtres de 5 échantillons, 4 métriques nommées. Baseline supposée normale, 70 % apprentissage et 30 % calibration chronologiques. Moyenne et écart-type ajustés sur apprentissage seulement, échelles minimales v1.3 (CPU 10 points, RAM 3 points, disque 2 MB/s, réseau 1 MB/s), choisies empiriquement après audit. MSE par fenêtre, perceptron 20→24→6→24→20, AdamW, 25 epochs. Seuil = max(0.5, 98e percentile des erreurs de calibration) ; seuil fixe jusqu'à recalibration. Pas de vérité terrain live en dehors d'une charge volontaire ; ne pas prétendre mesurer un F1 live.
- Contribution par métrique = part de MSE normalisée sur la fenêtre. C'est une attribution au score, pas une cause prouvée.
- FastAPI : GET /health, GET /v1/snapshot, GET /v1/alerts, POST /v1/recalibrate et POST /v1/demo/load. Écoute locale 127.0.0.1 ; les actions POST exigent un en-tête X-CloudMind-Action: local. Ne pas exposer cette API de démonstration sur Internet.
- Streamlit : rafraîchissement toutes les 2 s, métriques/courbes, score, attribution, historique, exports, benchmark et architecture.
- Benchmark scientifique : lecture des 84 évaluations des trois détecteurs (28×3) et de la baseline complémentaire sur 28 machines en v1.3, sinon affichage du pilote réel L1 et signalement explicite.
- Rejeu SMD : données de scores enregistrés sur les 28 machines pour les trois détecteurs ; pilote de secours ; curseur temporel, choix de machine et modèle, annotations, classement des dimensions anonymisées pour les AE. Sur Streamlit Cloud et Docker, mode `CLOUDMIND_MODE=replay` ; aucune collecte de données personnelles, aucun test de charge. Codespaces permet le monitoring Linux distant avec API sur loopback et port du dashboard privé.

## Tests

Le code a été testé dans l'environnement Linux de développement : 10 tests L1, 4 tests L2 (collecteur, entraînement du live AE, attribution et gestion d'alerte, API FastAPI), et tests d'application Streamlit. Le démarrage du serveur Streamlit et la collecte réelle via l'API ont été vérifiés. Le script PowerShell L2 et le rendu final dans un navigateur sur le poste Windows restent à vérifier.

## Prochaines étapes

L3 : architecture Docker Compose, publication GitHub et démo cloud gratuite en mode rejeu (pas de VM Azure). L4 : rapport et slides avec résultats et captures réelles. L5 : préparation orale.

## Validation v1.3 sur Windows (27 décembre 2026)

Après correction empirique des planchers, le test de charge contrôlé de 20 secondes a atteint 93,5 % de CPU. Le ratio score/seuil maximal dans les métriques exportées était de 17,70, avec contribution dominante CPU. Des anomalies mémoire ont encore été observées après la charge. Sur les trois dernières minutes de l'export (179 mesures), aucune anomalie n'a été prédite (ratio maximal 0,79). Cette observation ponctuelle valide le fonctionnement de la démonstration, pas un taux général de faux positifs. Le modèle apprend les écarts à une référence ; une utilisation RAM élevée mais stable peut rester non signalée. Les CSV live contiennent des mesures du poste et ne sont pas publiés.
