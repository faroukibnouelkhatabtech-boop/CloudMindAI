# CloudMind AI — L1 | Intelligence artificielle

**Projet de fin de module Machine Learning / Deep Learning — M2 Big Data & Cloud Computing**

L'objectif de L1 est de comparer, de manière reproductible, trois détecteurs multivariés d'anomalies de séries temporelles : Isolation Forest, autoencodeur dense, autoencodeur LSTM. C'est le noyau scientifique de CloudMind AI. L1 ne contient pas encore le dashboard, le collecteur live ni le déploiement Docker/cloud (L2 et L3).

## Démarrage express sous Windows

Prérequis déjà vérifiés : Windows, Python **3.11**, Git, Docker Desktop, 16 Go de RAM, Ryzen 7. Pour L1, Docker n'est pas nécessaire : le fermer lorsqu'il n'est pas utilisé libère des ressources.

1. Dézipper le dossier `CloudMindAI_L1` dans Documents.
2. Ouvrir PowerShell.
3. Coller :

```powershell
Set-Location "$HOME\Documents\CloudMindAI_L1"
powershell -NoProfile -ExecutionPolicy Bypass -File .\START_L1.ps1 -Mode full
```

Le script crée un environnement virtuel local, installe les bibliothèques Python et PyTorch CPU (sans droits administrateur), vérifie les tests, télécharge SMD et lance l'évaluation. L'option d'exécution PowerShell ne modifie pas la politique de sécurité permanente de Windows.

**Mode rapide si un premier test local est nécessaire :** remplacer `full` par `pilot` (3 machines). Les paramètres scientifiques restent identiques.

Les téléchargements et résultats sont conservés. En cas d'interruption, relancer la même commande : le système reprend les modèles déjà terminés, si le protocole et les données n'ont pas changé. Ne pas supprimer les dossiers pendant une exécution.

**Quand la console affiche FIN DU BENCHMARK :** transmettre le petit fichier `L1_resultats_full.zip` (ou `L1_resultats_pilot.zip`) situé à la racine du projet. Il contient les chiffres, le protocole, les figures, les empreintes des données et l'environnement. Si une erreur se produit, envoyer le texte de la console à partir de l'erreur.

Le temps dépend du débit Internet et de la machine ; ne pas confondre l'attente du calcul avec le temps de manipulation. Une exécution complète peut être sensiblement plus longue que le pilote.

## Protocole scientifique (figé dans config.json)

- Source : [Server Machine Dataset, dépôt OmniAnomaly](https://github.com/NetManAIOps/OmniAnomaly), 28 machines, 38 variables anonymisées. Référence : Su et al., *Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network*, KDD 2019.
- Le pilote couvre machine-1-1, machine-2-1, machine-3-2. Le mode complet couvre les 28 machines du benchmark officiel. Les modèles sont entraînés **séparément pour chaque machine**. Les données sont téléchargées à la demande et leurs empreintes SHA-256 sont enregistrées.
- Pour chaque machine, le train officiel est découpé chronologiquement : 80 % apprentissage, 20 % calibration. Le test officiel reste indépendant, avec ses étiquettes.
- Le StandardScaler apprend uniquement des 80 % d'apprentissage. Il transforme ensuite calibration et test.
- Les fenêtres temporelles causales ont 30 pas, sans chevauchement entre splits. Un score est attribué à la fin de chaque fenêtre ; les 29 premiers pas du test, qui n'ont pas de fenêtre complète, sont exclus pour tous les modèles.
- Pour accélérer l'apprentissage CPU, utiliser un pas d'échantillonnage de 3 et au plus 6 000 fenêtres représentatives par machine. Les trois modèles reçoivent les mêmes fenêtres; calibration et test utilisent toutes les fenêtres possibles (stride 1).
- Isolation Forest : 100 arbres, score = négatif de `score_samples` (grand = anormal); chaque fenêtre est aplatie.
- Dense AE : 128 → 64 → 32 neurones (latent) → 64 → 128, reconstruction de la fenêtre aplatie.
- LSTM AE : encodeur LSTM 32 unités, latent 16, décodeur LSTM 32 unités, projection vers 38 variables.
- Deep Learning : AdamW, learning rate 0.001, MSE, 8 epochs, batch 256 ; graines 42. Pas de recherche du meilleur F1 sur les étiquettes de test.
- Score AE : MSE moyenne entre entrée et reconstruction sur les dimensions et le temps. Une contribution par dimension est obtenue à partir de la MSE sur les pas temporels; les trois principales contributions sont enregistrées. Ce n'est **pas** une identification causale. Les métriques SMD restent anonymes.
- Seuil : 99e percentile des scores du bloc de calibration, avec décision stricte score > seuil. Le taux de dépassement en calibration est proche de 1 % (sans garantie sur le test). Le choix est a priori identique en principe, sans optimiser les scores sur les labels de test. Aucun réglage ne doit être modifié pour forcer un modèle à gagner.
- Évaluation : précision, rappel, F1 point par point (principal), average precision (AP, résumé de la courbe précision-rappel distinct d'une intégration trapézoïdale), ROC-AUC, F1 ajusté par segments (secondaire), rappel des événements, délai de détection en pas et taux de faux positifs.
- Agrégation : moyenne arithmétique par modèle entre machines (macro), écart-type échantillonnal, nombre de machines. Si une métrique est indéfinie, elle reste vide dans le CSV et est exclue de la moyenne correspondante. Les métriques de point adjustment peuvent surestimer la performance : voir Kim et al., *Towards a Rigorous Evaluation of Time-Series Anomaly Detection*, AAAI 2022, [arXiv:2109.05257](https://arxiv.org/abs/2109.05257).
- Les résultats du pilote sont préliminaires. Ne pas utiliser les performances du pilote pour choisir rétrospectivement les hyperparamètres puis annoncer une validation indépendante sur ces mêmes tests. Les résultats complets réutilisent le protocole figé.

## Livrables et structure

```text
CloudMindAI_L1/
  START_L1.ps1
  README.md
  PROJECT_STATE.md
  requirements_ml.txt
  cloudmind/
    data.py                # acquisition, normalisation, fenêtres
    metrics.py             # calibration et évaluation
    models.py              # Isolation Forest et interface
    neural.py              # architectures PyTorch
    benchmark.py           # pipeline complet
    export_results.py      # archive de résultats
  tests/test_core.py
  reference_results/       # pilote effectué dans l'environnement de développement
  data/                    # généré automatiquement, non fourni
  results/
    full/ ou pilot/
      results.csv          # une ligne par machine/modèle
      summary.csv          # métriques macro et dispersion
      config.json
      environment.json
      data_manifest.json
      scores/              # scores et prédictions horodatés par index
      records/             # métadonnées et pertes d'entraînement
      models/              # checkpoints et scalers
      figures/
```

Les graphiques de scores affichent le rapport score/seuil sur une échelle symétrique-logarithmique pour conserver les pics extrêmes tout en lisant les valeurs proches du seuil. Les scores numériques et les métriques ne sont pas transformés pour l’évaluation.

Les fichiers `joblib` ne doivent être chargés que s'ils proviennent de cette exécution ou d'une source de confiance. En mode L2, les modèles de monitoring CPU/RAM/disque/réseau seront entraînés séparément sur des métriques réelles nommées : il ne faut pas appliquer directement un modèle SMD à 4 métriques locales.

## Exécution Linux / manuelle

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_ml.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
python -m unittest discover -s tests -v
python -m cloudmind.benchmark --mode pilot
python -m cloudmind.benchmark --mode full
python -m cloudmind.export_results --mode full
```

En environnement Windows, le script PowerShell automatise ces étapes. Ne pas publier les données brutes, checkpoints ou identifiants de compte dans le dépôt GitHub sans vérifier leur pertinence et les conditions de redistribution.

## Complément v1.3 : baseline déterministe

Pour apprécier l'apport des architectures apprenantes, un quatrième **mode de comparaison sans entraînement de détecteur** calcule la moyenne des carrés des valeurs standardisées sur les 30 pas et les 38 dimensions de chaque fenêtre (reconstruction nulle). Le scaler est ajusté sur les 80 % initiaux du train officiel ; le seuil est le percentile 99 des scores sur les 20 % restants. Le test officiel est traité de la même manière que les trois modèles ; ses labels n'interviennent que dans l'évaluation. Les 84 empreintes des données sont vérifiées contre le manifeste original.

Les résultats et les moyennes sont dans `public_results/full/baseline/`, séparés des 84 évaluations initiales. La reproduction se fait avec `python -m cloudmind.baseline --data chemin/ServerMachineDataset` (ou un ZIP de ces données). Aucun réentraînement des trois détecteurs n'est requis.

Macro-moyennes de la baseline : AP 0,4700 ; F1 brut 0,2201 ; ROC-AUC 0,8631 ; FPR 0,2034. Sur ce protocole, l'apport du Deep Learning par rapport à cette baseline n'est pas démontré : les autoencodeurs ont une AP légèrement supérieure, mais un F1 brut inférieur. La dérive entre calibration et test, la seule graine et l'absence d'optimisation des hyperparamètres limitent la généralisation. La contribution par erreur de reconstruction n'établit pas de causalité.
