# Validation L3

- Le benchmark intégral a réussi sur Windows : 28 machines × 3 modèles = 84 évaluations. Les moyennes de summary.csv ont été recalculées depuis results.csv.
- Sur Windows, 10 tests scientifiques et 4 tests du monitoring sont passés ; le dashboard local affiche les quatre métriques et la calibration.
- Le déclenchement en charge a été confirmé sur Windows : test CPU de 20 secondes, capture de 88,2 % de CPU avec alerte CPU, et export de neuf alertes dont une CPU avec un ratio score/seuil de 87,17. Les autres alertes de mémoire peuvent traduire une dérive de la baseline, sans preuve de panne.
- Dans l'environnement de développement, l'API de consultation retourne les 84 résultats et les trois moyennes ; les endpoints live ne sont pas exposés.
- Streamlit AppTest a vérifié le rejeu public par défaut et la page du benchmark complet.
- La structure YAML de Compose a été contrôlée. Le moteur Docker n'étant pas disponible dans l'environnement de développement, le build et le démarrage des conteneurs doivent être confirmés sous Windows.
- GitHub et Streamlit Community Cloud restent à publier et vérifier sur les comptes du porteur du projet.

Les conteneurs et la démo publique sont en mode rejeu, et non en surveillance d'une VM cloud. Les données du PC ne sont pas exportées.
