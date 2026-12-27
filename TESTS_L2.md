# Validation technique L2

Exécution Linux avec Python 3.12, PyTorch CPU 2.9.1, Streamlit 1.51.0, Plotly 6.3.1. Windows cible : Python 3.11.

| Vérification | Résultat |
|---|---|
| Tests L1 (10) | réussis dans l'environnement de développement ; confirmés sur Windows par capture utilisateur |
| Tests L2 (4) | réussis |
| Collecte hôte réelle | vérifiée |
| Autoencodeur live, alerte CPU sur séries synthétiques et attribution | vérifiés |
| API FastAPI (santé, collecte, validation, actions protégées) | vérifiée |
| Serveur Streamlit HTTP | démarrage et endpoint de santé vérifiés |
| Streamlit AppTest : live via API réelle, historique, SMD et architecture | réussis |
| Script de charge CPU (1 seconde, un processus) | exécuté |
| Navigateur graphique | non vérifié : moteur Chromium absent |
| PowerShell Windows L2 | à vérifier chez l'utilisateur |
| Alerte pendant une charge réelle sur le PC utilisateur | à démontrer |

Extrait du test final L2 :

```
test_api ... ok
test_host_collector ... ok
test_live_model_and_explanation ... ok
test_monitor_flow ... ok
Ran 4 tests in 4.151s
OK
```

Les tests de fonctionnement ne constituent pas une preuve de performance statistique du modèle live. Les relevés SMD et les relevés hôte sont des domaines distincts.
