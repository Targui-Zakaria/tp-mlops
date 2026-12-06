import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import mlflow
mlflow.set_tracking_uri('http://127.0.0.1:5000')
mlflow.set_experiment('tp8-explicabilite')
with mlflow.start_run(run_name='xai-foret-v1'):
    for f in ['shap_global.png', 'shap_benali.png', 'shap_montant.png', 'pdp_ice.png', 'monotonie.png']:
        mlflow.log_artifact('reports/' + f, artifact_path='explications')
    metriques = json.loads(Path('reports/metrics.json').read_text(encoding='utf-8'))
    equite = json.loads(Path('reports/tp8/equite.json').read_text(encoding='utf-8'))
    mlflow.log_metrics({**metriques, 'ecart_fausses_alertes': equite['ecarts']['fausses_alertes']})
    mlflow.log_params({
        'modele': 'RandomForestClassifier',
        'modele_sha256': hashlib.sha256(Path('models/model.pkl').read_bytes()).hexdigest(),
        'donnees_sha256': hashlib.sha256(Path('data/transactions.csv').read_bytes()).hexdigest(),
        'graine_decoupage': 42,
        'shap': version('shap'),
        'scikit_learn': version('scikit-learn'),
    })
    mlflow.log_artifact('reports/tp8/equite.json', artifact_path='explications')
    mlflow.log_artifact('MODEL_CARD.md')
    mlflow.set_tag('revue', 'a valider par le metier')
print('explications et fiche modele journalisees')
