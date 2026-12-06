import h2o, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from h2o.automl import H2OAutoML
from sklearn.model_selection import train_test_split
h2o.init(url='http://127.0.0.1:54321', start_h2o=False)
df = pd.read_csv('data/transactions.csv')
tr, te = train_test_split(df, test_size=0.25, random_state=42)
htr, hte = h2o.H2OFrame(tr), h2o.H2OFrame(te)
for f in (htr, hte): f['fraude'] = f['fraude'].asfactor()
aml = H2OAutoML(max_models=10, seed=42, exclude_algos=['DeepLearning'], sort_metric='AUC')
aml.train(y='fraude', training_frame=htr)                   # meme recherche qu'au TP 6
xgb = aml.get_best_model(algorithm='xgboost')
if xgb is None:
    print('XGBoost indisponible sur ce serveur H2O. Explication du meilleur GBM.')
    xgb = aml.get_best_model(algorithm='gbm')
print(aml.leaderboard.as_data_frame().to_string(index=False))
print('modele explique :', xgb.model_id)
print(xgb.varimp(use_pandas=True)[['variable', 'scaled_importance']].round(3).to_string(index=False))
cas = h2o.H2OFrame(pd.DataFrame([{'montant': 1800.0, 'anciennete': 30, 'freq_24h': 4, 'nuit': 1}]))
contrib = xgb.predict_contributions(cas).as_data_frame().iloc[0]
print('Mme Benali (log-cote) :', contrib.round(3).to_dict())
from scipy.special import expit
import numpy as np
p = xgb.predict(cas).as_data_frame()['p1'][0]
print(f'log-cote = {contrib.sum():.6f}, sigmoid = {expit(contrib.sum()):.6f}, P(fraude) = {p:.6f}')
np.testing.assert_allclose(expit(contrib.sum()), p, atol=1e-6)
import shap                                       # graphique SHAP depuis les contributions H2O
c = xgb.predict_contributions(hte.drop('fraude')).as_data_frame()
X = te.drop(columns='fraude')
e = shap.Explanation(values=c[X.columns].values, base_values=c['BiasTerm'].values, data=X.values,
                     feature_names=list(X.columns))
shap.plots.beeswarm(e, show=False); plt.savefig('reports/h2o_shap.png', dpi=110, bbox_inches='tight')
print('graphique ecrit')
