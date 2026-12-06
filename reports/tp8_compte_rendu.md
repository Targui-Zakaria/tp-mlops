# TP08 — Appliquer des techniques XAI

## Le dossier de Mme Benali

Le paiement de 1 800 MAD, effectué de nuit par une cliente ayant 30 mois d’ancienneté et quatre transactions sur 24 h, reçoit un score de fraude de **0,8899** avec la forêt du TP3. La valeur de base SHAP est **0,1153**. La nuit (+0,3677) et le montant (+0,3555) expliquent l’essentiel de la hausse, suivis de l’ancienneté (+0,0798). La fréquence réduit légèrement le score (−0,0284). La somme en pleine précision retrouve 0,8899. [Graphique local](shap_benali.png) · [Vérification](tp8/xai_local.log).

**Message à la cliente** — « Votre paiement de 1 800 MAD a été mis en attente pour vérification en raison de son montant et de l’heure tardive. »

**Contrefactuel proposé** — « Si vous le pouvez, réessayez le même paiement en journée ou contactez-nous pour le faire vérifier. »

| Variante testée, à caractéristiques restantes fixes | P(fraude) |
|---|---:|
| Paiement initial | 0,890 |
| Même montant en journée | 0,098 |
| Paiement nocturne de 530 MAD | 0,415 |
| Même paiement avec 92 mois d’ancienneté | 0,397 |

Réessayer en journée est l’action la plus directement accessible. Réduire le montant change l’achat et le seuil de 530 MAD correspond au premier passage sous 0,5 sur une grille de 10 MAD. Atteindre 92 mois d’ancienneté demanderait d’attendre 62 mois. Les variantes décrivent le score de la forêt. [Sortie des contrefactuels](tp8/contrefactuel.log).

## Importance et forme des effets

| Variable | MDI | Baisse du F1 par permutation | Écart type | Moyenne absolue SHAP |
|---|---:|---:|---:|---:|
| Montant | 0,480 | 0,591 | 0,032 | 0,1155 |
| Ancienneté | 0,236 | 0,263 | 0,029 | 0,0578 |
| Fréquence sur 24 h | 0,191 | 0,265 | 0,022 | 0,0555 |
| Nuit | 0,093 | 0,193 | 0,016 | 0,0572 |

Les trois méthodes placent le montant en tête. Le MDI classe ensuite ancienneté, fréquence et nuit. La permutation place fréquence et ancienneté au coude à coude, puis la nuit. SHAP place ancienneté, nuit et fréquence dans cet ordre. Le MDI agrège la baisse d’impureté des divisions sur les données d’entraînement. Une variable binaire offre peu de points de coupure. Mélanger la nuit sur le test désorganise néanmoins les prédictions, d’où une baisse de F1 de 0,193. Les deux nombres ont des unités différentes.

Le PDP du montant va de 0,004 à 0,447. Celui de l’ancienneté va de 0,033 à 0,239, avec un risque globalement décroissant. Les 60 courbes ICE par variable montrent que l’effet varie selon la transaction. Sur le graphique de dépendance SHAP, la contribution du montant tend à croître aux alentours de 1 000 MAD. [PDP et ICE](pdp_ice.png) · [SHAP global](shap_global.png) · [Dépendance du montant](shap_montant.png).

## Stabilité de LIME

| Voisins | Graine | Montant | Nuit | Ancienneté | Fréquence 24 h |
|---:|---:|---:|---:|---:|---:|
| 500 | 0 | +0,459 | +0,244 | −0,007 | −0,035 |
| 500 | 1 | +0,499 | +0,245 | +0,060 | −0,018 |
| 500 | 2 | +0,406 | +0,208 | +0,002 | −0,021 |
| 500 | 3 | +0,384 | +0,192 | +0,015 | −0,028 |
| 500 | 4 | +0,479 | +0,189 | −0,005 | −0,035 |
| 2 000 | 0 | +0,483 | +0,182 | +0,026 | +0,001 |
| 2 000 | 1 | +0,429 | +0,236 | +0,032 | −0,037 |
| 2 000 | 2 | +0,440 | +0,180 | +0,025 | +0,012 |
| 2 000 | 3 | +0,455 | +0,205 | +0,020 | −0,016 |
| 2 000 | 4 | +0,455 | +0,228 | +0,034 | −0,003 |

Le montant et la nuit restent positifs. L’ancienneté change de signe avec 500 voisins. La fréquence change de signe avec 2 000 voisins. Pour communiquer une raison à la cliente, retenir des facteurs qui restent stables avec plusieurs graines et plusieurs tailles de voisinage, puis vérifier la cohérence avec une autre technique. [Journal LIME](tp8/xai_lime.log).

## Fuite et modèles interprétables

Le F1 monte de 0,8636 à **0,9323** lorsque `statut_enquete` entre dans les données. Sa permutation abaisse le F1 de **0,754**, largement devant le montant à 0,285. La hausse motive une vérification de la provenance des entrées. Le résultat de l’enquête, créé ici pour reproduire 97 % des étiquettes en moyenne, devient disponible après la décision de paiement. Sa présence à l’entraînement constitue la fuite. [Journal de la fuite](tp8/fuite.log).

| Modèle | F1 |
|---|---:|
| Forêt aléatoire | 0,8636 |
| Logistique, montant brut | 0,7407 |
| Logistique, log₁₀ du montant | 0,8593 |
| Arbre profondeur 2, 3, 4, 6 et sans limite | 0,2293 / 0,5737 / 0,6063 / 0,7510 / 0,7556 |
| EBM additif | 0,8538 |
| Boosting libre | 0,8390 |
| Boosting monotone | 0,8527 |

La logistique avec log du montant est le premier candidat pour orienter les paiements vers une revue humaine. Elle cède 0,43 point de F1 à la forêt et permet d’auditer directement les coefficients. Une mise en service exige encore de comparer le coût des erreurs, la calibration et les écarts entre groupes sur des données réelles.

L’arbre de profondeur 3 comporte trois règles de fraude. Les seuils qui suivent sont arrondis comme dans la sortie de l’arbre.

1. Montant > 1 505,7 MAD, paiement de jour et ancienneté ≤ 69,5 mois.
2. Montant > 1 505,7 MAD, paiement de nuit et ancienneté ≤ 64 mois.
3. Montant > 1 505,7 MAD, paiement de nuit et ancienneté > 64 mois.

Mme Benali suit la deuxième règle et arrive à la feuille 13, avec P(fraude) = 0,983.

L’EBM donne environ −7,71 + 5,68 + 1,74 + 0,04 + 4,36 = 4,11 en log-cote. La sigmoïde de 4,11 vaut environ 0,984. La courbe du boosting libre remonte près de 45 mois, tandis que la contrainte maintient un risque décroissant avec l’ancienneté. Le substitut de profondeur 3 atteint 92,1 % d’accord global et 56,9 % parmi les fraudes prédites par la forêt. La majorité de décisions légitimes relève l’accord global. À profondeur 5, les accords passent à 95,4 % et 74,6 %. [Arbres et logistique](tp8/lisibles.log) · [EBM et substituts](tp8/ebm_monotonie.log) · [Courbes de monotonie](monotonie.png).

## Équité

| Groupe fictif | Transactions | Taux d’alerte | Fausses alertes sur les légitimes | Rappel sur les fraudes | Fraude observée |
|---|---:|---:|---:|---:|---:|
| A | 805 | 7,83 % | 1,08 % | 84,62 % | 8,07 % |
| B | 445 | 15,06 % | 2,13 % | 85,51 % | 15,51 % |
| Écart B − A | | 7,23 points | 1,05 point | 0,89 point | 7,43 points |

Le groupe B est construit pour être plus présent parmi les clients récents. L’ancienneté utilisée par le modèle sert donc de proxy possible. Le taux de faux positifs compare directement la charge des contrôles pour les transactions légitimes. Suivre aussi le rappel par groupe aide à repérer un déplacement du coût vers les fraudes manquées. Ces résultats concernent le groupe simulé. [Mesures Fairlearn](tp8/equite.json) · [Fiche modèle](../MODEL_CARD.md) · [Run MLflow](http://127.0.0.1:5000/#/experiments/10/runs/e19ac6ffec4e4e528f7c27e06237c7e6).

## Partie B — Orange, H2O et Prefect

Dans Orange, la forêt de 100 arbres utilise 3 750 lignes en apprentissage, tirées de façon stratifiée et reproductible, et 1 250 lignes pour les explications globales. L’importance en baisse d’AUC place le montant (0,275) devant la nuit (0,094), la fréquence (0,083) et l’ancienneté (0,058). Explain Model montre l’influence du montant et la dispersion des contributions. L’ICE centrée augmente globalement avec le montant, avec une dispersion entre transactions. Explain Prediction donne une base de **0,1072** et une prédiction de **0,9148**. Le montant apporte +0,3844 et les deux indicatrices de nuit apportent +0,1843 et +0,1733, soit +0,3576 ensemble. L’écart de score avec Python vient notamment du nombre d’arbres et du découpage. [Workflow](../workflows/explication-tp8.ows) · [Vue du workflow](tp8/orange_workflow.png) · [Importance](tp8/orange_importance.png) · [Explain Model](tp8/orange_modele.png) · [ICE](tp8/orange_ice.png) · [Explain Prediction](tp8/orange_benali.png).

Sur le serveur H2O de ce poste, AutoML a ignoré XGBoost car le moteur est indisponible. L’exercice explique donc le meilleur GBM de la même recherche, `GBM_1_AutoML_1_20261206_161655`. La somme de BiasTerm et des quatre contributions vaut 3,406900 en log-cote. Sa sigmoïde et la prédiction H2O valent toutes deux **0,967919**. Pour comparer les outils, vérifier le modèle, les données de référence, la classe cible et l’unité. Regrouper les deux colonnes « nuit » dans Orange, puis convertir la somme H2O avec la sigmoïde avant de comparer les scores. Les contributions H2O en log-cote se comparent par signe et ordre avec les contributions en probabilité. [Sortie H2O](tp8/h2o_xai.log) · [Graphique SHAP H2O](h2o_shap.png).

Prefect a accepté le modèle normal, dont le montant représente environ **44 %** des importances positives. Le modèle avec fuite a été refusé à cause de `statut_enquete`. Renommer cette variable `montant_verifie` laisse ce nom hors liste. Même s’il était ajouté à la liste, sa part d’environ **63,6 %** (0,754 ÷ 1,186) dépasse le seuil de concentration de 60 %. Les deux contrôles sont désormais exécutés dans le flux du TP7 après la validation F1 et avant la notification. [Acceptation](tp8/prefect_accepte.log) · [Refus](tp8/prefect_refuse.log) · [Flux intégré](tp8/prefect_tp7_integre.log).

## Synthèse — Le même dossier, cinq outils

| Outil | P(fraude) | Deux facteurs en tête | Forme et fidélité de l’explication | Code |
|---|---:|---|---|---|
| Forêt + TreeSHAP | 0,8899 | Nuit +0,3677, montant +0,3555 | Contributions exactes pour la décomposition TreeSHAP en probabilité | Python |
| Forêt + LIME | 0,8899 | Montant ≈ +0,450, nuit ≈ +0,209 | Règles et poids locaux approchés, moyennes sur les dix essais | Python |
| EBM | 0,984 | Montant +5,68, nuit +4,36 | Termes additifs exacts en log-cote | Python |
| Orange Explain | 0,9148 | Montant +0,3844, nuit +0,3576 | Décomposition TreeSHAP en probabilité avec deux indicatrices pour la nuit | Widgets |
| H2O GBM | 0,967919 | Montant +4,407, nuit +3,648 | Décomposition TreeSHAP en log-cote, sigmoïde vérifiée | Python et serveur H2O |

## Reconstituer la décision dans six mois

Il faut conserver les quatre entrées de la transaction, l’identifiant de décision et le seuil appliqué, l’artefact exact de la forêt et son empreinte, la révision DVC des données, les paramètres d’entraînement et les graines, le commit des scripts, les versions de scikit-learn et SHAP, ainsi que le run MLflow lié à la fiche et aux graphiques. La prédiction, la base SHAP et les contributions archivées permettent de vérifier la décision et l’explication client.

## Relancer les exercices

Depuis la racine, utiliser le Python de `.venv` avec SHAP, LIME, InterpretML et Fairlearn. Exécuter les scripts de `src/xai_importance.py` à `src/equite.py`, puis `src/journaliser.py` avec MLflow sur le port 5000. Pour Orange, ouvrir le workflow avec Orange3 et Explain, ou reproduire les captures avec `src/orange_xai.py` et le Python de l’environnement Orange. H2O utilise le port 54321. Préparer le modèle de fuite avec `src/fuite.py`, puis exécuter `src/flow_xai.py` avec les fichiers de fuite pour reproduire le refus Prefect.
