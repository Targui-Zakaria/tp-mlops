# Fiche modèle — Détection de fraude

## Usage prévu

La forêt du TP3 signale une transaction pour revue humaine. Pour le paiement de Mme Benali, le montant et l’heure nocturne sont les deux principaux facteurs qui ont augmenté le score. Une explication et une option de confirmation peuvent accompagner la demande de vérification.

## Usages exclus

Le modèle est exclu de l’octroi de crédit et du blocage définitif automatique d’un paiement. Cette fiche décrit un exercice sur des données synthétiques.

## Données et modèle

Le jeu DVC contient 5 000 transactions simulées, dont environ 11,4 % de fraudes. Le modèle est une forêt aléatoire de 300 arbres, de profondeur maximale 12, entraînée avec la graine 42. Le test contient 1 250 transactions, issues du découpage aléatoire avec la graine 42. Les quatre entrées sont le montant, l’ancienneté, la fréquence des transactions sur 24 heures et l’indicateur de nuit.

## Performances et interprétation

Le test donne un F1 de **0,8636**, une précision de **0,8769** et un rappel de **0,8507**. TreeSHAP décompose le score de la classe fraude. Sur 400 observations de test, l’importance SHAP est la plus forte pour le montant, puis l’ancienneté, la nuit et la fréquence. Le run MLflow `tp8-explicabilite` associe les graphiques, la fiche, les mesures d’équité et les empreintes SHA-256 du modèle et des données.

## Équité

Sur les groupes fictifs du TP, les fausses alertes touchent **1,08 %** des transactions légitimes du groupe A et **2,13 %** de celles du groupe B. L’écart est de **1,05 point**. L’ancienneté sert de proxy possible, car le groupe B est plus fréquent parmi les comptes récents par construction. Le rappel est de 84,62 % pour A et 85,51 % pour B.

## Alternatives mesurées

La régression logistique avec le logarithme du montant atteint **0,8593** de F1. L’EBM additif atteint **0,8538**. Le boosting avec contraintes de monotonie atteint **0,8527**.

## Limites connues

- Les données simulées et le découpage aléatoire laissent ouvertes la généralisation à des transactions réelles, la dérive temporelle et la calibration des probabilités.
- Le seuil de 0,5 traduit un choix d’exercice. Le seuil d’exploitation dépend des coûts métier des fraudes manquées et des vérifications inutiles.
- Les contributions SHAP et les variations contrefactuelles décrivent la réponse du modèle. Une transaction retentée en journée reste susceptible d’être contrôlée.
- Deux contributions LIME changent de signe selon la graine ou la taille du voisinage. Les explications client doivent s’appuyer sur les facteurs stables.
- Le groupe A/B et son lien avec l’ancienneté sont simulés. Les écarts mesurés justifient un audit sur des données adaptées avant tout déploiement.
- Le garde-fou Prefect détecte des variables hors liste et une importance positive dominante. Une fuite répartie entre plusieurs caractéristiques autorisées peut passer ce contrôle. La disponibilité temporelle des entrées doit aussi être vérifiée.

## Revue

Fiche préparée le 6 décembre 2026 pour le TP08. Revue pédagogique proposée le 6 juin 2027, avec validation métier avant déploiement.
