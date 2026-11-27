# Projet d'analyse de données – Bloc 2 (RNCP40875)

Prédiction de la résiliation de clients bancaires, enrichie par des données de marché.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

1. Déposer le fichier CSV dans `data/` (nommé `clients.csv`, sinon le premier CSV du dossier est pris).
2. Ajuster `config.py` : `TARGET`, `POSITIVE_LABEL`, `DROP_COLS`, `ORDINAL_COLS`.
3. Lancer le pipeline puis le tableau de bord :

```bash
python main.py                    # options : --csv chemin.csv --sans-finance
streamlit run dashboard/app.py
```

Exemples de configuration :

| Jeu de données | TARGET | POSITIVE_LABEL | À ajouter dans DROP_COLS / ORDINAL_COLS |
|---|---|---|---|
| Bank Customer Churn (`Churn_Modelling.csv`) | `Exited` | `1` | rien (déjà configuré) |
| Credit Card Customers (`BankChurners.csv`) | `Attrition_Flag` | `"Attrited Customer"` | les deux colonnes `Naive_Bayes_Classifier_...` ; ordinales : `Education_Level`, `Income_Category`, `Card_Category` |

## Structure

```
config.py              paramètres (cible, colonnes, tickers)
main.py                pipeline complet, produit outputs/synthese.md
src/preparation.py     typage, manquants, aberrantes, dictionnaire, journal
src/exploration.py     analyses univariée et bivariée, tests statistiques
src/reduction.py       ACP et AFD
src/modelisation.py    4 modèles, GridSearch, métriques, CO2, scoring
src/finance.py         cotations Yahoo Finance et indicateurs
dashboard/app.py       tableau de bord Streamlit (profils manager, conseiller, client)
outputs/               tableaux CSV, figures PNG, modèle, synthèse
```

## Correspondance avec les compétences

| Compétence | Mise en œuvre | Livrables (`outputs/`) |
|---|---|---|
| C3.1 Préparation | typage informatique et statistique, doublons, imputation, règle de Tukey, journal | `dictionnaire_donnees.csv`, `journal_preparation.md`, `valeurs_aberrantes.csv` |
| C3.3 Exploration | statistiques 1D, histogrammes et boxplots ; Pearson et Spearman, Chi² et V de Cramér, t de Welch et ANOVA ; ACP et AFD | `stats_univariees.csv`, `tests_*.csv`, `acp_*`, `afd_*`, `figures/` |
| C4.2 Modélisation | régression logistique (odds-ratios), arbre de décision, Random Forest, Gradient Boosting | `logistique_odds_ratios.csv`, `scores_clients.csv`, `modele_retenu.joblib` |
| C4.3 Évaluation | AUC, F1, précision, rappel ; CV 5 plis ; écart AUC train/test (surapprentissage) ; temps et CO2 (CodeCarbon) pour le choix du modèle | `comparaison_modeles.csv`, `emissions.csv`, `figures/modeles_*` |
| C3.2 Visualisation | Streamlit : filtres, drill-down, vues par profil, rafraîchissement, palette adaptée aux daltoniens, alternatives textuelles, texte agrandi | `dashboard/app.py` |
| Partie 2 | performances base 100, volatilité, Sharpe, drawdown, moyennes mobiles, corrélations | `indicateurs_financiers.csv`, `figures/fin_*` |
| C4.1 Stratégie | feuille de route ci-dessous, à développer dans le mémoire | `synthese.md` |

## Feuille de route d'intégration de l'IA (C4.1)

| Phase | Durée | Contenu | Indicateurs |
|---|---|---|---|
| 1. Cadrage | 1 mois | validation des cas d'usage avec les métiers, analyse d'impact RGPD et AI Act, choix des seuils de risque | cas d'usage validés |
| 2. Pilote | 3 mois | scoring mensuel sur une agence, actions de rétention décidées par les conseillers (humain dans la boucle) | taux de rétention, temps gagné |
| 3. Industrialisation | 6 mois | intégration au CRM, suivi de la dérive du modèle, réentraînement trimestriel, suivi CO2 | AUC en production, coût et émissions |
| 4. Généralisation | 12 mois | déploiement réseau, formation des conseillers, audit d'équité et d'accessibilité | adoption, satisfaction client |
