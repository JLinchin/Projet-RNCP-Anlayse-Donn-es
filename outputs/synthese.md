# Synthèse des résultats

## Préparation (C3.1)
- Chargement : 10127 lignes, 21 colonnes.
- Colonnes exclues (identifiants / fuites de données) : ['CLIENTNUM'].
- Doublons et lignes sans cible supprimés : 0.
- Cible 'Attrition_Flag' encodée en 0/1 (1 = Attrited Customer) ; taux de résiliation : 16.1 %.
- Variables texte converties en 'category' ; pour les ordinales, les modalités hors de l'ordre déclaré (ex. 'Unknown') sont traitées comme manquantes.
- Imputation de 'Education_Level' par le mode (Graduate).
- Imputation de 'Income_Category' par le mode (Less than $40K).
- Valeurs aberrantes (Tukey) : 4984 détectées, conservées car plausibles métier.

## Réduction de dimension
- ACP : F1 + F2 = 33.0 % de l'inertie.
- AFD : précision en validation croisée = 0.860.

## Modèles (C4.2, C4.3)
| modele                |   AUC_cv |   AUC_train |   AUC_test |     F1 |   precision |   rappel |   accuracy |   temps_s |   CO2_g |   ecart_surapprentissage | retenu   |
|:----------------------|---------:|------------:|-----------:|-------:|------------:|---------:|-----------:|----------:|--------:|-------------------------:|:---------|
| Régression logistique |   0.9264 |      0.9285 |     0.92   | 0.6411 |      0.5256 |   0.8215 |     0.8524 |    4.2571 |  0.0057 |                   0.0085 | False    |
| Arbre de décision     |   0.9508 |      0.9643 |     0.9429 | 0.7286 |      0.6157 |   0.8923 |     0.8934 |    0.5925 |  0.0008 |                   0.0214 | False    |
| Random Forest         |   0.9885 |      1      |     0.986  | 0.8645 |      0.8554 |   0.8738 |     0.9561 |    5.8746 |  0.0083 |                   0.014  | False    |
| Gradient Boosting     |   0.9936 |      1      |     0.9934 | 0.898  |      0.8886 |   0.9077 |     0.9669 |    3.4265 |  0.0045 |                   0.0066 | True     |

Modèle retenu : **Gradient Boosting** (meilleur AUC sans surapprentissage, puis le plus sobre).