# Journal de préparation

- Chargement : 10127 lignes, 21 colonnes.
- Colonnes exclues (identifiants / fuites de données) : ['CLIENTNUM'].
- Doublons et lignes sans cible supprimés : 0.
- Cible 'Attrition_Flag' encodée en 0/1 (1 = Attrited Customer) ; taux de résiliation : 16.1 %.
- Variables texte converties en 'category' ; pour les ordinales, les modalités hors de l'ordre déclaré (ex. 'Unknown') sont traitées comme manquantes.
- Imputation de 'Education_Level' par le mode (Graduate).
- Imputation de 'Income_Category' par le mode (Less than $40K).
- Valeurs aberrantes (Tukey) : 4984 détectées, conservées car plausibles métier.