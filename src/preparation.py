"""C3.1 - Préparation, typage et contrôle qualité des données."""
import pandas as pd

import config


def trouver_csv(chemin=None):
    """Retourne le CSV à utiliser : argument, config.DATA_PATH ou premier CSV de data/."""
    if chemin:
        return chemin
    if config.DATA_PATH.exists():
        return config.DATA_PATH
    fichiers = sorted(config.DATA_DIR.glob("*.csv"))
    if not fichiers:
        raise FileNotFoundError("Aucun fichier CSV trouvé : déposez-le dans le dossier data/.")
    return fichiers[0]


def charger(chemin=None):
    """Charge le CSV en détectant automatiquement le séparateur."""
    return pd.read_csv(trouver_csv(chemin), sep=None, engine="python")


def type_statistique(serie, nom):
    """Déduit le type statistique d'une variable à partir de son type informatique."""
    if nom in config.ORDINAL_COLS:
        return "qualitative ordinale"
    if serie.nunique(dropna=True) <= 2:
        return "qualitative binaire"
    if pd.api.types.is_integer_dtype(serie):
        return "quantitative discrète"
    if pd.api.types.is_float_dtype(serie):
        return "quantitative continue"
    return "qualitative nominale"


def dictionnaire(df):
    """Construit le dictionnaire des données : types informatique/statistique et qualité."""
    return pd.DataFrame([{
        "variable": col,
        "type_informatique": str(df[col].dtype),
        "type_statistique": type_statistique(df[col], col),
        "manquants": int(df[col].isna().sum()),
        "manquants_%": round(100 * df[col].isna().mean(), 2),
        "modalites_distinctes": int(df[col].nunique()),
        "exemple": df[col].dropna().iloc[0] if df[col].notna().any() else None,
    } for col in df.columns])


def aberrantes(df, colonnes):
    """Détecte les valeurs aberrantes avec la règle de Tukey (1,5 x écart interquartile)."""
    lignes = []
    for col in colonnes:
        q1, q3 = df[col].quantile([0.25, 0.75])
        bas, haut = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n = int(((df[col] < bas) | (df[col] > haut)).sum())
        lignes.append({"variable": col, "borne_basse": bas, "borne_haute": haut,
                       "n_aberrantes": n, "aberrantes_%": round(100 * n / len(df), 2)})
    return pd.DataFrame(lignes)


def variables(dico, cible):
    """Sépare les variables explicatives en quantitatives et qualitatives."""
    d = dico[dico["variable"] != cible]
    quanti = d.loc[d["type_statistique"].str.startswith("quantitative"), "variable"].tolist()
    quali = d.loc[d["type_statistique"].str.startswith("qualitative"), "variable"].tolist()
    return quanti, quali


def preparer(df, cible=config.TARGET):
    """Nettoie les données, encode la cible en 0/1 et journalise chaque étape.
    Sauvegarde les données préparées, le dictionnaire et le journal dans outputs/."""
    if cible not in df.columns:
        raise KeyError(f"Cible '{cible}' absente du CSV. Colonnes disponibles : {list(df.columns)}")
    journal = [f"Chargement : {df.shape[0]} lignes, {df.shape[1]} colonnes."]

    exclues = [c for c in config.DROP_COLS if c in df.columns]
    exclues += [c for c in df.columns if c not in exclues and c != cible
                and df[c].nunique() == len(df) and not pd.api.types.is_float_dtype(df[c])]
    df = df.drop(columns=exclues)
    journal.append(f"Colonnes exclues (identifiants / fuites de données) : {exclues or 'aucune'}.")

    for col in df.select_dtypes(include=["object", "string"]):
        df[col] = df[col].str.strip().replace("", pd.NA)
    n = len(df)
    df = df.drop_duplicates().dropna(subset=[cible]).reset_index(drop=True)
    journal.append(f"Doublons et lignes sans cible supprimés : {n - len(df)}.")

    df[cible] = (df[cible] == config.POSITIVE_LABEL).astype(int)
    if df[cible].nunique() < 2:
        raise ValueError("La cible n'a qu'une classe : vérifiez POSITIVE_LABEL dans config.py.")
    journal.append(f"Cible '{cible}' encodée en 0/1 (1 = {config.POSITIVE_LABEL}) ; "
                   f"taux de résiliation : {100 * df[cible].mean():.1f} %.")

    dico = dictionnaire(df)
    for col in df.select_dtypes(include=["object", "string"]):
        ordre = config.ORDINAL_COLS.get(col)
        df[col] = pd.Categorical(df[col], categories=ordre, ordered=True) if ordre else df[col].astype("category")
    journal.append("Variables texte converties en 'category' ; pour les ordinales, "
                   "les modalités hors de l'ordre déclaré (ex. 'Unknown') sont traitées comme manquantes.")
    manquantes = df.columns[df.isna().any()]
    for col in manquantes:
        numerique = pd.api.types.is_numeric_dtype(df[col])
        valeur = df[col].median() if numerique else df[col].mode()[0]
        df[col] = df[col].fillna(valeur)
        journal.append(f"Imputation de '{col}' par {'la médiane' if numerique else 'le mode'} ({valeur}).")
    if len(manquantes) == 0:
        journal.append("Aucune valeur manquante détectée.")

    quanti, _ = variables(dico, cible)
    tab_aberr = aberrantes(df, quanti)
    tab_aberr.to_csv(config.OUTPUT_DIR / "valeurs_aberrantes.csv", index=False)
    if config.WINSORISER:
        for _, r in tab_aberr.iterrows():
            df[r["variable"]] = df[r["variable"]].clip(r["borne_basse"], r["borne_haute"])
    journal.append(f"Valeurs aberrantes (Tukey) : {int(tab_aberr['n_aberrantes'].sum()) if len(tab_aberr) else 0} "
                   f"détectées, {'bornées' if config.WINSORISER else 'conservées car plausibles métier'}.")

    df.to_csv(config.OUTPUT_DIR / "donnees_preparees.csv", index=False)
    dico.to_csv(config.OUTPUT_DIR / "dictionnaire_donnees.csv", index=False)
    (config.OUTPUT_DIR / "journal_preparation.md").write_text(
        "# Journal de préparation\n\n" + "\n".join(f"- {l}" for l in journal), encoding="utf-8")
    return df, dico, journal
