"""C4.2 / C4.3 - Modèles prédictifs de résiliation, comparaison et écoresponsabilité."""
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config
from src.exploration import sauver

RS = config.RANDOM_STATE
MODELES = {
    "Régression logistique": (LogisticRegression(max_iter=2000, class_weight="balanced"),
                              {"clf__C": [0.01, 0.1, 1, 10]}),
    "Arbre de décision": (DecisionTreeClassifier(class_weight="balanced", random_state=RS),
                          {"clf__max_depth": [3, 5, 8, None], "clf__min_samples_leaf": [1, 20]}),
    "Random Forest": (RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RS, n_jobs=-1),
                      {"clf__max_depth": [6, 12, None], "clf__min_samples_leaf": [1, 5]}),
    "Gradient Boosting": (HistGradientBoostingClassifier(class_weight="balanced", random_state=RS),
                          {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3, None]}),
}


def preprocesseur(X):
    """Standardise les variables numériques et encode les qualitatives (one-hot ou ordinal)."""
    num = X.select_dtypes(include="number").columns.tolist()
    ordi = [c for c in X.columns if c in config.ORDINAL_COLS]
    nom = [c for c in X.columns if c not in num + ordi]
    etapes = [("num", StandardScaler(), num), ("nom", OneHotEncoder(handle_unknown="ignore"), nom)]
    if ordi:
        etapes.append(("ord", OrdinalEncoder(categories=[config.ORDINAL_COLS[c] for c in ordi],
                                             handle_unknown="use_encoded_value", unknown_value=-1), ordi))
    return ColumnTransformer(etapes, sparse_threshold=0)


def mesurer(fonction):
    """Exécute une fonction en mesurant sa durée (s) et ses émissions (g CO2e via CodeCarbon)."""
    try:
        from codecarbon import OfflineEmissionsTracker
        tracker = OfflineEmissionsTracker(country_iso_code="FRA", log_level="error", output_dir=str(config.OUTPUT_DIR))
        tracker.start()
    except Exception:
        tracker = None
    debut = time.perf_counter()
    resultat = fonction()
    duree = time.perf_counter() - debut
    kg = tracker.stop() if tracker else None
    return resultat, duree, kg * 1000 if kg is not None else np.nan


def choisir(comp):
    """Meilleur AUC test parmi les modèles peu surappris (écart ≤ 0,05) ;
    à 0,005 près, le modèle le plus sobre (CO2 ou temps) est préféré."""
    ok = comp[comp["ecart_surapprentissage"] <= 0.05]
    ok = ok if len(ok) else comp
    proches = ok[ok["AUC_test"] >= ok["AUC_test"].max() - 0.005]
    critere = "CO2_g" if proches["CO2_g"].notna().all() else "temps_s"
    return proches.sort_values(critere).iloc[0]["modele"]


def comparer(df, cible):
    """Entraîne et optimise chaque modèle (GridSearch, CV 5 plis), puis compare les métriques."""
    X, y = df.drop(columns=[cible]), df[cible]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=RS)
    cv = StratifiedKFold(5, shuffle=True, random_state=RS)
    lignes, modeles = [], {}
    for nom, (clf, grille) in MODELES.items():
        print(f"   - {nom}")
        gs = GridSearchCV(Pipeline([("prep", preprocesseur(X_tr)), ("clf", clf)]), grille,
                          cv=cv, scoring="roc_auc", n_jobs=-1)
        gs, duree, co2 = mesurer(lambda: gs.fit(X_tr, y_tr))
        m = gs.best_estimator_
        p_tr, p_te = m.predict_proba(X_tr)[:, 1], m.predict_proba(X_te)[:, 1]
        pred = (p_te >= 0.5).astype(int)
        lignes.append({"modele": nom, "parametres": str(gs.best_params_), "AUC_cv": gs.best_score_,
                       "AUC_train": roc_auc_score(y_tr, p_tr), "AUC_test": roc_auc_score(y_te, p_te),
                       "F1": f1_score(y_te, pred), "precision": precision_score(y_te, pred, zero_division=0),
                       "rappel": recall_score(y_te, pred), "accuracy": accuracy_score(y_te, pred),
                       "temps_s": duree, "CO2_g": co2})
        lignes[-1]["ecart_surapprentissage"] = lignes[-1]["AUC_train"] - lignes[-1]["AUC_test"]
        modeles[nom] = m

    comp = pd.DataFrame(lignes).round(4)
    retenu = choisir(comp)
    comp["retenu"] = comp["modele"] == retenu
    comp.to_csv(config.OUTPUT_DIR / "comparaison_modeles.csv", index=False)
    graphiques(modeles, comp, retenu, X_te, y_te)
    importance = interpreter(modeles, retenu, X_te, y_te)
    scorer(modeles[retenu], X, y, X_te.index)
    joblib.dump(modeles[retenu], config.OUTPUT_DIR / "modele_retenu.joblib")
    return comp, retenu, importance


def graphiques(modeles, comp, retenu, X_te, y_te):
    """Courbes ROC, AUC train/test (surapprentissage) et matrice de confusion du modèle retenu."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for (nom, m), couleur in zip(modeles.items(), config.PALETTE):
        fpr, tpr, _ = roc_curve(y_te, m.predict_proba(X_te)[:, 1])
        ax.plot(fpr, tpr, color=couleur, label=f"{nom} (AUC = {roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(title="Courbes ROC (jeu de test)", xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs")
    ax.legend()
    sauver(fig, "modeles_roc")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    comp.set_index("modele")[["AUC_train", "AUC_test"]].plot.bar(color=config.PALETTE[:2], ax=ax, rot=0)
    ax.set(title="AUC entraînement vs test (contrôle du surapprentissage)", ylim=(0.5, 1), xlabel="")
    sauver(fig, "modeles_surapprentissage")

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(modeles[retenu], X_te, y_te, cmap="Blues", ax=ax)
    ax.set_title(f"Matrice de confusion - {retenu}")
    sauver(fig, "modeles_confusion")


def interpreter(modeles, retenu, X_te, y_te):
    """Importance par permutation du modèle retenu et odds-ratios de la régression logistique."""
    r = permutation_importance(modeles[retenu], X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=RS, n_jobs=-1)
    imp = pd.DataFrame({"variable": X_te.columns, "importance": r.importances_mean,
                        "ecart_type": r.importances_std}).sort_values("importance", ascending=False)
    imp.round(4).to_csv(config.OUTPUT_DIR / "importance_variables.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 0.4 * len(imp) + 1))
    ax.barh(imp["variable"][::-1], imp["importance"][::-1], color=config.PALETTE[0])
    ax.set(title=f"Importance des variables ({retenu})", xlabel="Baisse d'AUC si permutée")
    sauver(fig, "modeles_importance")

    logit = modeles["Régression logistique"]
    noms = logit.named_steps["prep"].get_feature_names_out()
    coef = logit.named_steps["clf"].coef_[0]
    pd.DataFrame({"variable": noms, "coefficient": coef, "odds_ratio": np.exp(coef)}).sort_values(
        "coefficient", key=abs, ascending=False).round(4).to_csv(config.OUTPUT_DIR / "logistique_odds_ratios.csv", index=False)
    return imp


def scorer(modele, X, y, index_test):
    """Calcule la probabilité de résiliation de chaque client et son niveau de risque."""
    scores = X.copy()
    scores[config.TARGET] = y
    scores["proba_resiliation"] = modele.predict_proba(X)[:, 1].round(4)
    scores["niveau_risque"] = pd.cut(scores["proba_resiliation"], config.SEUILS_RISQUE,
                                     labels=["Faible", "Moyen", "Élevé"], include_lowest=True)
    scores["jeu"] = np.where(scores.index.isin(index_test), "test", "entraînement")
    scores.to_csv(config.OUTPUT_DIR / "scores_clients.csv", index_label="id_client")
