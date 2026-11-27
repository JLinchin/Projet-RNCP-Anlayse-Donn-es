"""Réduction de dimension : ACP (non supervisée) et AFD (supervisée par la cible)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

import config
from src.exploration import sauver

PAL = config.PALETTE


def acp(df, quanti, cible):
    """ACP normée : valeurs propres, éboulis, cercle des corrélations et projection des individus."""
    X = StandardScaler().fit_transform(df[quanti])
    pca = PCA().fit(X)
    noms = [f"F{i + 1}" for i in range(pca.n_components_)]
    vp = pd.DataFrame({"axe": noms, "valeur_propre": pca.explained_variance_,
                       "inertie_%": 100 * pca.explained_variance_ratio_,
                       "inertie_cumulee_%": 100 * pca.explained_variance_ratio_.cumsum()}).round(3)
    vp.to_csv(config.OUTPUT_DIR / "acp_valeurs_propres.csv", index=False)
    corr = pd.DataFrame(pca.components_.T * np.sqrt(pca.explained_variance_), index=quanti, columns=noms)
    corr.round(3).to_csv(config.OUTPUT_DIR / "acp_correlations_variables.csv")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(noms, vp["inertie_%"], color=PAL[0])
    ax.plot(noms, vp["inertie_cumulee_%"], color=PAL[1], marker="o", label="Cumul")
    ax.axhline(100 / len(quanti), ls="--", color="grey", label="Critère de Kaiser")
    ax.set(title="Éboulis des valeurs propres", ylabel="% d'inertie")
    ax.legend()
    sauver(fig, "acp_eboulis")
    if len(quanti) < 2:
        return vp

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="grey"))
    for var, (x, y) in corr[["F1", "F2"]].iterrows():
        ax.arrow(0, 0, x, y, color=PAL[0], head_width=0.03)
        ax.text(x * 1.08, y * 1.08, var, fontsize=8)
    ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), title="Cercle des corrélations (F1, F2)",
           xlabel=f"F1 ({vp['inertie_%'][0]:.1f} %)", ylabel=f"F2 ({vp['inertie_%'][1]:.1f} %)")
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(0, color="grey", lw=0.5)
    sauver(fig, "acp_cercle_correlations")

    coords = pca.transform(X)[:, :2]
    idx = np.random.default_rng(config.RANDOM_STATE).choice(len(X), min(len(X), 3000), replace=False)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for classe, couleur in zip((0, 1), PAL):
        m = df[cible].values[idx] == classe
        ax.scatter(coords[idx][m, 0], coords[idx][m, 1], s=8, alpha=0.5, color=couleur, label=f"{cible} = {classe}")
    ax.set(title="Projection des individus (F1, F2)", xlabel="F1", ylabel="F2")
    ax.legend()
    sauver(fig, "acp_individus")
    return vp


def afd(df, quanti, cible):
    """AFD : axe discriminant séparant les classes, coefficients et pouvoir discriminant (CV)."""
    X = StandardScaler().fit_transform(df[quanti])
    y = df[cible]
    lda = LinearDiscriminantAnalysis().fit(X, y)
    coef = pd.Series(lda.scalings_[:, 0], index=quanti, name="coefficient").sort_values(key=abs, ascending=False)
    coef.round(4).to_csv(config.OUTPUT_DIR / "afd_coefficients.csv")
    precision = cross_val_score(LinearDiscriminantAnalysis(), X, y, cv=5).mean()

    scores = lda.transform(X)[:, 0]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for classe, couleur in zip((0, 1), PAL):
        ax.hist(scores[y == classe], bins=40, alpha=0.6, density=True, color=couleur, label=f"{cible} = {classe}")
    ax.set(title=f"Scores discriminants (précision CV = {precision:.2f})", xlabel="Axe discriminant 1")
    ax.legend()
    sauver(fig, "afd_scores")
    return coef, precision
