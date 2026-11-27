"""C3.3 - Analyse exploratoire : univariée (1D) et bivariée (2D)."""
import itertools
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

import config

PAL = config.PALETTE


def sauver(fig, nom):
    """Enregistre une figure dans outputs/figures puis la ferme."""
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / (re.sub(r"[^\w-]+", "_", nom) + ".png"), dpi=110)
    plt.close(fig)


def univariee(df, quanti, quali):
    """Statistiques descriptives, histogrammes, boxplots et tableaux de fréquences."""
    desc = df[quanti].describe().T
    desc["mediane"] = df[quanti].median()
    desc["variance"] = df[quanti].var()
    desc["asymetrie"] = df[quanti].skew()
    desc["aplatissement"] = df[quanti].kurt()
    desc.round(3).to_csv(config.OUTPUT_DIR / "stats_univariees.csv")

    for col in quanti:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
        ax1.hist(df[col], bins=30, color=PAL[0], edgecolor="white")
        ax1.set(title=f"Distribution de {col}", xlabel=col, ylabel="Effectif")
        ax2.boxplot(df[col], vert=False)
        ax2.set(title=f"Boîte à moustaches de {col}", xlabel=col)
        sauver(fig, f"uni_{col}")

    frequences = []
    for col in quali:
        f = df[col].value_counts(normalize=True).mul(100).round(2)
        frequences.append(pd.DataFrame({"variable": col, "modalite": f.index.astype(str), "frequence_%": f.values}))
        fig, ax = plt.subplots(figsize=(6, 3.5))
        f.head(20).plot.bar(ax=ax, color=PAL[0])
        ax.set(title=f"Répartition de {col}", ylabel="%", xlabel="")
        sauver(fig, f"uni_{col}")
    if frequences:
        pd.concat(frequences).to_csv(config.OUTPUT_DIR / "frequences_qualitatives.csv", index=False)
    return desc


def cramer_v(table):
    """V de Cramér : intensité de la liaison entre deux variables qualitatives (0 à 1)."""
    chi2 = stats.chi2_contingency(table)[0]
    return np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))


def bivariee(df, quanti, quali, cible):
    """Corrélations, Chi², t-test/ANOVA et graphiques croisés avec la cible.
    Les variables qualitatives à plus de 30 modalités sont écartées des tests."""
    quali = [c for c in quali if 2 <= df[c].nunique() <= 30]
    num = quanti + [cible]
    for methode in ("pearson", "spearman"):
        corr = df[num].corr(method=methode)
        corr.round(3).to_csv(config.OUTPUT_DIR / f"correlations_{methode}.csv")
        fig, ax = plt.subplots(figsize=(2 + 0.7 * len(num), 1.5 + 0.6 * len(num)))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
        ax.set_title(f"Corrélations de {methode.capitalize()}")
        sauver(fig, f"bi_correlations_{methode}")

    chi2 = []
    for a, b in itertools.combinations(quali + [cible], 2):
        table = pd.crosstab(df[a], df[b])
        stat, p, ddl, _ = stats.chi2_contingency(table)
        chi2.append({"variable_1": a, "variable_2": b, "chi2": stat, "ddl": ddl, "p_value": p,
                     "V_cramer": cramer_v(table), "dependance_5%": p < 0.05})
    tab_chi2 = pd.DataFrame(chi2).round(4)
    tab_chi2.to_csv(config.OUTPUT_DIR / "tests_chi2.csv", index=False)

    moyennes = []
    for q, g in itertools.product(quanti, quali + [cible]):
        groupes = [s.values for _, s in df.groupby(g, observed=True)[q]]
        if len(groupes) == 2:
            stat, p = stats.ttest_ind(*groupes, equal_var=False)
            test = "t de Welch"
        else:
            stat, p = stats.f_oneway(*groupes)
            test = "ANOVA"
        moyennes.append({"quantitative": q, "qualitative": g, "test": test, "statistique": stat,
                         "p_value": p, "difference_significative_5%": p < 0.05})
    tab_moy = pd.DataFrame(moyennes).round(4)
    tab_moy.to_csv(config.OUTPUT_DIR / "tests_moyennes.csv", index=False)

    for q in quanti:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.boxplot(data=df, x=cible, y=q, hue=cible, palette=PAL[:2], legend=False, ax=ax)
        ax.set(title=f"{q} selon {cible}")
        sauver(fig, f"bi_{q}_vs_cible")
    for c in quali:
        croise = pd.crosstab(df[c], df[cible], normalize="index").mul(100)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        croise.head(20).plot.bar(stacked=True, color=PAL[:2], ax=ax, rot=0)
        ax.set(title=f"{cible} selon {c} (%)", ylabel="%", xlabel="")
        ax.legend(title=cible, bbox_to_anchor=(1, 1))
        sauver(fig, f"bi_{c}_vs_cible")

    if len(quanti) >= 2:
        corr = df[quanti].corr().abs().where(~np.eye(len(quanti), dtype=bool))
        a, b = corr.stack().idxmax()
        ech = df.sample(min(len(df), 2000), random_state=config.RANDOM_STATE)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=ech, x=a, y=b, hue=cible, palette=PAL[:2], alpha=0.6, ax=ax)
        ax.set_title(f"Nuage de points {a} / {b} (paire la plus corrélée)")
        sauver(fig, "bi_nuage_points")
    return tab_chi2, tab_moy
