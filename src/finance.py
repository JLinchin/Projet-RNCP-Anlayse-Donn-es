"""Partie 2 - Extraction et analyse des cotations boursières (C3.2, C3.3)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from src.exploration import sauver


def telecharger(tickers=config.TICKERS, debut=config.FIN_START):
    """Télécharge les cours de clôture ajustés depuis Yahoo Finance et les aligne par date."""
    import yfinance as yf
    cours = yf.download(list(tickers), start=debut, auto_adjust=True, progress=False)["Close"]
    cours = cours.rename(columns=tickers).ffill().dropna()
    if cours.empty:
        raise ValueError("Aucune cotation récupérée (connexion ou tickers à vérifier).")
    cours.to_csv(config.OUTPUT_DIR / "cours.csv")
    return cours


def indicateurs(cours):
    """Performances par période, volatilité annualisée, ratio de Sharpe et drawdown maximal."""
    rend = cours.pct_change().dropna()
    tab = pd.DataFrame(index=cours.columns)
    for libelle, n in {"1 mois": 21, "6 mois": 126, "1 an": 252}.items():
        if len(cours) > n:
            tab[f"perf_{libelle}_%"] = 100 * (cours.iloc[-1] / cours.iloc[-n - 1] - 1)
    tab["perf_annee_en_cours_%"] = 100 * (cours.iloc[-1] / cours[cours.index.year == cours.index[-1].year].iloc[0] - 1)
    tab["perf_totale_%"] = 100 * (cours.iloc[-1] / cours.iloc[0] - 1)
    tab["volatilite_annuelle_%"] = 100 * rend.std() * np.sqrt(252)
    tab["sharpe"] = rend.mean() / rend.std() * np.sqrt(252)
    tab["drawdown_max_%"] = 100 * (cours / cours.cummax() - 1).min()
    tab = tab.round(2)
    tab.to_csv(config.OUTPUT_DIR / "indicateurs_financiers.csv", index_label="titre")
    rend.corr().round(3).to_csv(config.OUTPUT_DIR / "correlations_rendements.csv")
    return tab, rend


def graphiques(cours, rend):
    """Performance base 100, volatilité glissante, drawdown et corrélation des rendements."""
    couleurs = config.PALETTE[:len(cours.columns)]
    fig, ax = plt.subplots(figsize=(9, 4))
    (100 * cours / cours.iloc[0]).plot(ax=ax, color=couleurs)
    ax.set(title="Performance comparée (base 100)", ylabel="Base 100", xlabel="")
    sauver(fig, "fin_base100")

    fig, ax = plt.subplots(figsize=(9, 4))
    (100 * rend.rolling(30).std() * np.sqrt(252)).plot(ax=ax, color=couleurs)
    ax.set(title="Volatilité annualisée glissante 30 jours (%)", xlabel="")
    sauver(fig, "fin_volatilite")

    fig, ax = plt.subplots(figsize=(9, 4))
    (100 * (cours / cours.cummax() - 1)).plot(ax=ax, color=couleurs)
    ax.set(title="Drawdown (% depuis le plus haut)", xlabel="")
    sauver(fig, "fin_drawdown")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(rend.corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Corrélation des rendements journaliers")
    sauver(fig, "fin_correlations")


def executer():
    """Enchaîne extraction, indicateurs et graphiques ; renvoie le tableau d'indicateurs."""
    cours = telecharger()
    tab, rend = indicateurs(cours)
    graphiques(cours, rend)
    return tab
