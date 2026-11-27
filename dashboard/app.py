"""C3.2 - Tableau de bord interactif et inclusif : streamlit run dashboard/app.py"""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

OUT, PAL, CIBLE = config.OUTPUT_DIR, config.PALETTE, config.TARGET
st.set_page_config(page_title="Résiliation clients et marchés", page_icon="📊", layout="wide")


@st.cache_data(ttl=60)
def lire(nom, **kwargs):
    """Lit un fichier de résultats (rafraîchi toutes les 60 s) ; None s'il est absent."""
    chemin = OUT / nom
    return pd.read_csv(chemin, **kwargs) if chemin.exists() else None


def graphique(fig, description, donnees=None):
    """Affiche un graphique accompagné d'une alternative textuelle et des données (accessibilité)."""
    fig.update_layout(font_size=15 if st.session_state.get("grand") else 12)
    st.plotly_chart(fig, width="stretch")
    st.caption(description)
    if donnees is not None:
        with st.expander("Voir les données du graphique"):
            st.dataframe(donnees, width="stretch")


def filtrer(scores, quali):
    """Filtres latéraux sur le niveau de risque et les variables qualitatives."""
    st.sidebar.subheader("Filtres")
    risques = st.sidebar.multiselect("Niveau de risque", ["Faible", "Moyen", "Élevé"], ["Faible", "Moyen", "Élevé"])
    scores = scores[scores["niveau_risque"].isin(risques)]
    for col in quali:
        choix = st.sidebar.multiselect(col, sorted(scores[col].astype(str).unique()))
        if choix:
            scores = scores[scores[col].astype(str).isin(choix)]
    return scores


def vue_manager(scores, quali, comp):
    """KPI, analyse par segment avec drill-down et comparaison des modèles."""
    st.header("Pilotage de la résiliation")
    k = st.columns(4)
    k[0].metric("Clients", f"{len(scores):,}".replace(",", " "))
    k[1].metric("Taux de résiliation observé", f"{100 * scores[CIBLE].mean():.1f} %")
    k[2].metric("Clients à risque élevé", int((scores["niveau_risque"] == "Élevé").sum()))
    if comp is not None:
        r = comp[comp["retenu"]].iloc[0]
        k[3].metric(f"AUC ({r['modele']})", f"{r['AUC_test']:.3f}")

    st.subheader("Taux de résiliation par segment (drill-down)")
    c1, c2, c3 = st.columns(3)
    niv1 = c1.selectbox("Segment", quali)
    taux = scores.groupby(niv1, observed=True)[CIBLE].mean().mul(100).round(1).reset_index()
    graphique(px.bar(taux, x=niv1, y=CIBLE, color_discrete_sequence=PAL, labels={CIBLE: "Taux (%)"}),
              f"Taux de résiliation selon {niv1}. Le plus élevé : {taux.loc[taux[CIBLE].idxmax(), niv1]} "
              f"({taux[CIBLE].max()} %).", taux)
    autres = [q for q in quali if q != niv1]
    if autres:
        modalite = c2.selectbox(f"Détailler la modalité de {niv1}", sorted(scores[niv1].astype(str).unique()))
        niv2 = c3.selectbox("selon", autres)
        sous = scores[scores[niv1].astype(str) == modalite]
        taux2 = sous.groupby(niv2, observed=True)[CIBLE].mean().mul(100).round(1).reset_index()
        graphique(px.bar(taux2, x=niv2, y=CIBLE, color_discrete_sequence=PAL[1:], labels={CIBLE: "Taux (%)"}),
                  f"Pour {niv1} = {modalite}, taux de résiliation selon {niv2}.", taux2)

    graphique(px.histogram(scores, x="proba_resiliation", color="niveau_risque", nbins=40,
                           color_discrete_map={"Faible": PAL[2], "Moyen": PAL[3], "Élevé": PAL[1]}),
              "Distribution des probabilités de résiliation estimées par le modèle retenu.")

    if comp is not None:
        st.subheader("Comparaison des modèles")
        st.dataframe(comp, width="stretch")
        long = comp.melt(id_vars="modele", value_vars=["AUC_test", "F1", "precision", "rappel"])
        graphique(px.bar(long, x="variable", y="value", color="modele", barmode="group", color_discrete_sequence=PAL),
                  "Métriques de performance sur le jeu de test pour chaque modèle.")
    imp = lire("importance_variables.csv")
    if imp is not None:
        graphique(px.bar(imp.head(10), x="importance", y="variable", orientation="h", color_discrete_sequence=PAL),
                  f"Variables les plus explicatives : {', '.join(imp['variable'].head(3))}.")


def vue_conseiller(scores):
    """Liste priorisée des clients à risque, exportable en CSV."""
    st.header("Clients à contacter en priorité")
    n = st.slider("Nombre de clients affichés", 10, 200, 25)
    prio = scores.sort_values("proba_resiliation", ascending=False).head(n)
    st.dataframe(prio, width="stretch")
    st.download_button("Télécharger la liste (CSV)", prio.to_csv(index=False).encode("utf-8"), "clients_prioritaires.csv")


def vue_marches(simple=False):
    """Performance, volatilité, drawdown et corrélations des titres ; version simplifiée pour le client."""
    cours = lire("cours.csv", index_col=0, parse_dates=True)
    if cours is None:
        st.info("Données financières indisponibles : relancez main.py avec une connexion Internet.")
        return
    st.header("Marchés financiers")
    titres = st.multiselect("Titres", list(cours.columns), list(cours.columns)[: 2 if simple else None])
    jours = {"1 mois": 21, "6 mois": 126, "1 an": 252, "Tout": len(cours)}[st.radio("Période", ["1 mois", "6 mois", "1 an", "Tout"], 2, horizontal=True)]
    c = cours[titres].iloc[-jours:]
    if c.empty:
        return
    indicateur = "Performance base 100" if simple else st.radio(
        "Indicateur", ["Performance base 100", "Volatilité 30 j (%)", "Drawdown (%)", "Moyennes mobiles 50/200 j"], horizontal=True)
    if indicateur == "Performance base 100":
        data = 100 * c / c.iloc[0]
    elif indicateur.startswith("Volatilité"):
        data = 100 * cours[titres].pct_change().rolling(30).std().iloc[-jours:] * 252 ** 0.5
    elif indicateur.startswith("Drawdown"):
        data = 100 * (c / c.cummax() - 1)
    else:
        t = titres[0]
        data = pd.DataFrame({t: cours[t], "MM50": cours[t].rolling(50).mean(), "MM200": cours[t].rolling(200).mean()}).iloc[-jours:]
    perf = (100 * (c.iloc[-1] / c.iloc[0] - 1)).round(1)
    graphique(px.line(data, color_discrete_sequence=PAL, labels={"value": indicateur, "variable": "Titre"}),
              "Sur la période : " + " ; ".join(f"{t} {'a progressé' if v >= 0 else 'a reculé'} de {abs(v)} %" for t, v in perf.items()) + ".",
              None if simple else data.tail(20))
    if not simple:
        graphique(px.imshow(c.pct_change().corr().round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1),
                  "Corrélation des rendements journaliers : proche de 1, les titres évoluent ensemble.")
        tab = lire("indicateurs_financiers.csv")
        if tab is not None:
            st.dataframe(tab, width="stretch")


def main():
    """Choix du profil (conseiller, manager, client) et options d'accessibilité."""
    st.sidebar.title("Tableau de bord")
    profil = st.sidebar.radio("Profil", ["Manager", "Conseiller", "Client"])
    st.session_state["grand"] = st.sidebar.toggle("Texte agrandi")
    if st.session_state["grand"]:
        st.markdown("<style>html, body, [class*='css'] {font-size: 1.2rem;}</style>", unsafe_allow_html=True)
    if st.sidebar.button("Actualiser les données"):
        st.cache_data.clear()
        st.rerun()

    if profil == "Client":
        vue_marches(simple=True)
        return
    scores, dico, comp = lire("scores_clients.csv"), lire("dictionnaire_donnees.csv"), lire("comparaison_modeles.csv")
    if scores is None:
        st.warning("Aucun résultat : exécutez d'abord « python main.py ».")
        return
    quali = [v for v, t in zip(dico["variable"], dico["type_statistique"])
             if t.startswith("qualitative") and v != CIBLE and v in scores and scores[v].nunique() <= 15]
    scores = filtrer(scores, quali)
    onglets = st.tabs(["Clients", "Marchés"])
    with onglets[0]:
        vue_manager(scores, quali, comp) if profil == "Manager" else vue_conseiller(scores)
    with onglets[1]:
        vue_marches()


main()
