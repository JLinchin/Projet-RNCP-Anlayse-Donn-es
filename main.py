"""Pipeline complet : python main.py [--csv chemin] [--sans-finance]"""
import argparse

import config
from src import exploration, modelisation, preparation, reduction


def synthese(df, journal, vp, precision_afd, comp, retenu, tab_fin):
    """Rédige outputs/synthese.md, base chiffrée pour le mémoire."""
    lignes = ["# Synthèse des résultats", "", "## Préparation (C3.1)", *[f"- {l}" for l in journal], "",
              "## Réduction de dimension", f"- ACP : F1 + F2 = {vp['inertie_cumulee_%'].iloc[min(1, len(vp) - 1)]:.1f} % de l'inertie.",
              f"- AFD : précision en validation croisée = {precision_afd:.3f}.", "",
              "## Modèles (C4.2, C4.3)", comp.drop(columns=["parametres"]).to_markdown(index=False), "",
              f"Modèle retenu : **{retenu}** (meilleur AUC sans surapprentissage, puis le plus sobre)."]
    if tab_fin is not None:
        lignes += ["", "## Marchés financiers (Partie 2)", tab_fin.to_markdown()]
    (config.OUTPUT_DIR / "synthese.md").write_text("\n".join(lignes), encoding="utf-8")


def main():
    """Exécute toutes les étapes du projet et enregistre les résultats dans outputs/."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Chemin du fichier CSV (par défaut : dossier data/)")
    parser.add_argument("--sans-finance", action="store_true")
    args = parser.parse_args()
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    cible = config.TARGET

    print("1. Préparation des données (C3.1)")
    df, dico, journal = preparation.preparer(preparation.charger(args.csv), cible)
    quanti, quali = preparation.variables(dico, cible)
    print(f"   {len(df)} individus | quantitatives : {quanti} | qualitatives : {quali}")

    print("2. Analyse exploratoire univariée et bivariée (C3.3)")
    exploration.univariee(df, quanti, quali)
    exploration.bivariee(df, quanti, quali, cible)

    print("3. Réduction de dimension (ACP / AFD)")
    vp = reduction.acp(df, quanti, cible)
    _, precision_afd = reduction.afd(df, quanti, cible)

    print("4. Modélisation et évaluation (C4.2, C4.3)")
    comp, retenu, _ = modelisation.comparer(df, cible)
    print(comp[["modele", "AUC_test", "F1", "rappel", "ecart_surapprentissage", "temps_s", "CO2_g"]].to_string(index=False))
    print(f"   Modèle retenu : {retenu}")

    tab_fin = None
    if not args.sans_finance:
        print("5. Données financières (Partie 2)")
        try:
            from src import finance
            tab_fin = finance.executer()
        except Exception as e:
            print(f"   Étape ignorée : {e}")

    synthese(df, journal, vp, precision_afd, comp, retenu, tab_fin)
    print(f"\nRésultats dans {config.OUTPUT_DIR}\nTableau de bord : streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
