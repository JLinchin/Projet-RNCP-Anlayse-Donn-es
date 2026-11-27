"""Paramètres du projet : à adapter au fichier CSV fourni."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "BankChurners.csv"  # sinon le premier CSV de data/ est utilisé
OUTPUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

# Variable cible (résiliation) et modalité correspondant à un client parti
TARGET = "Attrition_Flag"
POSITIVE_LABEL = "Attrited Customer"
# Colonnes à exclure : identifiants et variables pouvant provoquer une fuite de données
DROP_COLS = ["RowNumber", "CustomerId", "Surname", "CLIENTNUM"]
# Variables qualitatives ordinales : {colonne: [modalités dans l'ordre]}
ORDINAL_COLS = {
    "Education_Level": ["Uneducated", "High School", "College", "Graduate", "Post-Graduate", "Doctorate"],
    "Income_Category": ["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +"],
    "Card_Category": ["Blue", "Silver", "Gold", "Platinum"],
}
WINSORISER = False  # True pour borner les valeurs aberrantes (règle de Tukey)

RANDOM_STATE = 42
TEST_SIZE = 0.2
SEUILS_RISQUE = [0, 0.3, 0.6, 1]  # Faible / Moyen / Élevé

# Partie 2 - cotations boursières (Yahoo Finance)
TICKERS = {
    "TSLA": "Tesla",
    "STLAP.PA": "Stellantis",
    "BNP.PA": "BNP Paribas",
    "GLE.PA": "Société Générale",
    "^FCHI": "CAC 40",
}
FIN_START = "2020-01-01"

# Palette Okabe-Ito, lisible par les personnes daltoniennes
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#F0E442", "#000000"]
