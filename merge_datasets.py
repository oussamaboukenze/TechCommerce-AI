
import pandas as pd
import json
import time
import os

start = time.time()

REVIEWS_FILE = "electronics_reviews_stratified_200k.csv"
METADATA_FILE = "electronics_metadata_matched.jsonl"
OUTPUT_FILE = "electronics_merged_200k.csv"

print("1. Chargement des commentaires...")

reviews = pd.read_csv(REVIEWS_FILE)

print("Commentaires :", len(reviews))
print("Produits distincts :", reviews["parent_asin"].nunique())

print("\n2. Chargement des metadonnees...")

metadata = pd.read_json(
    METADATA_FILE,
    lines=True
)

print("Metadonnees :", len(metadata))
print("Colonnes :", len(metadata.columns))

# Eviter les collisions de colonnes
metadata = metadata.drop(
    columns=["title"],
    errors="ignore"
)

print("\n3. Verification des cles...")

reviews["parent_asin"] = reviews["parent_asin"].astype(str)
metadata["parent_asin"] = metadata["parent_asin"].astype(str)

if metadata["parent_asin"].duplicated().any():
    raise ValueError("ASIN dupliques dans les metadonnees.")

print("Cles metadata uniques :", metadata["parent_asin"].nunique())

print("\n4. Fusion des datasets...")

merged = reviews.merge(
    metadata,
    on="parent_asin",
    how="left",
    validate="many_to_one",
    indicator=True
)

# Rapport de correspondance
matched = (merged["_merge"] == "both").sum()
unmatched = (merged["_merge"] == "left_only").sum()

merged = merged.drop(columns=["_merge"])

print("\n===== RESULTATS DE LA FUSION =====")
print("Commentaires initiaux :", len(reviews))
print("Commentaires apres fusion :", len(merged))
print("Commentaires avec metadata :", matched)
print("Commentaires sans metadata :", unmatched)
print(
    "Taux de correspondance :",
    round(matched / len(reviews) * 100, 2),
    "%"
)

# Sauvegarde
print("\n5. Sauvegarde de la dataset fusionnee...")

merged.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)

print("\nFichier cree :", OUTPUT_FILE)
print("Taille :", round(os.path.getsize(OUTPUT_FILE) / 1024**2, 2), "MB")
print("Dimensions :", merged.shape)
print("Duree :", round(time.time() - start, 2), "secondes")

print("\nFusion terminee avec succes !")
