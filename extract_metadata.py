
import urllib.request
import json
import pandas as pd
import time

REVIEWS_FILE = "electronics_reviews_stratified_200k.csv"

URL = (
    "https://huggingface.co/datasets/"
    "McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/meta_categories/meta_Electronics.jsonl"
)

print("Lecture des commentaires...")

reviews = pd.read_csv(REVIEWS_FILE)

# Recuperer les identifiants des produits
product_ids = set(
    reviews["parent_asin"].dropna().astype(str).unique()
)

print("Produits uniques recherches :", len(product_ids))

metadata = []
found_ids = set()

start = time.time()
total = 0

print("\nConnexion a Hugging Face...")

with urllib.request.urlopen(URL, timeout=120) as response:

    print("Debut de l'extraction...")

    for line in response:

        if not line.strip():
            continue

        product = json.loads(line)
        total += 1

        product_id = product.get("parent_asin")

        if product_id in product_ids:
            metadata.append(product)
            found_ids.add(product_id)

        if total % 100000 == 0:
            print(
                f"{total:,} produits parcourus | "
                f"{len(found_ids):,} trouves"
            )

        # Arret si tous les produits sont trouves
        if len(found_ids) == len(product_ids):
            break

# Sauvegarder les metadonnees
with open(
    "electronics_metadata_matched.jsonl",
    "w",
    encoding="utf-8"
) as f:

    for product in metadata:
        f.write(json.dumps(product, ensure_ascii=False) + "\n")

print("\n--- RESULTATS ---")
print("Commentaires :", len(reviews))
print("Produits recherches :", len(product_ids))
print("Produits trouves :", len(found_ids))
print("Produits non trouves :", len(product_ids - found_ids))

print(
    "Taux de correspondance :",
    round(len(found_ids) / len(product_ids) * 100, 2),
    "%"
)

print("Duree :", round((time.time() - start) / 60, 2), "minutes")

print("\nExtraction terminee !")
