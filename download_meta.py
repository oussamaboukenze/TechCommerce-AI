
import urllib.request
import json
import pandas as pd

URL = (
    "https://huggingface.co/datasets/"
    "McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/meta_categories/meta_Electronics.jsonl"
)

products = []
LIMIT = 1000

print("Connexion a Hugging Face...")

with urllib.request.urlopen(URL, timeout=120) as response:

    print("Streaming des metadonnees...")

    for line in response:

        if not line.strip():
            continue

        product = json.loads(line)
        products.append(product)

        if len(products) % 100 == 0:
            print(f"{len(products)}/{LIMIT} produits recuperes")

        if len(products) >= LIMIT:
            break

df = pd.DataFrame(products)

# Sauvegarde en conservant la structure JSON originale
with open(
    "electronics_meta_sample.jsonl",
    "w",
    encoding="utf-8"
) as f:
    for product in products:
        f.write(json.dumps(product, ensure_ascii=False) + "\n")

print("\n--- Dimensions ---")
print(df.shape)

print("\n--- Colonnes ---")
print(df.columns.tolist())

print("\n--- Types de donnees ---")
print(df.dtypes)

print("\n--- Valeurs manquantes (%) ---")
print(df.isnull().mean() * 100)

print("\n--- Exemple de produit ---")
print(json.dumps(products[0], indent=2, ensure_ascii=False))

print("\nTelechargement termine !")
