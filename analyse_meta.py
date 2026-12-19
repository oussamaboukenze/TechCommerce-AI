
import urllib.request
import json
import time
import math
from collections import Counter

URL = (
    "https://huggingface.co/datasets/"
    "McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/meta_categories/meta_Electronics.jsonl"
)

columns = [
    "main_category", "title", "average_rating",
    "rating_number", "features", "description",
    "price", "images", "videos", "store",
    "categories", "details", "parent_asin",
    "bought_together", "subtitle", "author"
]

total = 0
missing = Counter()
categories = Counter()
subcategories = Counter()
price_ranges = Counter()

with_images = 0
with_main_image = 0
valid_prices = 0
total_price = 0
min_price = float("inf")
max_price = 0

start = time.time()

print("Connexion a Hugging Face...")

with urllib.request.urlopen(URL, timeout=120) as response:

    print("Debut de l'analyse globale...")

    for line in response:

        if not line.strip():
            continue

        product = json.loads(line)
        total += 1

        # Valeurs manquantes et structures vides
        for col in columns:
            value = product.get(col)

            if (
                value is None
                or value == []
                or value == {}
                or (
                    isinstance(value, str)
                    and not value.strip()
                )
            ):
                missing[col] += 1

        # Categories
        cats = product.get("categories")

        if isinstance(cats, list) and cats:

            categories[str(cats[0])] += 1

            if len(cats) > 1:
                subcategories[str(cats[1])] += 1

        # Analyse des prix
        price = product.get("price")

        if (
            isinstance(price, (int, float))
            and not isinstance(price, bool)
            and math.isfinite(price)
            and price >= 0
        ):
            valid_prices += 1
            total_price += price

            min_price = min(min_price, price)
            max_price = max(max_price, price)

            if price < 25:
                price_ranges["0-25"] += 1
            elif price < 50:
                price_ranges["25-50"] += 1
            elif price < 100:
                price_ranges["50-100"] += 1
            elif price < 250:
                price_ranges["100-250"] += 1
            elif price < 500:
                price_ranges["250-500"] += 1
            else:
                price_ranges["500+"] += 1

        # Disponibilite des URLs d'images
        images = product.get("images")

        if isinstance(images, list):

            available = [
                img for img in images
                if isinstance(img, dict)
                and (
                    img.get("large")
                    or img.get("hi_res")
                    or img.get("thumb")
                )
            ]

            if available:
                with_images += 1

            if any(
                img.get("variant") == "MAIN"
                for img in available
            ):
                with_main_image += 1

        # Progression
        if total % 10000 == 0:
            elapsed = (time.time() - start) / 60

            print(
                f"{total:,} produits analyses | "
                f"{elapsed:.1f} minutes"
            )

if total == 0:
    raise RuntimeError("Aucun produit recu.")

print("\n--- RESULTATS GLOBAUX ---")
print("Nombre de produits :", total)

print("\n--- Valeurs manquantes ou vides ---")

for col in columns:
    print(f"{col} : {missing[col] / total * 100:.2f}%")

print("\n--- Sous-categories principales ---")

for category, count in subcategories.most_common(20):
    print(category, ":", count)

print("\n--- Analyse des prix ---")

print("Prix valides :", valid_prices)

if valid_prices:
    print("Prix moyen :", total_price / valid_prices)
    print("Prix minimum :", min_price)
    print("Prix maximum :", max_price)

print("Tranches de prix :", dict(price_ranges))

print("\n--- Images ---")
print("Produits avec URL image :", with_images)
print("Produits avec URL image MAIN :", with_main_image)

results = {
    "total_products": total,
    "missing_or_empty": {
        col: missing[col] for col in columns
    },
    "categories": dict(categories),
    "subcategories": dict(subcategories),
    "valid_prices": valid_prices,
    "average_price": (
        total_price / valid_prices
        if valid_prices else None
    ),
    "min_price": min_price if valid_prices else None,
    "max_price": max_price if valid_prices else None,
    "price_ranges": dict(price_ranges),
    "products_with_image_url": with_images,
    "products_with_main_image_url": with_main_image,
    "duration_minutes": (time.time() - start) / 60
}

with open(
    "statistiques_globales_meta.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

print("\nAnalyse globale terminee !")
