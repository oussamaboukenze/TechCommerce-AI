
from datasets import load_dataset
from collections import Counter
from datetime import datetime, timezone
import pandas as pd
import time
import json

URL = (
    "https://huggingface.co/datasets/"
    "McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/review_categories/Electronics.jsonl"
)

print("Connexion a Hugging Face...")

dataset = load_dataset(
    "json",
    data_files=URL,
    split="train",
    streaming=True
)

total = 0
ratings = Counter()
missing = Counter()
years = Counter()
verified = Counter()

total_words = 0
valid_texts = 0

columns = [
    "rating", "title", "text", "images",
    "asin", "parent_asin", "user_id",
    "timestamp", "helpful_vote",
    "verified_purchase"
]

start = time.time()

print("Debut de l'analyse globale...")

for review in dataset:

    total += 1

    # Distribution des notes
    ratings[review.get("rating")] += 1

    # Valeurs manquantes
    for col in columns:
        value = review.get(col)
        if value is None or (
            isinstance(value, str) and not value.strip()
        ):
            missing[col] += 1

    # Achats verifies
    verified[review.get("verified_purchase")] += 1

    # Longueur des commentaires
    text = review.get("text")

    if isinstance(text, str) and text.strip():
        total_words += len(text.split())
        valid_texts += 1

    # Distribution par annee
    timestamp = review.get("timestamp")

    if timestamp is not None:
        try:
            year = datetime.fromtimestamp(
                timestamp / 1000,
                tz=timezone.utc
            ).year
            years[year] += 1
        except (ValueError, OverflowError, OSError, TypeError):
            years["invalide"] += 1

    # Suivi de la progression
    if total % 100000 == 0:
        elapsed = time.time() - start

        print(
            f"{total:,} commentaires analyses | "
            f"{elapsed / 60:.1f} minutes"
        )

if total == 0:
    raise RuntimeError("Aucune donnee recue.")

print("\n--- RESULTATS GLOBAUX ---")
print("Nombre total :", total)

print("\nDistribution des notes :")

global_ratings = {
    rating: count / total * 100
    for rating, count in ratings.items()
    if rating is not None
}

for rating, percentage in sorted(global_ratings.items()):
    print(f"Note {rating} : {percentage:.3f}%")

print("\nValeurs manquantes :")

for col in columns:
    print(f"{col} : {missing[col] / total * 100:.4f}%")

print("\nAchats verifies :")

for value, count in verified.items():
    print(f"{value} : {count / total * 100:.3f}%")

average_words = (
    total_words / valid_texts if valid_texts else 0
)

print("\nLongueur moyenne :", average_words, "mots")

print("\nDistribution par annee :")

for year, count in sorted(years.items(), key=lambda x: str(x[0])):
    print(year, ":", count)

# Comparaison avec notre echantillon
sample = pd.read_csv("electronics_reviews_sample.csv")

sample_ratings = (
    sample["rating"].value_counts(normalize=True) * 100
)

comparison = pd.DataFrame({
    "Dataset global (%)": pd.Series(global_ratings),
    "Echantillon (%)": sample_ratings
}).fillna(0).sort_index()

comparison["Ecart (points %)"] = (
    comparison["Echantillon (%)"]
    - comparison["Dataset global (%)"]
)

print("\n--- COMPARAISON ---")
print(comparison)

comparison.to_csv("comparaison_distributions.csv")

# Sauvegarde des statistiques globales
results = {
    "total_reviews": total,
    "ratings": dict(ratings),
    "missing_values": {
        col: missing[col] for col in columns
    },
    "verified_purchase": {
        str(k): v for k, v in verified.items()
    },
    "reviews_per_year": dict(years),
    "average_words": average_words,
    "duration_minutes": (time.time() - start) / 60
}

with open("statistiques_globales.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

print("\nAnalyse globale terminee !")
print("Resultats sauvegardes.")
