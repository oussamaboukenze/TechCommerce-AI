
import urllib.request
import json
import random
import time
import pandas as pd

from collections import Counter
from datetime import datetime, timezone

# Configuration
URL = (
    "https://huggingface.co/datasets/"
    "McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/review_categories/Electronics.jsonl"
)

SAMPLE_SIZE = 200000
SEED = 42

rng = random.Random(SEED)

# Charger les statistiques globales
with open("statistiques_globales.json", encoding="utf-8") as f:
    stats = json.load(f)

# Distribution des notes valides
population = {
    int(float(rating)): count
    for rating, count in stats["ratings"].items()
    if float(rating) in [1, 2, 3, 4, 5]
}

total_valid = sum(population.values())

# Calcul des quotas proportionnels
exact_quotas = {
    rating: SAMPLE_SIZE * count / total_valid
    for rating, count in population.items()
}

quotas = {
    rating: int(value)
    for rating, value in exact_quotas.items()
}

# Ajustement des arrondis
remaining = SAMPLE_SIZE - sum(quotas.values())

order = sorted(
    quotas,
    key=lambda r: exact_quotas[r] - quotas[r],
    reverse=True
)

for rating in order[:remaining]:
    quotas[rating] += 1

print("--- QUOTAS PAR NOTE ---")

for rating in sorted(quotas):
    print(f"{rating} etoile(s) : {quotas[rating]:,}")

# Reservoir pour chaque note
reservoirs = {rating: [] for rating in quotas}
seen = Counter()
global_years = Counter()

total = 0
start = time.time()

print("\nConnexion a Hugging Face...")

with urllib.request.urlopen(URL, timeout=120) as response:

    print("Debut de l'echantillonnage...")

    for line in response:

        if not line.strip():
            continue

        review = json.loads(line)
        total += 1

        rating = review.get("rating")

        if rating not in quotas:
            continue

        rating = int(rating)

        seen[rating] += 1

        # Reservoir Sampling
        reservoir = reservoirs[rating]
        quota = quotas[rating]

        if len(reservoir) < quota:
            reservoir.append(review)

        else:
            j = rng.randrange(seen[rating])

            if j < quota:
                reservoir[j] = review

        if total % 500000 == 0:

            elapsed = (time.time() - start) / 60
            progress = total / stats["total_reviews"] * 100

            print(
                f"{total:,} commentaires parcourus | "
                f"{progress:.2f}% | "
                f"{elapsed:.1f} minutes"
            )

# Verifier que le parcours est complet
if total != stats["total_reviews"]:
    raise RuntimeError(
        f"Parcours incomplet ou source modifiee : {total}"
    )

if dict(seen) != population:
    raise RuntimeError("Distribution source modifiee.")

# Fusionner les reservoirs
sample = []

for rating in sorted(reservoirs):
    sample.extend(reservoirs[rating])

# Melanger les commentaires
rng.shuffle(sample)

df = pd.DataFrame(sample)

if len(df) != SAMPLE_SIZE:
    raise RuntimeError("Taille de l'echantillon incorrecte.")

# Sauvegarder les donnees
df.to_csv(
    "electronics_reviews_stratified_200k.csv",
    index=False,
    encoding="utf-8"
)

# Sauvegarder aussi au format JSONL
with open(
    "electronics_reviews_stratified_200k.jsonl",
    "w",
    encoding="utf-8"
) as f:

    for review in sample:
        f.write(json.dumps(review, ensure_ascii=False) + "\n")

# Comparaison des notes
sample_dist = df["rating"].value_counts(normalize=True) * 100

global_dist = pd.Series({
    rating: count / total_valid * 100
    for rating, count in population.items()
})

comparison = pd.DataFrame({
    "Dataset globale (%)": global_dist,
    "Echantillon (%)": sample_dist
}).sort_index()

comparison["Ecart (points %)"] = (
    comparison["Echantillon (%)"]
    - comparison["Dataset globale (%)"]
)

comparison.to_csv("comparaison_stratifiee_notes.csv")

# Comparaison des annees
years = pd.to_datetime(
    df["timestamp"],
    unit="ms",
    utc=True,
    errors="coerce"
).dt.year

sample_years = years.value_counts(normalize=True) * 100

global_years = pd.Series({
    int(year): count / stats["total_reviews"] * 100
    for year, count in stats["reviews_per_year"].items()
})

comparison_years = pd.DataFrame({
    "Dataset globale (%)": global_years,
    "Echantillon (%)": sample_years
}).fillna(0).sort_index()

comparison_years["Ecart (points %)"] = (
    comparison_years["Echantillon (%)"]
    - comparison_years["Dataset globale (%)"]
)

comparison_years.to_csv("comparaison_stratifiee_annees.csv")

# Resultats
print("\n--- RESULTATS FINAUX ---")
print("Commentaires parcourus :", total)
print("Commentaires selectionnes :", len(df))
print("Produits distincts :", df["parent_asin"].nunique())
print("Clients distincts :", df["user_id"].nunique())
print("Doublons exacts :", df.duplicated(
    subset=["user_id", "asin", "timestamp", "rating", "text", "title"]
).sum())

print("\n--- COMPARAISON DES NOTES ---")
print(comparison.round(4))

print("\n--- COMPARAISON DES ANNEES ---")
print(comparison_years.round(4))

print("\nDuree totale :", round((time.time() - start) / 60, 2))
print("Echantillonnage termine !")
