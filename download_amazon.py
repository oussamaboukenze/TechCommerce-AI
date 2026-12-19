
from datasets import load_dataset
import pandas as pd

url = (
    "https://huggingface.co/datasets/"
    "McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/review_categories/Electronics.jsonl"
)

print("Connexion a Hugging Face...")

dataset = load_dataset(
    "json",
    data_files=url,
    split="train",
    streaming=True
)

print("Recuperation des commentaires...")

reviews = []

for i, review in enumerate(dataset.take(100000), start=1):
    reviews.append(review)

    if i % 10000 == 0:
        print(f"{i}/100000 commentaires recuperes")

df = pd.DataFrame(reviews)

df.to_csv(
    "electronics_reviews_sample.csv",
    index=False,
    encoding="utf-8"
)

print("Telechargement termine !")
print("Dimensions :", df.shape)
print("Colonnes :", df.columns.tolist())
print(df.head())
