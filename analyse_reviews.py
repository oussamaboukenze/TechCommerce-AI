
import pandas as pd

df = pd.read_csv("electronics_reviews_sample.csv")

print("\n--- Dimensions ---")
print(df.shape)

print("\n--- Colonnes ---")
print(df.columns.tolist())

print("\n--- Types de donnees ---")
print(df.dtypes)

print("\n--- Valeurs manquantes (%) ---")
print(df.isnull().mean() * 100)

print("\n--- Distribution des notes (%) ---")
print(df["rating"].value_counts(normalize=True).sort_index() * 100)

print("\n--- Nombre de produits distincts ---")
print(df["parent_asin"].nunique())

print("\n--- Nombre de clients distincts ---")
print(df["user_id"].nunique())

print("\n--- Nombre de doublons ---")
print(df.duplicated().sum())
