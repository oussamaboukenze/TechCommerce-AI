
import json
import pandas as pd

file_path = "electronics_metadata_matched.jsonl"

data = []

with open(file_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            data.append(json.loads(line))

df = pd.DataFrame(data)

print("\n===== METADATA QUALITY REPORT =====")

print("\n1. Dataset shape:")
print(df.shape)

print("\n2. Columns:")
print(df.columns.tolist())

print("\n3. Missing values:")
print(df.isnull().sum())

print("\n4. Duplicate ASIN:")
print(df["parent_asin"].duplicated().sum())

print("\n5. Unique products:")
print(df["parent_asin"].nunique())

print("\n6. Price statistics:")
print(df["price"].describe())

print("\n7. Rating statistics:")
print(df["average_rating"].describe())

print("\n8. Categories:")
print(df["main_category"].value_counts().head(10))

print("\n9. Sample products:")
print(df[["title", "price", "average_rating"]].head())

print("\n===== END OF REPORT =====")
