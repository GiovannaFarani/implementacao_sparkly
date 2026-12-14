import pandas as pd

df_2020 = pd.read_csv('data/ncvr_2020.csv', dtype=str)
df_2025 = pd.read_csv('data/ncvr_2025.csv', dtype=str)

print("Total de linhas em 2020:", len(df_2020))
print("Total de linhas em 2025:", len(df_2025))
print("IDs únicos em 2020:", df_2020['ncid'].nunique())
print("IDs únicos em 2025:", df_2025['ncid'].nunique())

gold_ids = set(df_2020['ncid'].dropna()).intersection(set(df_2025['ncid'].dropna()))
print("Total de pares verdadeiros (|G|):", len(gold_ids))