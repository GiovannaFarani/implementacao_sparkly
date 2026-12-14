import pandas as pd

print("Lendo bases originais...")
df_2020 = pd.read_csv('data/ncvr_2020.csv', dtype=str)
df_2025 = pd.read_csv('data/ncvr_2025.csv', dtype=str)

# Seleciona 10.000 registos aleatórios de 2020 como Tabela A de teste
sample_A = df_2020.sample(n=10000, random_state=42)

# Garante que os matches verdadeiros desses 10.000 estejam presentes em B + 10.000 não-matches
matching_B = df_2025[df_2025['ncid'].isin(sample_A['ncid'])]
non_matching_B = df_2025[~df_2025['ncid'].isin(sample_A['ncid'])].sample(n=10000, random_state=42)
sample_B = pd.concat([matching_B, non_matching_B]).sample(frac=1, random_state=42)

sample_A.to_csv('data/sample_A.csv', index=False)
sample_B.to_csv('data/sample_B.csv', index=False)

gold_sample = set(sample_A['ncid']).intersection(set(sample_B['ncid']))
print(f"Amostra salva! A: {len(sample_A)} linhas | B: {len(sample_B)} linhas | Gold matches: {len(gold_sample)}")