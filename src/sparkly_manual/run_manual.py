import os
import sys
import time
import pandas as pd

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
from pre_processing.sparkly_tokenizer import get_tokenizer
from pre_processing.bm25_index import BM25InvertedIndex

# 1. O maestro lê os arquivos gerados pelo make_samples.py
df_A = pd.read_csv("data/sample_A.csv", dtype=str).fillna("")
df_B = pd.read_csv("data/sample_B.csv", dtype=str).fillna("")

# 2. O maestro escolhe a ferramenta do tokenizers.py (no Manual, é fixo em 3gram)
tokenizer = get_tokenizer("3gram")
colunas_usadas = ["first_name", "midl_name", "last_name", "zip_code", "birth_year"]

def linha_para_tokens(row) -> list[str]:
    texto_concatenado = " ".join(row[col] for col in colunas_usadas)
    return tokenizer(texto_concatenado)

# 3. Prepara os documentos da Tabela A (já tokenizados em 3-gram) e entrega ao BM25
docs_A = {row["ncid"]: linha_para_tokens(row) for _, row in df_A.iterrows()}

t0 = time.time()
indice = BM25InvertedIndex(k1=1.2, b=0.75)
indice.build(docs_A)
print(f"Índice da Tabela A construído em {time.time() - t0:.2f}s")

# 4. Faz a busca top-k para cada linha da Tabela B
k = 10
candidatos_gerados = []
for _, row in df_B.iterrows():
    tokens_b = linha_para_tokens(row)
    top_k = indice.search_top_k(tokens_b, k=k)
    for id_a, score in top_k:
        candidatos_gerados.append((id_a, row["ncid"]))

# 5. Calcula Recall e CSSR usando o ncid como gabarito
gold_matches = set(df_A["ncid"]).intersection(set(df_B["ncid"]))
acertos = {id_a for (id_a, id_b) in candidatos_gerados if id_a == id_b and id_a in gold_matches}

recall = len(acertos) / len(gold_matches)
cssr = len(candidatos_gerados) / (len(df_A) * len(df_B))

print(f"Total de candidatos: {len(candidatos_gerados)} (de {len(df_A) * len(df_B):,} possíveis)")
print(f"Recall (k={k}): {recall:.4%}")
print(f"CSSR (k={k}): {cssr:.6f}")
