import os
import sys
import time
import pandas as pd

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
from pre_processing.sparkly_tokenizer import get_tokenizer
from pre_processing.bm25_index import BM25InvertedIndex
from sparkly_auto.auto_selector import SparklyAutoSelector


# 1. Lê as bases de amostra
df_A = pd.read_csv("data/sample_A.csv", dtype=str).fillna("")
df_B = pd.read_csv("data/sample_B.csv", dtype=str).fillna("")

# 2. Define as colunas candidatas disponíveis (todas exceto o gabarito ncid)
colunas_candidatas = [c for c in df_A.columns if c != "ncid"]

t0 = time.time()
selector = SparklyAutoSelector(
    candidate_cols=colunas_candidatas,
    tokenizers_list=["3gram", "word"],
    sample_queries=400,
    k_eval=10
)

# 3. O Sparkly Auto escolhe sozinho a melhor combinação (coluna, tokenizador)
melhor_config = selector.select_best_config(df_A, df_B, alpha=0.05)
print(f"\n>>> Configuração vencedora escolhida pelo Sparkly Auto ({time.time() - t0:.2f}s):")
for col, tok in melhor_config:
    print(f"    - {col} ({tok})")

# 4. Constrói o índice final da Tabela A usando a configuração escolhida
tok_funcs = {t: get_tokenizer(t) for t in ["3gram", "word"]}

def linha_para_tokens_auto(row) -> list[str]:
    tokens = []
    for col, tok_name in melhor_config:
        raw_tokens = tok_funcs[tok_name](row[col])
        tokens.extend([f"{col}:{tk}" for tk in raw_tokens])
    return tokens

docs_A = {row["ncid"]: linha_para_tokens_auto(row) for _, row in df_A.iterrows()}

t1 = time.time()
indice = BM25InvertedIndex(k1=1.2, b=0.75)
indice.build(docs_A)
print(f"\nÍndice final construído em {time.time() - t1:.2f}s")

# 5. Faz a busca top-k para toda a Tabela B
k = 10
candidatos_gerados = []
for _, row in df_B.iterrows():
    tokens_b = linha_para_tokens_auto(row)
    top_k = indice.search_top_k(tokens_b, k=k)
    for id_a, score in top_k:
        candidatos_gerados.append((id_a, row["ncid"]))

# 6. Calcula Recall e CSSR para comparar com o Sparkly Manual
gold_matches = set(df_A["ncid"]).intersection(set(df_B["ncid"]))
acertos = {id_a for (id_a, id_b) in candidatos_gerados if id_a == id_b and id_a in gold_matches}

recall = len(acertos) / len(gold_matches)
cssr = len(candidatos_gerados) / (len(df_A) * len(df_B))

print(f"Total de candidatos: {len(candidatos_gerados)} (de {len(df_A) * len(df_B):,} possíveis)")
print(f"Recall Auto (k={k}): {recall:.4%}")
print(f"CSSR Auto (k={k}): {cssr:.6f}")
