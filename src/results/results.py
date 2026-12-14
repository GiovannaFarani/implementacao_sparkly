import os
import sys
import time
import pandas as pd
import matplotlib.pyplot as plt

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from pre_processing.sparkly_tokenizer import get_tokenizer
from pre_processing.bm25_index import BM25InvertedIndex

plt.rcParams.update({
    "figure.figsize": (9, 5),
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11
})

results_dir = os.path.join(ROOT_DIR, "results")
os.makedirs(results_dir, exist_ok=True)

print("Carregando amostras...")
df_A = pd.read_csv(os.path.join(ROOT_DIR, "data", "sample_A.csv"), dtype=str).fillna("")
df_B = pd.read_csv(os.path.join(ROOT_DIR, "data", "sample_B.csv"), dtype=str).fillna("")
gold_matches = set(df_A["ncid"]).intersection(set(df_B["ncid"]))
total_pares_possiveis = len(df_A) * len(df_B)

cols_manual = ["first_name", "midl_name", "last_name", "zip_code", "birth_year"]
config_auto = [
    ("last_name", "3gram"),
    ("midl_name", "3gram"),
    ("first_name", "3gram"),
    ("registr_dt", "3gram"),
    ("birth_year", "3gram"),
]

# ==============================================================================
# EXPERIMENTO 1: Sensibilidade de k (Manual vs. Auto)
# ==============================================================================
print("\n=== EXPERIMENTO 1: Sensibilidade de k (Manual vs. Auto) ===")
valores_k = [1, 5, 10, 20, 50]
k_max = max(valores_k)

tok_3gram = get_tokenizer("3gram")
docs_A_manual = {
    row["ncid"]: tok_3gram(" ".join(row[c] for c in cols_manual))
    for _, row in df_A.iterrows()
}
idx_manual = BM25InvertedIndex(k1=1.2, b=0.75)
idx_manual.build(docs_A_manual)

top50_manual = {}
for _, row in df_B.iterrows():
    q_toks = tok_3gram(" ".join(row[c] for c in cols_manual))
    top50_manual[row["ncid"]] = [doc_id for doc_id, _ in idx_manual.search_top_k(q_toks, k=k_max)]

def tokens_auto(row):
    toks = []
    for col, tname in config_auto:
        raw = get_tokenizer(tname)(row[col])
        toks.extend([f"{col}:{tk}" for tk in raw])
    return toks

docs_A_auto = {row["ncid"]: tokens_auto(row) for _, row in df_A.iterrows()}
idx_auto = BM25InvertedIndex(k1=1.2, b=0.75)
idx_auto.build(docs_A_auto)

top50_auto = {}
for _, row in df_B.iterrows():
    top50_auto[row["ncid"]] = [doc_id for doc_id, _ in idx_auto.search_top_k(tokens_auto(row), k=k_max)]

res_k = []
for k in valores_k:
    cand_m = sum(len(v[:k]) for v in top50_manual.values())
    acertos_m = {id_b for id_b, cands in top50_manual.items() if id_b in gold_matches and id_b in cands[:k]}
    rec_m = (len(acertos_m) / len(gold_matches)) * 100
    cssr_m = cand_m / total_pares_possiveis

    acertos_a = {id_b for id_b, cands in top50_auto.items() if id_b in gold_matches and id_b in cands[:k]}
    rec_a = (len(acertos_a) / len(gold_matches)) * 100

    res_k.append({
        "k": k,
        "Recall_Manual (%)": round(rec_m, 4),
        "Recall_Auto (%)": round(rec_a, 4),
        "CSSR": round(cssr_m, 6)
    })
    print(f"k={k:<2} | Manual Recall: {rec_m:7.4f}% | Auto Recall: {rec_a:7.4f}% | CSSR: {cssr_m:.6f}")

df_res_k = pd.DataFrame(res_k)
df_res_k.to_csv(os.path.join(results_dir, "tabela_sensibilidade_k.csv"), index=False)

fig, ax1 = plt.subplots()
ax1.plot(df_res_k["k"], df_res_k["Recall_Manual (%)"], marker="o", linewidth=2, color="#1f77b4", label="Recall - Sparkly Manual (%)")
ax1.plot(df_res_k["k"], df_res_k["Recall_Auto (%)"], marker="s", linestyle="--", linewidth=2, color="#2ca02c", label="Recall - Sparkly Auto (%)")
ax1.set_xlabel("Tamanho do Top-k (k)")
ax1.set_ylabel("Recall (%)", color="#1f77b4")
ax1.set_ylim(95, 100.3)
ax1.set_xticks(valores_k)

ax2 = ax1.twinx()
ax2.plot(df_res_k["k"], df_res_k["CSSR"] * 100, marker="^", linestyle=":", linewidth=2, color="#d62728", label="CSSR (% do produto cartesiano)")
ax2.set_ylabel("CSSR (%)", color="#d62728")
ax2.grid(False)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
plt.title("Sensibilidade de k: Trade-off entre Recall e CSSR (NCVR)")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "sensibilidade_k.png"), dpi=300)
plt.close()

# ==============================================================================
# EXPERIMENTO 2: Sensibilidade dos Tokenizadores (Seção 4.4 do artigo)
# ==============================================================================
print("\n=== EXPERIMENTO 2: Sensibilidade dos Tokenizadores (k=10) ===")
tokenizadores = ["2gram", "3gram", "4gram", "word"]
res_tok = []

for tname in tokenizadores:
    t0 = time.time()
    tok_fn = get_tokenizer(tname)

    docs_A_t = {
        row["ncid"]: tok_fn(" ".join(row[c] for c in cols_manual))
        for _, row in df_A.iterrows()
    }
    idx_t = BM25InvertedIndex(k1=1.2, b=0.75)
    idx_t.build(docs_A_t)
    t_index = time.time() - t0

    t1 = time.time()
    acertos_t = set()
    for _, row in df_B.iterrows():
        q_toks = tok_fn(" ".join(row[c] for c in cols_manual))
        cands = [doc_id for doc_id, _ in idx_t.search_top_k(q_toks, k=10)]
        if row["ncid"] in gold_matches and row["ncid"] in cands:
            acertos_t.add(row["ncid"])
    t_search = time.time() - t1

    rec_t = (len(acertos_t) / len(gold_matches)) * 100
    tempo_total = t_index + t_search
    res_tok.append({
        "Tokenizador": tname,
        "Recall (%)": round(rec_t, 4),
        "Tempo_Index (s)": round(t_index, 3),
        "Tempo_Busca (s)": round(t_search, 3),
        "Tempo_Total (s)": round(tempo_total, 3)
    })
    print(f"{tname:<6} | Recall: {rec_t:7.4f}% | Index: {t_index:5.2f}s | Busca: {t_search:5.2f}s | Total: {tempo_total:5.2f}s")

df_res_tok = pd.DataFrame(res_tok)
df_res_tok.to_csv(os.path.join(results_dir, "tabela_sensibilidade_tokenizadores.csv"), index=False)

fig, ax1 = plt.subplots()
bars = ax1.bar(df_res_tok["Tokenizador"], df_res_tok["Recall (%)"], width=0.45, color=["#8da0cb", "#1f77b4", "#8da0cb", "#fc8d62"], label="Recall (%)")
ax1.set_ylabel("Recall (%)", color="#1f77b4")
ax1.set_ylim(90, 101)

for bar in bars:
    h = bar.get_height()
    ax1.annotate(f"{h:.2f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontweight="bold")

ax2 = ax1.twinx()
ax2.plot(df_res_tok["Tokenizador"], df_res_tok["Tempo_Total (s)"], color="#d62728", marker="o", linewidth=2.5, label="Tempo Total (s)")
ax2.set_ylabel("Tempo Total (segundos)", color="#d62728")
ax2.grid(False)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left")
plt.title("Análise de Sensibilidade: Tokenizadores (k=10)")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "sensibilidade_tokenizadores.png"), dpi=300)
plt.close()

print("\nConcluído! Tabelas (.csv) e gráficos (.png) salvos na pasta 'results/'.")
