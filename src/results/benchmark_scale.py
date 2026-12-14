import os
import sys
import time
import pickle
import math
import pandas as pd
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark import SparkFiles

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
cols_usadas = ["first_name", "midl_name", "last_name", "zip_code", "birth_year"]
tamanhos = [10_000, 50_000, 100_000]

print("Lendo subconjunto inicial das bases completas (ncvr_2020.csv e ncvr_2025.csv)...")
df_2020_pool = pd.read_csv(os.path.join(ROOT_DIR, "data", "ncvr_2020.csv"), nrows=300_000, dtype=str).fillna("")
df_2025_pool = pd.read_csv(os.path.join(ROOT_DIR, "data", "ncvr_2025.csv"), nrows=300_000, dtype=str).fillna("")

spark = (
    SparkSession.builder
    .appName("Sparkly-Scalability-Benchmark")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
sc = spark.sparkContext
sc.setLogLevel("ERROR")
sc.addPyFile(os.path.join(SRC_DIR, "pre_processing", "sparkly_tokenizer.py"))
sc.addPyFile(os.path.join(SRC_DIR, "pre_processing", "bm25_index.py"))

resultados = []
k = 10
chunk_size = 500

for n in tamanhos:
    print(f"\n=== BENCHMARK DE ESCALA: N = {n:,} registros ===")
    df_A_sub = df_2020_pool.sample(n=n, random_state=42)

    matches_ids = set(df_A_sub["ncid"]).intersection(set(df_2025_pool["ncid"]))
    df_B_matches = df_2025_pool[df_2025_pool["ncid"].isin(matches_ids)]
    n_ruido = max(0, n - len(df_B_matches))
    df_B_ruido = df_2025_pool[~df_2025_pool["ncid"].isin(matches_ids)].sample(n=n_ruido, random_state=42)
    df_B_sub = pd.concat([df_B_matches, df_B_ruido], ignore_index=True)

    tmp_A = os.path.join(results_dir, f"tmp_A_{n}.csv")
    tmp_B = os.path.join(results_dir, f"tmp_B_{n}.csv")
    df_A_sub.to_csv(tmp_A, index=False)
    df_B_sub.to_csv(tmp_B, index=False)

    df_A_spark = spark.read.csv(tmp_A, header=True, inferSchema=False).na.fill("")
    df_B_spark = spark.read.csv(tmp_B, header=True, inferSchema=False).na.fill("")

    # 1. Indexação
    t0 = time.time()
    def tokenizar_particao_A(iterator):
        from sparkly_tokenizer import get_tokenizer
        tok_fn = get_tokenizer("3gram")
        for row in iterator:
            texto = " ".join(row[c] for c in cols_usadas)
            yield (row["ncid"], tok_fn(texto))

    docs_A = dict(df_A_spark.rdd.mapPartitions(tokenizar_particao_A).collect())
    indice = BM25InvertedIndex(k1=1.2, b=0.75)
    indice.build(docs_A)
    t_index = time.time() - t0

    # 2. Distribuição Share-Nothing via sc.addFile()
    t1 = time.time()
    nome_pkl = f"bm25_index_{n}.pkl"
    caminho_pkl = os.path.join(results_dir, nome_pkl)
    with open(caminho_pkl, "wb") as f:
        pickle.dump(indice, f)
    sc.addFile(caminho_pkl)
    t_broadcast = time.time() - t1

    # 3. Probing distribuído em chunks de 500 tuplas
    t2 = time.time()
    num_particoes = max(1, math.ceil(len(df_B_sub) / chunk_size))
    rdd_B_chunks = df_B_spark.rdd.repartition(num_particoes)

    def make_probe_fn(pkl_filename):
        def probe_particao(iterator):
            from sparkly_tokenizer import get_tokenizer
            caminho_worker = SparkFiles.get(pkl_filename)
            with open(caminho_worker, "rb") as f:
                indice_local = pickle.load(f)
            tok_fn = get_tokenizer("3gram")
            for row in iterator:
                texto_b = " ".join(row[c] for c in cols_usadas)
                tokens_b = tok_fn(texto_b)
                for id_a, _ in indice_local.search_top_k(tokens_b, k=k):
                    yield (id_a, row["ncid"])
        return probe_particao

    candidatos = rdd_B_chunks.mapPartitions(make_probe_fn(nome_pkl)).collect()
    t_probing = time.time() - t2
    t_total = t_index + t_broadcast + t_probing

    # Avaliação
    gold = set(df_A_sub["ncid"]).intersection(set(df_B_sub["ncid"]))
    acertos = {id_a for (id_a, id_b) in candidatos if id_a == id_b and id_a in gold}
    recall = (len(acertos) / len(gold)) * 100
    cssr = len(candidatos) / (len(df_A_sub) * len(df_B_sub))

    resultados.append({
        "Tamanho_Base (N)": n,
        "Pares_Possiveis": len(df_A_sub) * len(df_B_sub),
        "Tempo_Index (s)": round(t_index, 2),
        "Tempo_AddFile (s)": round(t_broadcast, 2),
        "Tempo_Probing (s)": round(t_probing, 2),
        "Tempo_Total (s)": round(t_total, 2),
        "Recall (%)": round(recall, 4),
        "CSSR": round(cssr, 6)
    })

    print(f"Index: {t_index:.2f}s | AddFile: {t_broadcast:.2f}s | Probing: {t_probing:.2f}s | Total: {t_total:.2f}s")
    print(f"Recall: {recall:.4f}% | CSSR: {cssr:.6f}")

    os.remove(tmp_A)
    os.remove(tmp_B)
    os.remove(caminho_pkl)

spark.stop()

df_bench = pd.DataFrame(resultados)
df_bench.to_csv(os.path.join(results_dir, "tabela_escalabilidade.csv"), index=False)

fig, ax1 = plt.subplots()
labels_x = [f"{n//1000}k x {n//1000}k" for n in df_bench["Tamanho_Base (N)"]]

ax1.bar(labels_x, df_bench["Tempo_Index (s)"], width=0.45, color="#1f77b4", label="Indexação + Consolidação (s)")
ax1.bar(labels_x, df_bench["Tempo_Probing (s)"], width=0.45, bottom=df_bench["Tempo_Index (s)"], color="#ff7f0e", label="Probing Distribuído Spark (s)")
ax1.set_xlabel("Escala das Tabelas (|A| x |B|)")
ax1.set_ylabel("Tempo de Execução (segundos)")

for i, row in df_bench.iterrows():
    ax1.annotate(
        f"{row['Tempo_Total (s)']:.1f}s\n(Rec: {row['Recall (%)']:.2f}%)",
        xy=(i, row["Tempo_Total (s)"]),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        fontweight="bold"
    )

ax1.set_ylim(0, df_bench["Tempo_Total (s)"].max() * 1.22)
ax1.legend(loc="upper left")
plt.title("Escalabilidade da Arquitetura Share-Nothing no PySpark (k=10)")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "curva_escalabilidade.png"), dpi=300)
plt.close()

print("\nBenchmark concluído! Tabela e gráfico salvos em 'results/tabela_escalabilidade.csv' e 'results/curva_escalabilidade.png'.")
