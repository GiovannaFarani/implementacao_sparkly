import os
import sys
import time
import pickle
import math
from pyspark.sql import SparkSession
from pyspark import SparkFiles

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from pre_processing.sparkly_tokenizer import get_tokenizer
from pre_processing.bm25_index import BM25InvertedIndex

spark = (
    SparkSession.builder
    .appName("Sparkly-ShareNothing-Distributed")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
sc = spark.sparkContext
sc.setLogLevel("ERROR")

sc.addPyFile(os.path.join(SRC_DIR, "pre_processing", "sparkly_tokenizer.py"))
sc.addPyFile(os.path.join(SRC_DIR, "pre_processing", "bm25_index.py"))

print("=== ARQUITETURA DISTRIBUÍDA SHARE-NOTHING NO PYSPARK ===")
t_inicio = time.time()

df_A_spark = spark.read.csv(os.path.join(ROOT_DIR, "data", "sample_A.csv"), header=True, inferSchema=False).na.fill("")
df_B_spark = spark.read.csv(os.path.join(ROOT_DIR, "data", "sample_B.csv"), header=True, inferSchema=False).na.fill("")

cols_usadas = ["first_name", "midl_name", "last_name", "zip_code", "birth_year"]

# ETAPA 1: Tokenização paralela nos Workers + Consolidação no Driver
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
print(f"[1/3] Índice consolidado no Driver ({len(docs_A)} docs) em {time.time() - t0:.2f}s")

# ETAPA 2: Distribuição Share-Nothing via SparkContext.addFile()
t1 = time.time()
results_dir = os.path.join(ROOT_DIR, "results")
os.makedirs(results_dir, exist_ok=True)
