cat << 'EOF' > README.md
# Sparkly — Bloqueio Distribuído e Automático para Entity Resolution

Implementação e avaliação experimental do framework **Sparkly** (*Top-k TF/IDF / Okapi BM25 Blocking for Entity Resolution*) aplicado à resolução de entidades em larga escala sobre os registros eleitorais da Carolina do Norte (*North Carolina Voter Registration — NCVR*).

Projeto desenvolvido no âmbito de **Iniciação Científica (PIBIC / FAPESB)** no Instituto de Computação da **Universidade Federal da Bahia (UFBA)**.

---

## Visão Geral

A etapa de bloqueio (*blocking*) reduz o espaço de comparação quadrático ($\vert{}A\vert{} \times \vert{}B\vert{}$) da resolução de entidades selecionando apenas pares de registros com alta probabilidade de correspondência. Este repositório implementa e compara três frentes principais:

1. **Sparkly Manual (`src/sparkly_manual/`):** Bloqueio baseado em índice invertido **Okapi BM25** ($k_1 = 1.2$, $b = 0.75$) utilizando atributos textuais fixos (`first_name`, `midl_name`, `last_name`, `zip_code`, `birth_year`) e tokenização por *3-grams*.
2. **Sparkly Auto (`src/sparkly_auto/`):** Seleção automática não supervisionada dos melhores pares `(atributo, tokenizador)` via otimização gulosa guiada pela métrica **meanAUC** e critério de parada estatístico baseado no **teste dos postos sinalizados de Wilcoxon** ($p < 0.05$).
3. **Arquitetura Distribuída Share-Nothing (`src/pre_processing/run_spark_distributed.py`):** Execução paralela em **PySpark** com tokenização distribuída via `mapPartitions`, consolidação do índice no *Driver*, difusão aos *Workers* via `SparkContext.addFile()` e *probing* paralelo em *chunks* de ~500 tuplas.

---

## Estrutura do Repositório

```text
implementacao_sparkly/
├── data/
│   ├── sample_A.csv                      # Amostra estratificada da base 2020 (10.000 registros)
│   └── sample_B.csv                      # Amostra estratificada da base 2025 (19.773 registros)
├── results/
│   ├── curva_escalabilidade.png          # Gráfico de desempenho distribuído (10k, 50k, 100k)
│   ├── sensibilidade_k.png               # Trade-off entre Recall e CSSR (Manual vs. Auto)
│   ├── sensibilidade_tokenizadores.png   # Comparação entre 2-gram, 3-gram, 4-gram e word
│   ├── tabela_escalabilidade.csv
│   ├── tabela_sensibilidade_k.csv
│   └── tabela_sensibilidade_tokenizadores.csv
├── src/
│   ├── pre_processing/
│   │   ├── bm25_index.py                 # Motor de indexação e busca Top-k Okapi BM25
│   │   ├── check_data.py                 # Inspeção inicial de esquema e cobertura das bases
│   │   ├── make_samples.py               # Geração das amostras estratificadas sample_A e sample_B
│   │   ├── run_spark_distributed.py      # Pipeline distribuído Share-Nothing no PySpark
│   │   └── sparkly_tokenizer.py          # Tokenizadores configuráveis (2gram, 3gram, 4gram, word)
│   ├── sparkly_manual/
│   │   └── run_manual.py                 # Execução do baseline Sparkly Manual
│   ├── sparkly_auto/
│   │   ├── auto_selector.py              # Otimizador automático (meanAUC + teste de Wilcoxon)
│   │   └── run_auto.py                   # Execução do pipeline Sparkly Auto
│   └── results/
│       ├── benchmark_scale.py            # Benchmark de escalabilidade no PySpark
│       └── results.py                    # Análise de sensibilidade (k e tokenizadores) e gráficos
├── .gitignore
├── requirements.txt
└── README.md
