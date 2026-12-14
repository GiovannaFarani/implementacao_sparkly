import random
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from pre_processing.sparkly_tokenizer import get_tokenizer
from pre_processing.bm25_index import BM25InvertedIndex

class SparklyAutoSelector:
    """
    Implementa a seleção automática de atributos e tokenizadores (Seção 3.4 do artigo Sparkly)
    utilizando pseudo-labels, meanAUC e o teste estatístico de Wilcoxon.
    """
    def __init__(self, candidate_cols: list[str], tokenizers_list: list[str] = ["3gram", "word"], sample_queries: int = 400, k_eval: int = 10):
        self.candidate_cols = candidate_cols
        self.tokenizers_list = tokenizers_list
        self.sample_queries = sample_queries
        self.k_eval = k_eval

    def _build_tokens_for_config(self, df: pd.DataFrame, config: list[tuple[str, str]]) -> dict[str, list[str]]:
        """Gera os tokens de cada linha combinando uma lista de pares (coluna, tokenizador)."""
        docs = {}
        # Pré-carrega funções tokenizadoras
        tok_funcs = {t: get_tokenizer(t) for t in self.tokenizers_list}

        for _, row in df.iterrows():
            tokens_linha = []
            for col, tok_name in config:
                val = str(row[col]) if pd.notna(row[col]) else ""
                # Prefixamos o token com o nome da coluna para evitar colisões (ex: zip '1990' vs birth_year '1990')
                raw_tokens = tok_funcs[tok_name](val)
                tokens_linha.extend([f"{col}:{tk}" for tk in raw_tokens])
            docs[row["ncid"]] = tokens_linha
        return docs

    def evaluate_config(self, df_A: pd.DataFrame, queries_df: pd.DataFrame, config: list[tuple[str, str]]) -> list[float]:
        """
        Avalia uma configuração [(col1, tok1), (col2, tok2), ...] retornando a lista
        de AUCs por consulta com base nos pseudo-labels (rank 1 vs ranks 2..k).
        """
        docs_A = self._build_tokens_for_config(df_A, config)
        index = BM25InvertedIndex(k1=1.2, b=0.75)
        index.build(docs_A)

        docs_Q = self._build_tokens_for_config(queries_df, config)
        aucs = []

        for q_id, q_tokens in docs_Q.items():
            top_k = index.search_top_k(q_tokens, k=self.k_eval)
            if len(top_k) < 2:
                aucs.append(0.0)
                continue

            # Pseudo-positivo: rank 1; Pseudo-negativos: ranks 2..k
            s_pos = top_k[0][1]
            s_negs = [score for _, score in top_k[1:]]

            if s_pos <= 0:
                aucs.append(0.0)
                continue

            # Mede a margem normalizada entre o pseudo-positivo e os pseudo-negativos
            # Quanto maior a diferença relativa entre o 1º e os demais, maior a confiança (AUC -> 1.0)
            margens = [(s_pos - s_neg) / s_pos for s_neg in s_negs]
            aucs.append(float(np.mean(margens)))

        return aucs

    def select_best_config(self, df_A: pd.DataFrame, df_B: pd.DataFrame, alpha: float = 0.05) -> list[tuple[str, str]]:
        """
        Busca gulosa (Forward Selection) validada pelo teste de Wilcoxon.
        """
        # Sorteia amostra fixa de consultas em B para comparar todas as configurações de forma justa
        queries_df = df_B.sample(n=min(self.sample_queries, len(df_B)), random_state=42)

        # Gera todas as opções iniciais (coluna, tokenizador)
        all_candidates = [(col, tok) for col in self.candidate_cols for tok in self.tokenizers_list]
        print(f"Avaliando {len(all_candidates)} pares individuais (coluna, tokenizador)...")

        scores_individuais = {}
        for cand in all_candidates:
            aucs = self.evaluate_config(df_A, queries_df, [cand])
            scores_individuais[cand] = aucs
            print(f"  -> {cand[0]:<15} | {cand[1]:<5} | meanAUC = {np.mean(aucs):.4f}")

        # Escolhe o melhor par inicial
        melhor_cand = max(scores_individuais.keys(), key=lambda c: np.mean(scores_individuais[c]))
        selected_config = [melhor_cand]
        best_aucs = scores_individuais[melhor_cand]
        print(f"\n[Início] Melhor atributo base: {melhor_cand} (meanAUC = {np.mean(best_aucs):.4f})")

        # Iterativamente tenta adicionar mais pares se houver ganho estatisticamente significativo (Wilcoxon)
        remaining = [c for c in all_candidates if c[0] != melhor_cand[0]]

        while remaining:
            best_next = None
            best_next_aucs = None
            best_next_mean = np.mean(best_aucs)

            for cand in remaining:
                trial_config = selected_config + [cand]
                trial_aucs = self.evaluate_config(df_A, queries_df, trial_config)
                trial_mean = np.mean(trial_aucs)

                if trial_mean > best_next_mean:
                    best_next = cand
                    best_next_aucs = trial_aucs
                    best_next_mean = trial_mean

            if best_next is None:
                break

            # Teste pareado de Wilcoxon: verifica se o ganho sobre best_aucs é real ou mero ruído
            diff = np.array(best_next_aucs) - np.array(best_aucs)
            if np.all(diff == 0):
                break

            _, p_value = wilcoxon(best_next_aucs, best_aucs, alternative="greater")
            print(f"[Teste Wilcoxon] Adicionando {best_next}: meanAUC {np.mean(best_aucs):.4f} -> {best_next_mean:.4f} (p={p_value:.4e})")

            if p_value < alpha:
                selected_config.append(best_next)
                best_aucs = best_next_aucs
                # Remove outras opções da mesma coluna para evitar redundância excessiva
                remaining = [c for c in remaining if c[0] != best_next[0]]
            else:
                print(f"[Parada] Ganho não significativo (p >= {alpha}). Configuração final definida!")
                break

        return selected_config
