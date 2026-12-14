import math
import heapq
from collections import defaultdict, Counter

class BM25InvertedIndex:
    """
    Implementação do Índice Invertido e pontuação Okapi BM25
    conforme a Seção 3.1 (Equação 2) do artigo Sparkly.
    """
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.N = 0                              # Total de documentos (tuplas em A)
        self.avgdl = 0.0                        # Tamanho médio dos documentos
        self.doc_lengths = {}                   # id_doc -> tamanho (qtd de tokens)
        self.doc_freqs = defaultdict(int)       # token -> em quantos docs aparece (df)
        self.inverted_index = defaultdict(list) # token -> lista de (id_doc, tf)
        self.idf_cache = {}                     # token -> valor idf pré-calculado

    def build(self, documents: dict[str, list[str]]):
        """
        Constrói o índice invertido para a Tabela A.
        documents: dicionário {doc_id: [token1, token2, ...]}
        """
        self.N = len(documents)
        total_length = 0

        for doc_id, tokens in documents.items():
            length = len(tokens)
            self.doc_lengths[doc_id] = length
            total_length += length

            # Conta frequência de cada token neste documento (tf)
            term_counts = Counter(tokens)
            for token, tf in term_counts.items():
                self.inverted_index[token].append((doc_id, tf))
                self.doc_freqs[token] += 1

        self.avgdl = total_length / self.N if self.N > 0 else 0.0

        # Pré-calcula o IDF conforme Equação 2 do artigo:
        # idf(t) = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
        for token, df in self.doc_freqs.items():
            self.idf_cache[token] = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)

    def search_top_k(self, query_tokens: list[str], k: int = 10) -> list[tuple[str, float]]:
        """
        Dado um conjunto de tokens de uma tupla b in B, retorna os top-k
        documentos de A ordenados pelo maior score BM25.
        """
        if not query_tokens or self.N == 0:
            return []

        scores = defaultdict(float)

        # Percorre apenas os documentos que compartilham pelo menos 1 token com a query
        for token in query_tokens:
            if token not in self.inverted_index:
                continue

            idf = self.idf_cache[token]
            for doc_id, tf in self.inverted_index[token]:
                dl = self.doc_lengths[doc_id]
                # Fórmula exata Okapi BM25 (Equação 2 do artigo)
                numerador = tf * (self.k1 + 1.0)
                denominador = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_id] += idf * (numerador / denominador)

        # Retorna apenas os k maiores scores ordenados do maior para o menor
        return heapq.nlargest(k, scores.items(), key=lambda x: x[1])

if __name__ == "__main__":
    # Teste rápido de sanidade com 3 documentos fictícios
    docs = {
        "a1": ["dav", "ave", "smi", "mit", "ith"],
        "a2": ["joe", "wil", "ils", "lso", "son"],
        "a3": ["dan", "smi", "mit", "ith"]
    }
    idx = BM25InvertedIndex()
    idx.build(docs)
    print("Top-2 para 'dave smith':", idx.search_top_k(["dav", "ave", "smi", "mit", "ith"], k=2))