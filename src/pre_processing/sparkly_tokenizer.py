import re

def clean_text(text: str) -> str:
    """Converte para minúsculas e mantém apenas letras, números e espaços."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Substitui caracteres não alfanuméricos por espaço e normaliza espaços múltiplos
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def tokenize_ngrams(text: str, n: int = 3) -> list[str]:
    """
    Tokenização de n-grams (padrão n=3 do Sparkly Manual, Seção 3.3).
    Gera substrings contínuas de tamanho n sem espaços vazios.
    """
    cleaned = clean_text(text).replace(" ", "")
    if len(cleaned) < n:
        return [cleaned] if cleaned else []
    return [cleaned[i:i+n] for i in range(len(cleaned) - n + 1)]

def tokenize_words(text: str) -> list[str]:
    """Tokenização por palavras (word-level, usada pelo Sparkly Auto, Seção 3.4)."""
    cleaned = clean_text(text)
    return cleaned.split(" ") if cleaned else []

def get_tokenizer(name: str):
    """Retorna a função tokenizadora pelo nome."""
    mapping = {
        "3gram": lambda s: tokenize_ngrams(s, 3),
        "2gram": lambda s: tokenize_ngrams(s, 2),
        "4gram": lambda s: tokenize_ngrams(s, 4),
        "word": tokenize_words,
    }
    if name not in mapping:
        raise ValueError(f"Tokenizador inválido: {name}")
    return mapping[name]

if __name__ == "__main__":
    exemplo = "VICKIE VINCENT ADAMS 27258.0"
    print("Texto limpo:", clean_text(exemplo))
    print("3-grams:", tokenize_ngrams(exemplo, 3))
    print("Words:", tokenize_words(exemplo))