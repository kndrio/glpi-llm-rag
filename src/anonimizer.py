"""
Anonymizer para dados do GLPI antes de indexação no RAG.

Aplica regras de regex + NER (spaCy) + opcionais (Presidio).
Todas as ocorrências de PII são substituídas por tokens genéricos.
"""

import re
import spacy
from typing import List

# Carrega modelo spaCy para detecção de entidades (PERSON, ORG, etc.)
# Para português: use "pt_core_news_sm"
# Para inglês: use "en_core_web_sm"
try:
    nlp = spacy.load("pt_core_news_sm")
except Exception:
    nlp = None
    print("⚠️ spaCy não encontrado. NER de nomes não será aplicada.")

# =====================================================
# Regras de Regex
# =====================================================

REGEX_PATTERNS = [
    (re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"), "[EMAIL_REMOVIDO]"),
    (re.compile(r"\b(?:\+55\s?)?(?:\(\d{2}\)\s?)?\d{4,5}[-\s]?\d{4}\b"), "[TELEFONE_REMOVIDO]"),
    (re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b"), "[CPF_REMOVIDO]"),
    (re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b"), "[CNPJ_REMOVIDO]"),
    (re.compile(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b"), "[IP_REMOVIDO]"),
    (re.compile(r"(?i)(senha|password|pwd|login)[\s:=]+\S+"), r"\1: [REMOVIDO]"),
]

# =====================================================
# Funções
# =====================================================

def anonymize_text(text: str) -> str:
    """Aplica todas as regras de anonimização em um texto."""
    if not text or not isinstance(text, str):
        return text
    
    result = text
    
    # 1. Aplicar regex
    for pattern, repl in REGEX_PATTERNS:
        result = pattern.sub(repl, result)
    
    # 2. NER (opcional)
    if nlp:
        doc = nlp(result)
        for ent in doc.ents:
            if ent.label_ in ["PER", "PERSON"]:  # depende do modelo PT/EN
                result = result.replace(ent.text, "[NOME_REMOVIDO]")
    
    return result

def anonymize_batch(texts: List[str]) -> List[str]:
    """Aplica anonimização em lote."""
    return [anonymize_text(t) for t in texts]

# =====================================================
# Exemplo de uso
# =====================================================

if __name__ == "__main__":
    sample = """
    Usuário João da Silva (CPF 123.456.789-10) relatou problema de login.
    Email: joao.silva@empresa.com
    Telefone: (21) 99999-1234
    Servidor em 192.168.0.1 apresentou erro.
    Senha=12345
    """
    print("Texto original:")
    print(sample)
    print("\nTexto anonimizado:")
    print(anonymize_text(sample))
