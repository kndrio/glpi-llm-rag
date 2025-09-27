"""
Avaliação offline de retrieval RAG.
Calcula Recall@k, MRR e nDCG@k em dataset Q–A–ctx (JSONL).
"""

import json
import numpy as np
from typing import List, Dict
from collections import defaultdict
import random

random.seed(42)
np.random.seed(42)

# =======================
# Métricas básicas
# =======================

def recall_at_k(ranks: List[int], k: int) -> float:
    return np.mean([1.0 if r <= k else 0.0 for r in ranks])

def mrr(ranks: List[int]) -> float:
    return np.mean([1.0/r for r in ranks if r < 9999])

def ndcg_at_k(rels: List[int], k: int) -> float:
    def dcg(xs): return sum([(2**x-1)/np.log2(i+2) for i, x in enumerate(xs[:k])])
    ideal = sorted(rels, reverse=True)
    idcg = dcg(ideal) or 1.0
    return dcg(rels) / idcg

# =======================
# Avaliação
# =======================

def eval_retrieval(queries: List[Dict], retriever_fn, k: int = 10) -> Dict:
    ranks, ndcgs = [], []
    for q in queries:
        cand = retriever_fn(q["question"], top_k=k)  # retorna lista de doc_ids
        rank = min([cand.index(x)+1 for x in q["ctx_ids"] if x in cand] or [9999])
        ranks.append(rank)
        rels = [1 if d in q["ctx_ids"] else 0 for d in cand]
        ndcgs.append(ndcg_at_k(rels, k))
    return {
        f"Recall@{k}": float(recall_at_k(ranks, k)),
        "MRR": float(mrr(ranks)),
        f"nDCG@{k}": float(np.mean(ndcgs)),
        "N": len(queries)
    }

if __name__ == "__main__":
    # Exemplo: carrega queries de data/eval/eval.jsonl
    with open("data/eval/eval.jsonl") as f:
        queries = [json.loads(l) for l in f]

    # Dummy retriever (substituir por FAISS/Hybrid)
    def dummy_retriever(q, top_k=10): return ["doc1", "doc2", "doc3"]

    results = eval_retrieval(queries, dummy_retriever, k=10)
    print(results)
