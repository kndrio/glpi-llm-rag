"""
Simulador de fluxo.
Gera métricas sintéticas para experimentos de RAG (ablation + produção).
"""

import numpy as np
import pandas as pd
import json
import os

np.random.seed(42)

# =======================================
# 1. Configurações de simulação
# =======================================

N_QUERIES = 200  # número de queries simuladas
CHUNK_SIZES = [200, 300, 400]
OVERLAPS = [10, 15, 20]
K_VALUES = [20, 40, 60]

# =======================================
# 2. Funções auxiliares
# =======================================

def simulate_retrieval_metrics(n_queries, base_recall=0.65, boost=0.05):
    """Simula Recall@10, nDCG@10, MRR com variância controlada"""
    recall = np.clip(np.random.normal(base_recall + boost, 0.02, n_queries), 0, 1)
    ndcg = np.clip(np.random.normal(base_recall + boost/2, 0.02, n_queries), 0, 1)
    mrr = np.clip(np.random.normal(base_recall - 0.1 + boost, 0.03, n_queries), 0, 1)
    return {
        "Recall@10": round(recall.mean(), 3),
        "nDCG@10": round(ndcg.mean(), 3),
        "MRR": round(mrr.mean(), 3)
    }

def simulate_online_metrics(n_queries):
    """Simula latência, custo e 'I don’t know'"""
    latencies = np.random.normal(250, 50, n_queries)  # ms
    cost = np.random.normal(0.002, 0.0005, n_queries)  # $ por consulta
    i_dont_know = np.random.binomial(1, 0.12, n_queries).mean()
    return {
        "latency_p50": round(np.percentile(latencies, 50), 1),
        "latency_p95": round(np.percentile(latencies, 95), 1),
        "cost_avg": round(cost.mean(), 5),
        "i_dont_know_rate": round(i_dont_know, 3)
    }

# =======================================
# 3. Experimentos offline (ablation)
# =======================================

ablation_results = []
for chunk in CHUNK_SIZES:
    for overlap in OVERLAPS:
        for k in K_VALUES:
            # boost heurístico: chunks maiores + overlap médio + k alto => melhor recall
            boost = 0
            if chunk == 300: boost += 0.02
            if overlap == 15: boost += 0.01
            if k == 40: boost += 0.02
            if k == 60: boost += 0.03
            metrics = simulate_retrieval_metrics(N_QUERIES, boost=boost)
            ablation_results.append({
                "chunk_size": chunk,
                "overlap": overlap,
                "k": k,
                **metrics
            })

df_ablation = pd.DataFrame(ablation_results)

# =======================================
# 4. Experimentos online (produção simulada)
# =======================================

online_results = simulate_online_metrics(N_QUERIES)

# =======================================
# 5. Salvar resultados
# =======================================

os.makedirs("results", exist_ok=True)

df_ablation.to_csv("results/ablation_results.csv", index=False)
with open("results/online_results.json", "w") as f:
    json.dump(online_results, f, indent=2)

print("✅ Resultados gerados em results/")
print(df_ablation.head())
print(online_results)
