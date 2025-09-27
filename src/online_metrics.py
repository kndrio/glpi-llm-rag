"""
Agrega métricas online a partir de logs JSONL
gerados pelo service-rag.py.
"""

import json, glob, numpy as np
from statistics import mean

def aggregate_logs(path="logs/*.jsonl"):
    all_logs = []
    for file in glob.glob(path):
        with open(file) as f:
            for line in f:
                all_logs.append(json.loads(line))

    if not all_logs:
        return {"msg": "Nenhum log encontrado"}

    durations = [l["duration_ms"] for l in all_logs]
    costs = [l.get("cost", 0.0) for l in all_logs]
    i_dont_know = sum(1 for l in all_logs if l.get("i_dont_know"))
    accepted = sum(1 for l in all_logs if l.get("accepted"))

    return {
        "N": len(all_logs),
        "latency_p50": float(np.percentile(durations, 50)),
        "latency_p95": float(np.percentile(durations, 95)),
        "latency_p99": float(np.percentile(durations, 99)),
        "avg_cost": mean(costs),
        "i_dont_know_rate": i_dont_know/len(all_logs),
        "acceptance_rate": accepted/len(all_logs)
    }

if __name__ == "__main__":
    print(aggregate_logs())
