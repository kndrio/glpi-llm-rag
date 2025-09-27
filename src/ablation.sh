#!/bin/bash
# Roda ablation variando parâmetros e salva resultados

mkdir -p results

for chunk in 200 300 400; do
  for overlap in 10 15 20; do
    for k in 20 40 60; do
      echo "Rodando chunk=$chunk overlap=$overlap k=$k"
      python src/evaluate.py \
        --chunk_size $chunk \
        --overlap $overlap \
        --k $k \
        > results/ablation_${chunk}_${overlap}_${k}.json
    done
  done
done
