#!/usr/bin/env bash
# Повтор ANN-эксперимента на сохранённых векторах (глобальный сплит). Выходная папка должна быть новой.
set -euo pipefail
cd "$(dirname "$0")/.."
ANN_FINAL_ROOT="${1:-results/recheck}"
ANN_GPU_MODE="${2:-cpu-only}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$ANN_FINAL_ROOT"
${PYTHON:-.venv/bin/python} scripts/benchmark_recsys.py --data data/recsys_ml32m/gts_sasrec4 --out "$ANN_FINAL_ROOT/sasrec4" --threads 4 --max-per-split 0 --timing-per-split 100 --repeats 3 --nlist 256 --pq-bits 8 --pq-m 8 16 --train-size 100000 --hnsw-ef 16 32 64 128 256 512
${PYTHON:-.venv/bin/python} scripts/benchmark_recsys.py --data data/recsys_ml32m/gts_twotower_large --out "$ANN_FINAL_ROOT/twotower_large" --threads 4 --max-per-split 0 --timing-per-split 100 --repeats 3 --nlist 256 --pq-bits 8 --pq-m 16 32 --train-size 100000 --hnsw-ef 16 32 64 128 256 512
${PYTHON:-.venv/bin/python} scripts/analyze_recsys.py --models "$ANN_FINAL_ROOT/sasrec4" "$ANN_FINAL_ROOT/twotower_large" --out "$ANN_FINAL_ROOT/analysis"
if [[ "$ANN_GPU_MODE" == "gpu" ]]; then
  ${PYTHON:-.venv/bin/python} scripts/benchmark_recsys_gpu.py --data data/recsys_ml32m/gts_sasrec4 --cpu-results "$ANN_FINAL_ROOT/sasrec4" --out "$ANN_FINAL_ROOT/gpu_sasrec4"
  ${PYTHON:-.venv/bin/python} scripts/benchmark_recsys_gpu.py --data data/recsys_ml32m/gts_twotower_large --cpu-results "$ANN_FINAL_ROOT/twotower_large" --out "$ANN_FINAL_ROOT/gpu_twotower_large"
fi
