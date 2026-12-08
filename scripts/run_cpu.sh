#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p logs
.venv/bin/python scripts/prepare_esci.py --output-dir data/esci > logs/prepare.log 2>&1
.venv/bin/python scripts/encode_queries.py --data-dir data/esci --device cuda --batch-size 128 > logs/encode.log 2>&1
.venv/bin/python -m pytest -q tests > logs/tests.log 2>&1
.venv/bin/pip freeze > requirements-lock.txt
.venv/bin/python scripts/benchmark.py --data data/esci --out results/esci --threads 4 --max-queries 1000 --timing-queries 200 --repeats 3 --nlist 256 --train-size 100000 > logs/benchmark.log 2>&1
