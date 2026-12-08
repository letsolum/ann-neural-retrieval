#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
mkdir -p results/final_gts/logs
while [[ ! -f data/recsys_ml32m/gts_sasrec4/training_complete.json || ! -f data/recsys_ml32m/gts_twotower_large/training_complete.json || ! -f results/final_gts/baselines/deferred_status.json ]]; do sleep 10; done
.venv/bin/python - <<'PY'
import json,pathlib,datetime
root=pathlib.Path('data/recsys_ml32m')
r={'frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'selection':'model-validation only; architectures, seeds and budgets unchanged','test_evaluated':False,'models':{}}
for m in ['gts_sasrec4','gts_twotower_large']:
 assert not (root/m/'model_reference.json').exists()
 r['models'][m]=json.loads((root/m/'model_selection.json').read_text())
pathlib.Path('results/final_gts/checkpoints.json').write_text(json.dumps(r,indent=2)+'\n')
PY
run() { .venv/bin/python -u scripts/run_neutral.py "$@"; }
run scripts/train_sasrec_ml32m.py --source-data data/recsys_ml32m/gts_source --query-records data/recsys_ml32m/gts_source/query_records.json --out data/recsys_ml32m/gts_sasrec4 --export-only > logs/gts_sasrec4_export.log 2>&1
run scripts/train_twotower_large.py --source-data data/recsys_ml32m/gts_source --query-records data/recsys_ml32m/gts_source/query_records.json --out data/recsys_ml32m/gts_twotower_large --export-only > logs/gts_twotower_export.log 2>&1
run scripts/gts_baselines.py --source data/recsys_ml32m/gts_source --out results/final_gts/baselines --evaluate > logs/gts_baselines_eval.log 2>&1
run scripts/summarize_gts_models.py --data data/recsys_ml32m --results results/final_gts > logs/gts_models_summary.log 2>&1
run scripts/benchmark_recsys.py --data data/recsys_ml32m/gts_sasrec4 --out results/final_gts/sasrec4 --threads 4 --max-per-split 0 --timing-per-split 100 --repeats 3 --nlist 256 --pq-bits 8 --pq-m 8 16 --train-size 100000 --hnsw-ef 16 32 64 128 256 512 > logs/gts_ann_sasrec4.log 2>&1
run scripts/benchmark_recsys.py --data data/recsys_ml32m/gts_twotower_large --out results/final_gts/twotower_large --threads 4 --max-per-split 0 --timing-per-split 100 --repeats 3 --nlist 256 --pq-bits 8 --pq-m 16 32 --train-size 100000 --hnsw-ef 16 32 64 128 256 512 > logs/gts_ann_twotower.log 2>&1
run scripts/analyze_recsys.py --models results/final_gts/sasrec4 results/final_gts/twotower_large --out results/final_gts/analysis > logs/gts_analysis.log 2>&1
run scripts/compare_gts.py --old results/final --new results/final_gts --data data/recsys_ml32m --out FINDINGS_GTS.md > logs/gts_comparison.log 2>&1
