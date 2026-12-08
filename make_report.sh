#!/usr/bin/env bash
# Числа, рисунки и PDF отчёта из сохранённых результатов: report/report.pdf и report/report.md.
# Нужны XeLaTeX (TeX Live с пакетами fontspec, unicode-math, polyglossia и шрифтами STIX Two) и pypandoc_binary.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-.venv/bin/python}
$PY analysis/collect.py --ml results/final_gts --esci results --protocol gts --out analysis/numbers.json \
  --dataset-audit results/final_gts/split/dataset_audit.json --raw-audit results/loo_v1/dataset_audit.json \
  --loo-ml results/loo_v1 > /dev/null
$PY analysis/figures.py --theme light --out report/figs --ml results/final_gts --esci results
$PY report/build_report.py
