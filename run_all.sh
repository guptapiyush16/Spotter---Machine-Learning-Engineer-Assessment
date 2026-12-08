#!/usr/bin/env bash
# Full pipeline: exploration -> training -> predictions -> scorer chart -> report.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-${PY:-python}}

$PY src/eda.py
$PY src/train.py
$PY src/predict.py
$PY score.py --predictions validation_predictions.csv \
             --december-predictions december_predictions.csv
$PY src/evaluate.py
$PY src/report.py

echo
echo "Done. Outputs:"
echo "  validation_predictions.csv"
echo "  december_predictions.csv"
echo "  scorer_results/candidate_december.png"
echo "  reports/Freight_Rate_Report.pdf"
