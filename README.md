# Freight Rate Prediction — Machine Learning Engineer Assessment

Predict the posted linehaul rate for freight loads, and produce the fixed December 2025
forecast chart required by the assessment.

## Results

Rolling-origin backtest (train only on the past, score the next month):

| Test month | MAE | RMSE | MAPE | WAPE | R² |
|---|---|---|---|---|---|
| Aug 2025 | $96.09 | $613.91 | 4.50% | 4.11% | 0.827 |
| Sep 2025 | $98.57 | $613.39 | 4.08% | 4.10% | 0.838 |
| Oct 2025 | $101.37 | $647.35 | 4.78% | 4.26% | 0.821 |
| **Mean** | **$98.68** | **$624.88** | **4.45%** | **4.16%** | **0.828** |

For reference, a median $/mile baseline scores 10.67% WAPE on the October holdout.

## Quickstart

Requires Python 3.11+ (developed on 3.12).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# macOS only, LightGBM needs the OpenMP runtime:
# brew install libomp
```

Place the provided input CSVs in `data/` (they are not committed to Git):
`train-test.csv`, `validation.csv`, `validation-predictions-template.csv`,
`december-chart-inputs.csv`. The scripts fall back to the repository root if `data/`
is missing.

```bash
bash run_all.sh
# or step by step:
python src/eda.py        # exploration figures + statistics
python src/train.py      # backtest + fits models/model.pkl
python src/predict.py    # writes both prediction files
python score.py --predictions validation_predictions.csv \
                 --december-predictions december_predictions.csv
python src/evaluate.py   # ablation table + holdout diagnostics
python src/report.py     # builds reports/Freight_Rate_Report.pdf
```

End-to-end runtime is under a minute on a laptop CPU.

## Deliverables

| File | What it is |
|---|---|
| `validation_predictions.csv` | `load_id,predicted_rate` for all 12,000 validation loads |
| `december_predictions.csv` | December inputs with `predicted_rate` filled (7 original columns) |
| `scorer_results/candidate_december.png` | December chart produced by the supplied `score.py` |
| `reports/Freight_Rate_Report.pdf` | Approach, validation split, results and the December chart |
| `docs/loom-outline.md` | Talking points for the 2–3 minute Loom walkthrough |

## Approach in brief

**Problem framing.** Development data is Jan–Oct 2025; the loads to predict are
Nov–Dec 2025. This is a forward-in-time regression, so validation is a rolling-origin
backtest (train before 1 Aug / Sep / Oct, score that month). A random split would leak
future prices and lanes into training.

**Model.** LightGBM gradient-boosted trees with an **L1 (median) objective** on:
`distance`, `log_distance`, `weight`, `equipment`, `pickup`, `delivery`, `dow`,
`is_weekend`.

Key choices, all backed by holdout experiments in `reports/`:

- **L1 instead of L2.** Rates contain genuine premium loads up to ~14 $/mile. Squared
  error chases them and raises holdout MAE from ~$105 to ~$135.
- **No `market_index` / `quote_signal`.** They are absent from the December inputs and
  did not improve the October holdout. One feature set is used for both outputs.
- **No time-trend extrapolation.** Monthly and annual signals were tested on rolling
  folds and consistently made the next-month error worse.
- **Data cleaning.** Negative weights are sign-flip errors and are repaired with `abs`;
  missing weights stay NaN and are handled natively by LightGBM; unseen validation
  cities fall back to global effects instead of receiving a wrong category code.

Full details are in `reports/Freight_Rate_Report.pdf`.

## Data notes

- Input files live in `data/` (copies of the root-level files, kept so the layout matches
  the assessment README). `src/paths.py` falls back to the repo root if `data/` is absent.
- 300 / 374 missing `weight` / `market_index` values in development data.
- 292 development and 145 validation rows have negative weights (sign-flipped entries).
- 8 validation cities and 17.5% of validation lanes never appear in development data.
- No duplicate load IDs or duplicate rows.

## Repository layout

```
data/                  provided CSV inputs
src/features.py        cleaning + feature construction
src/paths.py           input/output path helpers
src/eda.py             exploration statistics and figures
src/train.py           rolling-origin backtest + final model
src/predict.py         writes validation_predictions.csv and december_predictions.csv
src/evaluate.py        ablation table + holdout diagnostic plots
src/report.py          builds the PDF report
run_all.sh             full pipeline
score.py               provided scorer (unchanged)
```

## Notes for reviewers

The PDF report contains the validation/split discussion and the scorer-generated
December chart. The Loom outline in `docs/loom-outline.md` follows the requested
structure: findings, data-quality issues, model reasoning, validation approach, and a
code walkthrough.
