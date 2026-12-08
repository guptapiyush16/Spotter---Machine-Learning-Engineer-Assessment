# Loom outline (2–3 minutes, camera on)

Keep this on a second monitor. Times are rough; the total should land near 2:30.

## 0:00 — Who / what (15 s)

"Hi, I'm ___. This is my freight-rate prediction solution. I trained on 48,000 loads
from January to October 2025 and predicted 12,000 loads in November–December."

## 0:15 — Key findings from the data (35 s)

- "Distance is almost everything: correlation 0.91 with rate."
- "Rate per mile falls with distance — $2.82 per mile under 250 miles, $1.90 above
  3,000 — so the relationship is non-linear."
- "Equipment premium: Reefer $2.31/mile, Flatbed $2.22, Dry Van $2.05."
- "Small but repeatable weekday effect: Tuesday–Thursday price about 1–2% above weekends."
- "Rate distribution is heavy-tailed — genuine premium loads up to 14 $/mile."

Show: `reports/figures/rate_vs_distance.png` and `equipment_rpm.png` if time allows.

## 0:50 — Data quality issues and fixes (30 s)

- "292 training and 145 validation weights are negative — clearly sign-flipped data
  entry errors. I take the absolute value rather than dropping rows."
- "300 weights and ~370 market_index values are missing. Weight stays NaN and LightGBM
  handles it natively."
- "Eight cities only appear in validation — Allentown, Charlotte, Chicago and so on.
  They become unseen categories and fall back to global effects rather than getting a
  wrong category code."
- "No duplicate load IDs or rows."

## 1:20 — Model reasoning (30 s)

- "LightGBM gradient-boosted trees."
- "Features: distance and log distance, weight, equipment, pickup and delivery city,
  weekday and weekend flag."
- "I use an L1 objective because of the premium-rate outliers. With squared error the
  model chases those loads and holdout MAE goes from about $105 to $135."
- "I deliberately dropped market_index and quote_signal: they are missing from the
  December inputs and adding them made the October holdout worse."

## 1:50 — Validation approach and split (25 s)

- "Development data is January to October; the test period is strictly later, so I never
  used a random split."
- "Rolling-origin backtest: train before August, score August; train before September,
  score September; train before October, score October."
- "Mean results: MAE $98.68, WAPE 4.16%, MAPE 4.45%, R² 0.828. The naive median-dollars-per-mile
  baseline is 10.7% WAPE, so this removes about 60% of the baseline error."

Show: `reports/model_comparison.csv` or the table in the PDF.

## 2:15 — Code walkthrough (30 s)

- "`src/features.py` — cleaning and feature construction; negative weights repaired here."
- "`src/train.py` — the three backtest folds and the final fit on all 48,000 rows."
- "`src/predict.py` — writes both `validation_predictions.csv` and
  `december_predictions.csv`; unseen cities are mapped to missing."
- "`score.py` validates the files and draws the December chart."

Show: `src/features.py` lines for `clean_weight`, then `src/train.py` fold loop.

## 2:45 — Close (15 s)

- "December predictions are driven by the weekday feature; the level is intentionally
  flat because the data did not support extrapolating the 2025 monthly wiggle."
- "Everything is reproducible with `bash run_all.sh`. Thanks for watching."
