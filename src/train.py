"""Train the final model and run a rolling-origin backtest.

Usage:  python src/train.py
Outputs:
  models/model.pkl           fitted LightGBM model
  reports/backtest.csv       per-fold metrics for the chosen model
  reports/baselines.csv      naive baselines for the report
"""
from __future__ import annotations

import json
import pickle
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import FEATURES, TARGET, align_categories, build_frame
from paths import ROOT, data_path
PARAMS = dict(
    objective="l1",            # median regression: robust to premium-rate outliers
    n_estimators=1150,
    learning_rate=0.02,
    num_leaves=23,
    min_child_samples=32,
    subsample=0.9,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    reg_alpha=0.5,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
FOLDS = ["2025-08-01", "2025-09-01", "2025-10-01"]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mask = y_true > 0
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "MAPE": 100 * np.mean(np.abs(y_true - y_pred) / y_true),
        "WAPE": 100 * np.abs(y_true - y_pred).sum() / y_true.sum(),
        "R2": r2_score(y_true, y_pred),
        "bias_pct": 100 * np.mean((y_pred - y_true) / y_true),
    }


def fit(train: pd.DataFrame) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(train[FEATURES], train[TARGET], categorical_feature=["pickup", "delivery", "equipment"])
    return model


def main() -> None:
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)

    raw = pd.read_csv(data_path("train-test.csv"), parse_dates=["date"])
    data = build_frame(raw)

    # ---------- rolling-origin backtest ----------
    rows, baseline_rows = [], []
    for start in FOLDS:
        end = pd.Timestamp(start) + pd.DateOffset(months=1)
        train_raw = data[data["date"] < start].copy()
        valid_raw = data[(data["date"] >= start) & (data["date"] < end)].copy()
        assert train_raw["date"].max() < valid_raw["date"].min(), "time order violated"
        train, valid = align_categories([train_raw, valid_raw], reference=train_raw)
        model = fit(train)
        pred = model.predict(valid[FEATURES])
        y = valid[TARGET].values

        row = {"fold": f"train<{start[:7]}, test={start[:7]}", **metrics(y, pred)}
        rows.append(row)

        # Naive baselines evaluated on the same fold.
        rpm_med = (train[TARGET] / train["distance"]).median()
        naive_rpm = rpm_med * valid["distance"].values
        lane_med = train.groupby(["pickup", "delivery"], observed=True)[TARGET].median()
        lane = valid.set_index(["pickup", "delivery"]).index.map(lane_med)
        naive_lane = pd.Series(lane, index=valid.index).fillna(pd.Series(naive_rpm, index=valid.index)).values
        baseline_rows.append({"fold": start[:7], "model": "median $/mile x distance", **metrics(y, naive_rpm)})
        baseline_rows.append({"fold": start[:7], "model": "lane median (fallback $/mi)", **metrics(y, naive_lane)})

    backtest = pd.DataFrame(rows)
    backtest.to_csv(ROOT / "reports/backtest.csv", index=False)
    print(backtest.round(3).to_string(index=False))
    print("\nMean over folds:\n", backtest.drop(columns="fold").mean().round(3).to_string())

    baselines = pd.DataFrame(baseline_rows)
    baselines.to_csv(ROOT / "reports/baselines.csv", index=False)

    # ---------- final fit on all development data ----------
    full = build_frame(raw)
    align_categories([full])
    final = fit(full)
    categories = {col: list(full[col].cat.categories) for col in ["pickup", "delivery", "equipment"]}
    with open(ROOT / "models/model.pkl", "wb") as handle:
        pickle.dump(
            {"model": final, "features": FEATURES, "params": PARAMS, "categories": categories},
            handle,
        )

    summary = {
        "train_rows": int(len(full)),
        "train_start": str(raw["date"].min().date()),
        "train_end": str(raw["date"].max().date()),
        "backtest_mean": backtest.drop(columns="fold").mean().round(4).to_dict(),
    }
    (ROOT / "reports/train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved final model with {len(full):,} training rows -> models/model.pkl")


if __name__ == "__main__":
    main()
