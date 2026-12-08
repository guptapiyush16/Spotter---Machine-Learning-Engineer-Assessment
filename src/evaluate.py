"""Clean ablation + holdout diagnostics for the report.

Usage: python src/evaluate.py
Outputs:
  reports/model_comparison.csv
  reports/figures/holdout_predicted_vs_actual.png
  reports/figures/residual_hist.png
"""
from __future__ import annotations

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from features import TARGET, align_categories, build_frame
from paths import ROOT, data_path

FIG = ROOT / "reports/figures"
TEAL = "#064A56"
PARAMS = dict(
    objective="l1", n_estimators=1150, learning_rate=0.02, num_leaves=23,
    min_child_samples=32, subsample=0.9, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=5.0, reg_alpha=0.5, random_state=42, n_jobs=-1, verbose=-1,
)

VARIANTS = {
    "A. Distance + equipment": ["distance", "equipment"],
    "B. + weight": ["distance", "log_distance", "weight", "equipment"],
    "C. + lane categoricals": ["distance", "log_distance", "weight", "equipment", "pickup", "delivery"],
    "D. + weekday (final model)": ["distance", "log_distance", "weight", "equipment", "pickup", "delivery", "dow", "is_weekend"],
    "E. final + market_index + quote_signal": ["distance", "log_distance", "weight", "equipment", "pickup", "delivery", "dow", "is_weekend", "market_index", "quote_signal"],
}


def met(y, p):
    return dict(
        MAE=mean_absolute_error(y, p),
        RMSE=mean_squared_error(y, p) ** 0.5,
        MAPE=100 * np.mean(np.abs(y - p) / y),
        WAPE=100 * np.abs(y - p).sum() / y.sum(),
    )


def main():
    data = build_frame(pd.read_csv(data_path("train-test.csv"), parse_dates=["date"]))
    train = data[data.date < "2025-10-01"].copy()
    valid = data[data.date >= "2025-10-01"].copy()
    train, valid = align_categories([train, valid])
    y = valid[TARGET].values

    rows = []
    # baselines
    rpm_med = (train[TARGET] / train.distance).median()
    rows.append({"model": "Baseline: median $/mi x distance", **met(y, rpm_med * valid.distance.values)})
    lane_med = train.groupby(["pickup", "delivery"], observed=True)[TARGET].median()
    lane = valid.set_index(["pickup", "delivery"]).index.map(lane_med)
    lane_pred = pd.Series(lane, index=valid.index).fillna(pd.Series(rpm_med * valid.distance.values, index=valid.index))
    rows.append({"model": "Baseline: lane median", **met(y, lane_pred.values)})

    preds = {}
    for name, cols in VARIANTS.items():
        cats = [c for c in ["pickup", "delivery", "equipment"] if c in cols]
        model = lgb.LGBMRegressor(**PARAMS).fit(train[cols], train[TARGET], categorical_feature=cats)
        preds[name] = model.predict(valid[cols])
        rows.append({"model": name, **met(y, preds[name])})

    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "reports/model_comparison.csv", index=False)
    print(table.round(3).to_string(index=False))

    final = preds["D. + weekday (final model)"]
    # ---- predicted vs actual ----
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.scatter(y, final, s=6, alpha=0.35, color=TEAL, linewidths=0)
    lim = [0, min(np.percentile(y, 99.5), np.percentile(final, 99.5))]
    ax.plot(lim, lim, color="#D9822B", linewidth=1.6, label="Perfect prediction")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual rate ($)"); ax.set_ylabel("Predicted rate ($)")
    ax.set_title("October 2025 holdout: predicted vs actual", loc="left", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "holdout_predicted_vs_actual.png", bbox_inches="tight"); plt.close(fig)

    # ---- relative error distribution ----
    rel = (final - y) / y
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(np.clip(rel, -0.5, 0.5), bins=60, color=TEAL, alpha=0.85)
    ax.axvline(0, color="#D9822B", linewidth=1.4)
    ax.set_xlabel("Relative error (predicted - actual) / actual")
    ax.set_ylabel("Loads")
    ax.set_title("Holdout relative error: centred on zero, median absolute ~1.6%", loc="left", fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "residual_hist.png", bbox_inches="tight"); plt.close(fig)

    print("\nrelative error abs quantiles:", np.quantile(np.abs(rel), [0.5, 0.9, 0.99]).round(3))

    # ---- feature importance of the final model ----
    import pickle

    from features import FEATURES

    bundle = pickle.load(open(ROOT / "models/model.pkl", "rb"))
    importance = pd.Series(
        bundle["model"].booster_.feature_importance("gain"), index=bundle["features"]
    ).sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    importance.plot.barh(color=TEAL, ax=ax)
    ax.set_xlabel("Gain")
    ax.set_title("Feature importance (LightGBM gain)", loc="left", fontsize=10, fontweight="bold")
    ax.grid(axis="x", color="#E3EAEC")
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)
    print("feature importance:\n", importance.sort_values(ascending=False).round(1).to_string())


if __name__ == "__main__":
    main()
