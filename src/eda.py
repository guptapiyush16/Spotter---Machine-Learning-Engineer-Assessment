"""Exploratory data analysis: statistics + figures used in the report.

Usage: python src/eda.py
Outputs:
  reports/eda_summary.json
  reports/figures/*.png
"""
from __future__ import annotations

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import ROOT, data_path
FIG = ROOT / "reports/figures"
TEAL = "#064A56"
ORANGE = "#D9822B"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E3EAEC",
                     "axes.edgecolor": "#9DAFB3", "figure.dpi": 160})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def main():
    train = pd.read_csv(data_path("train-test.csv"), parse_dates=["date"])
    valid = pd.read_csv(data_path("validation.csv"), parse_dates=["date"])
    dec = pd.read_csv(data_path("december-chart-inputs.csv"), parse_dates=["date"])
    train["rpm"] = train.posted_rate / train.distance

    summary = {
        "train_rows": len(train),
        "validation_rows": len(valid),
        "train_date_range": [str(train.date.min().date()), str(train.date.max().date())],
        "validation_date_range": [str(valid.date.min().date()), str(valid.date.max().date())],
        "train_missing": {k: int(v) for k, v in train.isna().sum().items() if v},
        "validation_missing": {k: int(v) for k, v in valid.isna().sum().items() if v},
        "negative_weight_train": int((train.weight < 0).sum()),
        "negative_weight_validation": int((valid.weight < 0).sum()),
        "duplicate_load_ids": int(train.load_id.duplicated().sum() + valid.load_id.duplicated().sum()),
        "duplicate_rows": int(train.duplicated().sum()),
        "equipment_share": {k: round(v, 4) for k, v in train.equipment.value_counts(normalize=True).items()},
        "cities_train": int(train.pickup.nunique()),
        "unseen_validation_cities": sorted(set(valid.pickup) - set(train.pickup)),
        "lane_overlap_pct": round(
            100 * valid.groupby(["pickup", "delivery"]).size().index.isin(
                set(zip(train.pickup, train.delivery))
            ).mean(), 2),
        "target": {k: round(float(v), 2) for k, v in train.posted_rate.describe().items()},
        "rpm": {k: round(float(v), 3) for k, v in train.rpm.describe().items()},
        "rpm_p999": round(float(train.rpm.quantile(0.999)), 3),
        "december_lane_in_train": bool(
            (train.pickup.eq("Lexington") & train.delivery.eq("Fort Wayne")).any()
        ),
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # ---- Fig 1: rate vs distance + median $/mile by distance bucket ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sample = train.sample(6000, random_state=7)
    for equip, color, marker in [("Dry Van", "#2E86AB", "o"), ("Reefer", "#8E44AD", "s"), ("Flatbed", ORANGE, "^")]:
        sub = sample[sample.equipment == equip]
        axes[0].scatter(sub.distance, sub.posted_rate, s=5, alpha=0.35, label=equip, color=color, marker=marker, linewidths=0)
    axes[0].set_xlabel("Distance (miles)")
    axes[0].set_ylabel("Posted rate ($)")
    axes[0].set_title("Rate scales with distance, with spread that widens for long hauls", loc="left", fontsize=10, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8)

    buckets = pd.cut(train.distance, [0, 250, 500, 1000, 1500, 2000, 3000, 4000])
    agg = train.groupby(buckets, observed=True).agg(rpm=("rpm", "median"), n=("rpm", "size"))
    labels = [f"{int(i.left)}-{int(i.right)}" for i in agg.index]
    axes[1].bar(range(len(agg)), agg.rpm, color=TEAL, alpha=0.85)
    axes[1].set_xticks(range(len(agg)), labels, rotation=30, ha="right", fontsize=8)
    axes[1].set_xlabel("Distance bucket (miles)")
    axes[1].set_ylabel("Median rate ($/mile)")
    axes[1].set_title("Rate per mile falls with distance (short-haul premium)", loc="left", fontsize=10, fontweight="bold")
    save(fig, "rate_vs_distance.png")

    # ---- Fig 2: monthly rate per mile and volume ----
    monthly = train.groupby(train.date.dt.to_period("M")).rpm.median()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(monthly))
    ax.plot(x, monthly.values, color=TEAL, marker="o", linewidth=2.4)
    ax.set_xticks(x, [str(p) for p in monthly.index], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Median $ / mile")
    ax.set_title("Monthly median rate per mile (Jan-Oct 2025)", loc="left", fontsize=10, fontweight="bold")
    save(fig, "monthly_rpm.png")

    # ---- Fig 3: equipment effect ----
    equip_rpm = train.groupby("equipment").rpm.median().sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(equip_rpm.index, equip_rpm.values, color=[TEAL, "#2E86AB", ORANGE])
    for i, v in enumerate(equip_rpm.values):
        ax.text(v + 0.01, i, f"${v:.2f}/mi", va="center", fontsize=9)
    ax.set_xlabel("Median $ / mile")
    ax.set_title("Equipment premium: Reefer > Flatbed > Dry Van", loc="left", fontsize=10, fontweight="bold")
    save(fig, "equipment_rpm.png")

    # ---- Fig 4: rate distribution (log scale) ----
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.hist(np.log10(train.posted_rate), bins=60, color=TEAL, alpha=0.85)
    ax.set_xlabel("log10(Posted rate $)")
    ax.set_ylabel("Loads")
    ax.set_title("Rate distribution is right-skewed with premium-rate outliers", loc="left", fontsize=10, fontweight="bold")
    save(fig, "rate_distribution.png")


if __name__ == "__main__":
    main()
