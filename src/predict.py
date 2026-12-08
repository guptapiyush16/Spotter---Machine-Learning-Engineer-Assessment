"""Generate both required prediction files.

Usage: python src/predict.py
Outputs:
  validation_predictions.csv        load_id,predicted_rate for 12,000 loads
  december_predictions.csv          december_chart_inputs.csv with predicted_rate

Run ``python score.py --predictions validation_predictions.csv
--december-predictions december_predictions.csv`` afterwards to build the chart.
"""
from __future__ import annotations

import pickle
import numpy as np
import pandas as pd

from features import FEATURES, build_frame
from paths import ROOT, data_path


def _coerce_categories(frame: pd.DataFrame, categories: dict) -> pd.DataFrame:
    for col, values in categories.items():
        known = frame[col].where(frame[col].isin(values))
        frame[col] = known.astype(pd.CategoricalDtype(categories=values, ordered=False))
    return frame


def main() -> None:
    bundle = pickle.load(open(ROOT / "models/model.pkl", "rb"))
    model = bundle["model"]
    features = bundle["features"]
    categories = bundle["categories"]

    # ---------------- validation set ----------------
    validation = pd.read_csv(data_path("validation.csv"), parse_dates=["date"])
    val_frame = _coerce_categories(build_frame(validation), categories)
    val_pred = model.predict(val_frame[features])
    val_pred = np.clip(val_pred, 1.0, None)

    out = pd.DataFrame({"load_id": validation["load_id"], "predicted_rate": np.round(val_pred, 2)})
    assert len(out) == 12_000
    assert out["load_id"].is_unique and out["predicted_rate"].gt(0).all()
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"wrote validation_predictions.csv  rows={len(out):,}  "
          f"mean=${out.predicted_rate.mean():,.2f}  min=${out.predicted_rate.min():,.2f}  "
          f"max=${out.predicted_rate.max():,.2f}")

    # ---------------- December chart inputs ----------------
    december = pd.read_csv(data_path("december-chart-inputs.csv"), parse_dates=["date"])
    dec_frame = _coerce_categories(build_frame(december), categories)
    dec_pred = np.clip(model.predict(dec_frame[features]), 1.0, None)

    december_out = december.copy()
    december_out["predicted_rate"] = np.round(dec_pred, 2)
    december_out["date"] = december_out["date"].dt.strftime("%Y-%m-%d")
    december_out.to_csv(ROOT / "december_predictions.csv", index=False)
    print(f"wrote december_predictions.csv  rows={len(december_out)}  "
          f"range=${december_out.predicted_rate.min():,.2f}-${december_out.predicted_rate.max():,.2f}")
    print(december_out[["date", "predicted_rate"]].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
