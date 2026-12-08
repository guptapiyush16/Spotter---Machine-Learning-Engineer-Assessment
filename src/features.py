"""Feature engineering shared by training, backtesting and prediction.

Design notes
------------
* ``distance`` is the dominant signal; ``log_distance`` lets the tree split the
  strong short-haul / long-haul rate-per-mile differences more efficiently.
* ``weight`` is dirty (missing + negative values).  Negatives are sign-flip data
  errors, so we take the absolute value; gaps stay NaN and LightGBM handles them.
* ``equipment``, ``pickup`` and ``delivery`` are low/medium cardinality
  categoricals and let the model learn lane-level and equipment premiums.
* ``dow`` / ``is_weekend`` capture the small but consistent weekday effect.
* ``market_index`` and ``quote_signal`` are deliberately excluded: they are
  absent from ``december_chart_inputs.csv`` and an ablation showed they add no
  measurable accuracy (see reports/ablation2.csv).  Keeping one feature set for
  both prediction files avoids training-deployment skew.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "posted_rate"
CAT_COLS = ["pickup", "delivery", "equipment"]
FEATURES = [
    "distance",
    "log_distance",
    "weight",
    "equipment",
    "pickup",
    "delivery",
    "dow",
    "is_weekend",
]


def clean_weight(series: pd.Series) -> pd.Series:
    """Fix missing and sign-flipped weights.

    ~0.6% of training weights are negative (e.g. -36,485 lb). A load cannot
    have negative weight, so the sign is a data-entry error; ``abs`` recovers a
    realistic value instead of discarding the row. Missing weights are left as
    NaN and handled natively by LightGBM.
    """
    return series.abs()


def build_frame(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy()
    out["weight"] = clean_weight(out["weight"])
    out["log_distance"] = np.log1p(out["distance"])
    out["dow"] = out["date"].dt.day_of_week.astype("int8")
    out["is_weekend"] = (out["dow"] >= 5).astype("int8")
    return out


def align_categories(frames: list[pd.DataFrame], reference: pd.DataFrame | None = None) -> list[pd.DataFrame]:
    """Give every frame the same categorical categories.

    Categories are derived from ``reference`` (the first frame by default) so that
    validation-only values never influence the encoding. Categorical codes must
    match between fit and predict; unseen values become NaN (handled natively by
    LightGBM) rather than silently receiving a wrong integer code.
    """
    ref = reference if reference is not None else frames[0]
    for col in CAT_COLS:
        categories = sorted(ref[col].dropna().unique())
        dtype = pd.CategoricalDtype(categories=categories, ordered=False)
        for frame in frames:
            known = frame[col].where(frame[col].isin(categories))
            frame[col] = known.astype(dtype)
    return frames
