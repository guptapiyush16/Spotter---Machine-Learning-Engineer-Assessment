"""Repository paths. Input CSVs are read from data/ when present, else the repo root."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"
SCORER = ROOT / "scorer_results"


def data_path(filename: str) -> Path:
    """Locate an input CSV, preferring data/ but falling back to the repo root."""
    candidate = DATA / filename
    return candidate if candidate.exists() else ROOT / filename
