"""Every method writes one CSV per split to ``<results_dir>/preds/<split>/<method>.csv`` with
``true_*`` and ``pred_*`` columns; evaluate.py compares whatever is there."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import TARGETS
from .config import results_path


def save_predictions(cfg: dict, split: str, method: str, df: pd.DataFrame, pred: np.ndarray) -> Path:
    pred = np.asarray(pred, dtype=float).reshape(len(df), -1)
    out = df[["image_id", "group", "angle", "label"]].copy()
    for j, t in enumerate(TARGETS):
        out[f"true_{t}"] = df[t].to_numpy()
        out[f"pred_{t}"] = pred[:, j] if j < pred.shape[1] else np.nan
    path = results_path(cfg, "preds", split, f"{method}.csv")
    out.to_csv(path, index=False)
    return path


def load_predictions(cfg: dict, split: str) -> dict[str, pd.DataFrame]:
    folder = Path(cfg.get("results_dir", "results")) / "preds" / split
    return {p.stem: pd.read_csv(p, dtype={"image_id": str}) for p in sorted(folder.glob("*.csv"))}
