"""Metrics, bootstrap confidence intervals and paired significance tests.

Resampling is by ``group`` (a dining-hall item photographed several times counts once), so the
CIs and p-values are not overconfident when the test set has repeated items.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def ape(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Absolute percentage error per sample, as a fraction (0.2 = 20%)."""
    return np.abs(p - y) / y


def summarize(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    e = ape(y, p)
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(p - y))),
        "mape": float(np.mean(e)),
        "median_ape": float(np.median(e)),
        "within_20pct": float(np.mean(e <= 0.20)),
    }


def _group_index(groups) -> list[np.ndarray]:
    groups = np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    return [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]


def _bootstrap_indices(groups, n_boot: int, seed: int):
    idx = _group_index(groups)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx), len(idx))
        yield np.concatenate([idx[i] for i in pick])


def bootstrap_ci(y, p, groups, stat="mape", n_boot=2000, alpha=0.05, seed=0) -> tuple[float, float]:
    y, p = np.asarray(y), np.asarray(p)
    vals = [summarize(y[i], p[i])[stat] for i in _bootstrap_indices(groups, n_boot, seed)]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_comparison(y, pa, pb, groups, n_boot=2000, alpha=0.05, seed=0) -> dict[str, float]:
    """Is model A's MAPE different from model B's on the same images?

    Returns the MAPE difference (A - B; negative = A better), its group-bootstrap CI and two-sided
    p-value, and a Wilcoxon signed-rank p-value on per-group mean APE.
    """
    y, pa, pb, groups = map(np.asarray, (y, pa, pb, groups))
    ea, eb = ape(y, pa), ape(y, pb)
    diffs = np.array([ea[i].mean() - eb[i].mean() for i in _bootstrap_indices(groups, n_boot, seed)])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p_boot = min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))

    per_group = _group_index(groups)
    ga = np.array([ea[i].mean() for i in per_group])
    gb = np.array([eb[i].mean() for i in per_group])
    try:
        p_wil = float(stats.wilcoxon(ga, gb).pvalue) if len(per_group) >= 6 else float("nan")
    except ValueError:  # all differences zero
        p_wil = 1.0
    return {
        "mape_diff": float(ea.mean() - eb.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_bootstrap": float(p_boot),
        "p_wilcoxon": p_wil,
        "n_groups": len(per_group),
    }
