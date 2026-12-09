import numpy as np

from snap2cal.metrics import bootstrap_ci, paired_comparison, summarize


def test_summarize_known_values():
    y = np.array([1.0, 2.0, 4.0])
    p = np.array([1.1, 1.0, 4.0])
    s = summarize(y, p)
    assert np.isclose(s["mae"], (0.1 + 1.0 + 0.0) / 3)
    assert np.isclose(s["mape"], (0.1 + 0.5 + 0.0) / 3)
    assert np.isclose(s["within_20pct"], 2 / 3)


def test_bootstrap_ci_brackets_estimate():
    rng = np.random.default_rng(0)
    y = rng.uniform(0.5, 4, 200)
    p = y * rng.normal(1, 0.2, 200)
    groups = np.arange(200) // 2
    lo, hi = bootstrap_ci(y, p, groups, n_boot=500)
    assert lo <= summarize(y, p)["mape"] <= hi


def test_paired_comparison_detects_better_model():
    rng = np.random.default_rng(1)
    y = rng.uniform(0.5, 4, 120)
    good = y * rng.normal(1, 0.05, 120)
    bad = y * rng.normal(1, 0.4, 120)
    groups = np.arange(120) // 3
    r = paired_comparison(y, bad, good, groups, n_boot=500)
    assert r["mape_diff"] > 0 and r["ci_lo"] > 0
    assert r["p_bootstrap"] < 0.05 and r["p_wilcoxon"] < 0.05
