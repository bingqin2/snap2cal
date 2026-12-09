"""Compare every method that has predictions for a split: metrics, 95% CIs, significance vs. the best.

    python -m snap2cal.evaluate --split val     # Nutrition5k (model selection)
    python -m snap2cal.evaluate --split test    # your dining-hall photos (final results)

Writes results/tables/<split>_*.{csv,md} and results/figures/<split>_*.png.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import TARGETS  # noqa: E402
from .config import base_parser, load_config, results_path  # noqa: E402
from .metrics import ape, bootstrap_ci, paired_comparison, summarize  # noqa: E402
from .predictions import load_predictions  # noqa: E402


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    def fmt(v):
        return format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    preds = load_predictions(cfg, args.split)
    if not preds:
        raise SystemExit(f"No predictions in {cfg['results_dir']}/preds/{args.split}/ - run baselines/train first.")

    rows = []
    for name, df in preds.items():
        y, p, g = df["true_kcal_per_g"].to_numpy(), df["pred_kcal_per_g"].to_numpy(), df["group"].to_numpy()
        lo, hi = bootstrap_ci(y, p, g, "mape", args.n_boot)
        row = {"method": name, **summarize(y, p), "mape_ci_lo": lo, "mape_ci_hi": hi}
        for tgt in TARGETS[1:]:
            ok = df[f"true_{tgt}"].notna() & df[f"pred_{tgt}"].notna()
            row[f"mae_{tgt}"] = float(np.mean(np.abs(df.loc[ok, f"pred_{tgt}"] - df.loc[ok, f"true_{tgt}"]))) if ok.any() else np.nan
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("mape").reset_index(drop=True)
    best = table.loc[0, "method"]

    # Paired tests on the images every method predicted.
    common = set.intersection(*(set(df["image_id"]) for df in preds.values()))
    ref = preds[best].set_index("image_id").loc[sorted(common)]
    vs = []
    for name, df in preds.items():
        if name == best:
            continue
        other = df.set_index("image_id").loc[ref.index]
        r = paired_comparison(ref["true_kcal_per_g"], other["pred_kcal_per_g"], ref["pred_kcal_per_g"],
                              ref["group"], args.n_boot)
        vs.append({"method": name, "vs": best, **r})
    vs = pd.DataFrame(vs)

    tables = results_path(cfg, "tables", "x").parent
    figs = results_path(cfg, "figures", "x").parent
    table.to_csv(tables / f"{args.split}_metrics.csv", index=False)
    md = [f"## {args.split}: kcal/g (sorted by MAPE; CI = 95% group bootstrap)\n", to_markdown(table)]
    if len(vs):
        vs.to_csv(tables / f"{args.split}_vs_best.csv", index=False)
        md += [f"\n## Paired comparison vs. best ({best}); mape_diff > 0 means worse than best\n", to_markdown(vs, ".4f")]

    # Breakdown by camera angle (overhead vs. angled phone photos) when the split has both.
    angles = preds[best]["angle"].dropna().unique()
    if len(angles) > 1:
        by = pd.DataFrame({
            name: df.assign(ape=ape(df["true_kcal_per_g"], df["pred_kcal_per_g"])).groupby("angle")["ape"].mean()
            for name, df in preds.items()}).T
        by.index.name = "method"
        by = by.reset_index()
        by.to_csv(tables / f"{args.split}_mape_by_angle.csv", index=False)
        md += ["\n## MAPE by photo angle\n", to_markdown(by)]
    (tables / f"{args.split}_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # Figures: MAPE with CIs, and predicted vs. true for the best method.
    fig, ax = plt.subplots(figsize=(1.2 * len(table) + 2, 3.5))
    err = np.vstack([table["mape"] - table["mape_ci_lo"], table["mape_ci_hi"] - table["mape"]]) * 100
    ax.bar(table["method"], table["mape"] * 100, yerr=err, capsize=4, color="#4C72B0")
    ax.set_ylabel("MAPE on kcal/g (%)")
    ax.set_title(f"{args.split}: lower is better (95% CI)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(figs / f"{args.split}_mape.png", dpi=150)

    b = preds[best]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(b["true_kcal_per_g"], b["pred_kcal_per_g"], s=12, alpha=0.6)
    lim = [0, max(b["true_kcal_per_g"].max(), b["pred_kcal_per_g"].max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_xlabel("true kcal/g"), ax.set_ylabel("predicted kcal/g")
    ax.set_title(f"{args.split}: {best}")
    fig.tight_layout()
    fig.savefig(figs / f"{args.split}_scatter_{best}.png", dpi=150)
    print(f"\ntables -> {tables}   figures -> {figs}")


if __name__ == "__main__":
    main()
