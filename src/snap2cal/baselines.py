"""Baselines on frozen image embeddings.

    python -m snap2cal.baselines --config configs/default.yaml

Methods (pick with ``baselines.methods``):
    mean             always predict the training-set mean density (trivial baseline)
    ridge            ridge regression on frozen embeddings, alpha chosen on val
    knn              k-nearest-neighbor regression (cosine), k chosen on val
    lookup_logreg    classify the food (heaviest ingredient) with logistic regression, then look up
                     that class's median density in Nutrition5k  (suggested in proposal feedback)
    lookup_zeroshot  same lookup, but classify with CLIP zero-shot text prompts (clip: embedders only)

Hyperparameters are chosen by val MAPE on kcal/g; the sweep is saved to results/tuning/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor

from . import TARGETS
from .backbones import build_backbone, pick_device
from .config import base_parser, load_config, results_path, seed_everything
from .data import load_split
from .embed import cached_embeddings, embed_text
from .metrics import summarize
from .predictions import save_predictions

OTHER = "other"


def _kcal_score(y: np.ndarray, pred: np.ndarray) -> dict:
    return summarize(y[:, 0], pred[:, 0])


def _sweep(name, params, fit_predict, Y_val, log):
    """fit_predict(param) -> (val_pred, predict_fn). Keeps the param with the lowest val MAPE."""
    best = None
    for param in params:
        val_pred, predict = fit_predict(param)
        s = _kcal_score(Y_val, val_pred)
        log.append({"method": name, "param": param, **s})
        print(f"  {name:16s} param={param!s:<8} val MAE={s['mae']:.3f}  MAPE={s['mape']:.1%}")
        if best is None or s["mape"] < best[0]:
            best = (s["mape"], param, predict)
    print(f"  -> {name}: best param = {best[1]}")
    return best[2]


def lookup_table(train: pd.DataFrame, top_n: int, min_count: int) -> tuple[list[str], pd.Series, pd.DataFrame]:
    counts = train["label"].value_counts()
    classes = [c for c in counts.index[:top_n] if counts[c] >= min_count]
    cls = train["label"].where(train["label"].isin(classes), OTHER)
    table = train[TARGETS].groupby(cls).median()
    return classes, cls, table


def main() -> None:
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    bcfg, dcfg = cfg["baselines"], cfg["data"]

    splits = {s: load_split(cfg, s) for s in ("train", "val", "test")}
    splits = {s: df for s, df in splits.items() if df is not None}
    print({s: len(df) for s, df in splits.items()})

    device = pick_device()
    bb = build_backbone(bcfg["embedder"])
    cache = results_path(cfg, "cache", "embeddings", "x").parent
    X = {s: cached_embeddings(bb, df, s, cache, dcfg["image_size"], bcfg["batch_size"], device,
                              dcfg["num_workers"]) for s, df in splits.items()}
    Y = {s: df[TARGETS].to_numpy(dtype=float) for s, df in splits.items()}
    train = splits["train"]
    log: list[dict] = []

    def emit(method, predict):
        for s in ("val", "test"):
            if s in splits:
                save_predictions(cfg, s, method, splits[s], np.clip(predict(X[s]), 0, None))

    for method in bcfg["methods"]:
        print(f"[{method}]")
        if method == "mean":
            mu = np.nanmean(Y["train"], axis=0)
            emit(method, lambda Z: np.tile(mu, (len(Z), 1)))

        elif method == "ridge":
            def fit_ridge(alpha):
                m = Ridge(alpha=alpha).fit(X["train"], Y["train"])
                return m.predict(X["val"]), m.predict
            emit(method, _sweep(method, bcfg["ridge_alphas"], fit_ridge, Y["val"], log))

        elif method == "knn":
            def fit_knn(k):
                k = min(k, len(train))
                m = KNeighborsRegressor(n_neighbors=k, weights="distance", metric="cosine").fit(X["train"], Y["train"])
                return m.predict(X["val"]), m.predict
            emit(method, _sweep(method, bcfg["knn_ks"], fit_knn, Y["val"], log))

        elif method == "lookup_logreg":
            classes, cls, table = lookup_table(train, bcfg["lookup_top_n"], bcfg["lookup_min_count"])
            print(f"  {len(classes)} food classes + '{OTHER}'")

            def fit_lookup(C):
                clf = LogisticRegression(C=C, max_iter=3000).fit(X["train"], cls)
                predict = lambda Z: table.loc[clf.predict(Z)].to_numpy()  # noqa: E731
                return predict(X["val"]), predict
            emit(method, _sweep(method, [0.1, 1.0, 10.0], fit_lookup, Y["val"], log))

        elif method == "lookup_zeroshot":
            if not bb.is_clip:
                print(f"  skipped: {bb.spec} is not a CLIP model")
                continue
            classes, _, table = lookup_table(train, bcfg["lookup_top_n"], bcfg["lookup_min_count"])
            T = embed_text(bb, [bcfg["zeroshot_template"].format(c) for c in classes], device)
            predict = lambda Z: table.loc[[classes[i] for i in (Z @ T.T).argmax(1)]].to_numpy()  # noqa: E731
            s = _kcal_score(Y["val"], predict(X["val"]))
            log.append({"method": method, "param": "", **s})
            print(f"  val MAE={s['mae']:.3f}  MAPE={s['mape']:.1%}")
            emit(method, predict)
        else:
            raise ValueError(f"unknown baseline {method!r}")

    if log:
        path = results_path(cfg, "tuning", "baselines_val.csv")
        pd.DataFrame(log).to_csv(path, index=False)
        print(f"val sweep -> {path}")


if __name__ == "__main__":
    main()
