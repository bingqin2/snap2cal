"""Run a saved checkpoint on a whole split and write its predictions, without retraining.

    python -m snap2cal.predict_split --ckpt results/runs/clip_ft/best.pt              # test split
    python -m snap2cal.predict_split --ckpt results/runs/clip_ft/best.pt --split val

Writes ``results/preds/<split>/<name>.csv`` (name defaults to the run folder), the same file
train.py writes, so ``python -m snap2cal.evaluate --split <split>`` picks it up.

``--mean-from-val`` also writes the trivial "mean" baseline for the split: its prediction is the
training mean, which is the constant stored in ``results/preds/val/mean.csv``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import TARGETS
from .backbones import pick_device
from .config import base_parser, load_config
from .data import load_split
from .metrics import summarize
from .model import load_checkpoint
from .predictions import load_predictions, save_predictions
from .train import predict


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--ckpt", nargs="+", required=True, help="one or more best.pt files")
    ap.add_argument("--name", nargs="*", help="method names (default: each checkpoint's run folder)")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--device", help="cpu, cuda or mps (default: best available)")
    ap.add_argument("--mean-from-val", action="store_true", help="also write the mean baseline for this split")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    d = cfg["data"]

    df = load_split(cfg, args.split)
    if df is None:
        raise SystemExit(f"No {args.split} split found; check data paths in {args.config}.")
    device = torch.device(args.device) if args.device else pick_device()
    names = args.name or [Path(c).parent.name for c in args.ckpt]
    if len(names) != len(args.ckpt):
        raise SystemExit("--name needs one name per --ckpt")
    print(f"device={device}  {args.split}={len(df)} images")

    for ckpt_path, name in zip(args.ckpt, names):
        model, scaler, ckpt = load_checkpoint(ckpt_path, device)
        with torch.no_grad():
            pred = predict(model, scaler, df, ckpt["image_size"], 32, device, d["num_workers"])
        path = save_predictions(cfg, args.split, name, df, pred)
        s = summarize(df["kcal_per_g"].to_numpy(), pred[:, 0])
        print(f"{name:16s} MAE={s['mae']:.3f}  MAPE={s['mape']:.1%}  median={s['median_ape']:.1%}  -> {path}")

    if args.mean_from_val:
        val = load_predictions(cfg, "val").get("mean")
        if val is None:
            raise SystemExit("results/preds/val/mean.csv not found; run snap2cal.baselines first.")
        mu = np.array([val[f"pred_{t}"].iloc[0] for t in TARGETS])
        save_predictions(cfg, args.split, "mean", df, np.tile(mu, (len(df), 1)))
        print(f"mean             constant {dict(zip(TARGETS, mu.round(3)))}")


if __name__ == "__main__":
    main()
