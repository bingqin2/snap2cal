"""Fine-tune the proposed model on Nutrition5k, select on val, then predict val + test.

    python -m snap2cal.train --config configs/default.yaml --name clip_ft
    python -m snap2cal.train --name effnet_ft --set model.backbone=timm:efficientnet_b0 data.image_size=224
    python -m snap2cal.train --name clip_ft_noaug --set train.augment=none      # ablation
    python -m snap2cal.train --name clip_ft_single --set train.macro_weight=0   # ablation: kcal/g only

Each run writes results/runs/<name>/{best.pt, history.csv, config.yaml, summary.json} and
results/preds/{val,test}/<name>.csv for evaluate.py.

Score a saved checkpoint without retraining, e.g. once the dining-hall labels exist:

    python -m snap2cal.train --name clip_ft --eval-only                  # test split
    python -m snap2cal.train --name clip_ft --eval-only --splits val test

This loads results/runs/<name>/best.pt (architecture and image size come from the checkpoint),
rewrites results/preds/<split>/<name>.csv and adds the scores to summary.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import TARGETS
from .backbones import pick_device
from .config import base_parser, dump, load_config, results_path, seed_everything
from .data import FoodImages, build_transform, load_split
from .metrics import summarize
from .model import DensityRegressor, TargetScaler, load_checkpoint, masked_l1
from .predictions import save_predictions


@torch.no_grad()
def predict(model, scaler: TargetScaler, df: pd.DataFrame, image_size: int, batch_size: int,
            device, num_workers: int = 0) -> np.ndarray:
    tf = build_transform(False, image_size, model.mean, model.std)
    loader = DataLoader(FoodImages(df, tf), batch_size=batch_size, num_workers=num_workers)
    model.eval()
    out = [model(x.to(device)).float().cpu().numpy() for x, _, _ in loader]
    return scaler.decode(np.concatenate(out))


def score_splits(cfg: dict, name: str, model, scaler: TargetScaler, image_size: int,
          splits: list[tuple[str, pd.DataFrame]], device) -> dict:
    """Write results/preds/<split>/<name>.csv for each split and return its kcal/g metrics."""
    d, t = cfg["data"], cfg["train"]
    out = {}
    for split, df in splits:
        pred = predict(model, scaler, df, image_size, t["batch_size"], device, d["num_workers"])
        save_predictions(cfg, split, name, df, pred)
        out[split] = summarize(df["kcal_per_g"].to_numpy(), pred[:, 0])
    return out


def eval_only(cfg: dict, name: str, splits: list[str]) -> None:
    run_dir = Path(cfg.get("results_dir", "results")) / "runs" / name
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"No checkpoint at {ckpt_path}. Train it first, or unzip the shared models "
                         "into the repo root so it lands there.")
    data = []
    for split in splits:
        df = load_split(cfg, split)
        if df is None:
            raise SystemExit(f"Nothing to score for split {split!r}: "
                             f"{cfg['data']['dining_root']}/labels.csv is missing or empty.")
        data.append((split, df))

    device = pick_device()
    model, scaler, ckpt = load_checkpoint(ckpt_path, device)
    print(f"device={device}  {name}: {ckpt['model_args']['backbone']}, epoch {ckpt['epoch']}, "
          f"image_size {ckpt['image_size']}  " + "  ".join(f"{s}={len(df)}" for s, df in data))

    summary_path = run_dir / "summary.json"
    summary = (json.loads(summary_path.read_text()) if summary_path.exists()
               else {"name": name, "best_epoch": ckpt["epoch"]})
    summary.update(score_splits(cfg, name, model, scaler, ckpt["image_size"], data, device))
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--name", default="finetune", help="run name; also the method name in result tables")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training: score results/runs/<name>/best.pt on --splits")
    ap.add_argument("--splits", nargs="+", choices=["val", "test"],
                    help="splits to score with --eval-only (default: test)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    if args.splits and not args.eval_only:
        ap.error("--splits only applies with --eval-only")
    if args.eval_only:
        eval_only(cfg, args.name, args.splits or ["test"])
        return
    seed_everything(cfg["seed"])
    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    run_dir = results_path(cfg, "runs", args.name, "x").parent
    dump(cfg, run_dir / "config.yaml")

    train_df, val_df, test_df = (load_split(cfg, s) for s in ("train", "val", "test"))
    device = pick_device()
    print(f"device={device}  train={len(train_df)}  val={len(val_df)}  test={0 if test_df is None else len(test_df)}")

    model = DensityRegressor(m["backbone"], m["head_hidden"], m["dropout"]).to(device)
    scaler = TargetScaler(log=t["log_targets"]).fit(train_df[TARGETS].to_numpy(dtype=float))
    weights = torch.tensor([1.0] + [t["macro_weight"]] * (len(TARGETS) - 1), device=device)

    loader = DataLoader(
        FoodImages(train_df, build_transform(True, d["image_size"], model.mean, model.std, t["augment"])),
        batch_size=t["batch_size"], shuffle=True, drop_last=len(train_df) > t["batch_size"],
        num_workers=d["num_workers"], pin_memory=device.type == "cuda")

    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": t["lr_backbone"]},
        {"params": model.head.parameters(), "lr": t["lr_head"]},
    ], weight_decay=t["weight_decay"])
    total = t["epochs"] * len(loader)
    warm = t["warmup_epochs"] * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    use_amp = t["amp"] and device.type == "cuda"
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best, bad_epochs = [], math.inf, 0
    for epoch in range(t["epochs"]):
        frozen = epoch < t["freeze_backbone_epochs"]
        model.set_backbone_trainable(not frozen)
        model.train()
        if frozen:
            model.backbone.eval()  # keep BatchNorm statistics fixed while frozen
        t0, losses = time.time(), []
        for x, y, _ in tqdm(loader, desc=f"epoch {epoch}", leave=False):
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", enabled=use_amp):
                loss = masked_l1(model(x), scaler.encode(y), weights)
            opt.zero_grad(set_to_none=True)
            grad_scaler.scale(loss).backward()
            grad_scaler.step(opt)
            grad_scaler.update()
            sched.step()
            losses.append(loss.item())

        val_pred = predict(model, scaler, val_df, d["image_size"], t["batch_size"], device, d["num_workers"])
        s = summarize(val_df["kcal_per_g"].to_numpy(), val_pred[:, 0])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "frozen": frozen,
                        **{f"val_{k}": v for k, v in s.items() if k != "n"}, "sec": round(time.time() - t0, 1)})
        print(f"epoch {epoch:2d}  loss={history[-1]['train_loss']:.4f}  "
              f"val MAE={s['mae']:.3f}  MAPE={s['mape']:.1%}  ({history[-1]['sec']}s)")
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        score = s[t["select_metric"]]
        if score < best:
            best, bad_epochs = score, 0
            torch.save({
                "state_dict": model.state_dict(),
                "model_args": {"backbone": m["backbone"], "head_hidden": m["head_hidden"], "dropout": m["dropout"]},
                "scaler": scaler.to_dict(),
                "image_size": d["image_size"],
                "epoch": epoch,
                "config": cfg,
            }, run_dir / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= t["patience"]:
                print(f"early stop: no val improvement for {bad_epochs} epochs")
                break

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    summary = {"name": args.name, "best_epoch": ckpt["epoch"], f"best_val_{t['select_metric']}": best}
    splits = [(s, df) for s, df in (("val", val_df), ("test", test_df)) if df is not None]
    summary.update(score_splits(cfg, args.name, model, scaler, d["image_size"], splits, device))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
