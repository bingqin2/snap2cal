"""The application: photo + portion weight -> calories.

    python -m snap2cal.predict --ckpt results/runs/clip_ft/best.pt --image lunch.jpg --grams 350
"""

from __future__ import annotations

import argparse

import torch

from . import TARGETS
from .backbones import pick_device
from .data import build_transform, open_rgb
from .model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True, nargs="+")
    ap.add_argument("--grams", type=float, help="portion weight; omit to get per-gram values only")
    args = ap.parse_args()

    device = pick_device()
    model, scaler, ckpt = load_checkpoint(args.ckpt, device)
    tf = build_transform(False, ckpt["image_size"], model.mean, model.std)
    with torch.no_grad():
        x = torch.stack([tf(open_rgb(p)) for p in args.image]).to(device)
        pred = scaler.decode(model(x).float().cpu().numpy())

    for path, row in zip(args.image, pred):
        per_g = dict(zip(TARGETS, row))
        line = (f"{path}: {per_g['kcal_per_g']:.2f} kcal/g  (fat {per_g['fat_per_g']:.3f}, "
                f"carb {per_g['carb_per_g']:.3f}, protein {per_g['protein_per_g']:.3f} g/g)")
        if args.grams:
            line += (f"\n  {args.grams:.0f} g portion -> {per_g['kcal_per_g'] * args.grams:.0f} kcal, "
                     f"{per_g['fat_per_g'] * args.grams:.1f} g fat, {per_g['carb_per_g'] * args.grams:.1f} g carb, "
                     f"{per_g['protein_per_g'] * args.grams:.1f} g protein")
        print(line)


if __name__ == "__main__":
    main()
