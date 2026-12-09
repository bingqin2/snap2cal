"""Helpers for the dining-hall test set (see data/dining_hall/PROTOCOL.md).

    # 1. copy phone photos into data/dining_hall/raw/, then shrink + fix rotation:
    python -m snap2cal.dining resize
    # 2. fill in data/dining_hall/labels.csv, then validate and summarize it:
    python -m snap2cal.dining check
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from .data import load_dining_labels

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


def resize(src: Path, dst: Path, max_side: int) -> None:
    try:
        from pillow_heif import register_heif_opener  # iPhone HEIC photos
        register_heif_opener()
    except ImportError:
        pass
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in PHOTO_EXT)
    done = 0
    for p in files:
        out = dst / f"{p.stem}.jpg"
        if out.exists():
            continue
        try:
            img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        except Exception as e:  # noqa: BLE001
            hint = " (pip install pillow-heif for HEIC)" if p.suffix.lower() in {".heic", ".heif"} else ""
            print(f"skip {p.name}: {e}{hint}")
            continue
        img.thumbnail((max_side, max_side))
        img.save(out, quality=90)
        done += 1
    print(f"{done} new photos -> {dst} ({len(files)} found in {src})")


def check(root: Path) -> None:
    labels_csv = root / "labels.csv"
    if not labels_csv.exists():
        raise SystemExit(f"{labels_csv} not found; copy labels_template.csv to labels.csv and fill it in.")
    df = load_dining_labels(root)  # raises with a list of problems if anything is off

    on_disk = {p.stem for p in (root / "images").glob("*") if p.suffix.lower() in PHOTO_EXT}
    unlabeled = sorted(on_disk - set(df["image_id"]))
    d = df["kcal_per_g"]
    print(f"photos: {len(df)}   distinct items: {df['group'].nunique()}")
    print(f"kcal/g: min {d.min():.2f}  median {d.median():.2f}  max {d.max():.2f}")
    print("density bands:", pd.cut(d, [0, 1, 2.5, 10], labels=["<1 (veg, soup, fruit)", "1-2.5", ">2.5 (fried, dessert)"])
          .value_counts().sort_index().to_dict())
    print("angles:", df["angle"].value_counts().to_dict())
    print("serving_g source:", df["serving_g_source"].replace("", "unspecified").value_counts().to_dict())
    print("macros known for", int(df["protein_per_g"].notna().sum()), "photos")
    single = df["group"].value_counts()
    if (single == 1).any():
        print(f"items with only one photo ({(single == 1).sum()}): consider adding an angled shot")
    if unlabeled:
        print(f"{len(unlabeled)} images have no row in labels.csv, e.g. {unlabeled[:5]}")
    if len(df) < 150:
        print(f"note: {len(df)} photos so far; the protocol targets at least 150 across 50+ items")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["resize", "check"])
    ap.add_argument("--root", default="data/dining_hall")
    ap.add_argument("--max-side", type=int, default=1024)
    args = ap.parse_args()
    root = Path(args.root)
    if args.command == "resize":
        resize(root / "raw", root / "images", args.max_side)
    else:
        check(root)


if __name__ == "__main__":
    main()
