"""Synthetic stand-in for Nutrition5k + the dining-hall set, laid out exactly like the real data,
so the whole pipeline can be tested without downloads.

    python -m snap2cal.fake_data --out data/fake
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

# name, kcal/g, fat/g, carb/g, protein/g, base RGB color
FOODS = [
    ("broccoli", 0.35, 0.004, 0.07, 0.028, (60, 140, 50)),
    ("mixed greens", 0.20, 0.002, 0.04, 0.015, (90, 170, 70)),
    ("white rice", 1.30, 0.003, 0.28, 0.027, (235, 230, 215)),
    ("pasta", 1.55, 0.009, 0.31, 0.058, (230, 200, 130)),
    ("chicken", 1.65, 0.036, 0.0, 0.31, (210, 170, 120)),
    ("salmon", 2.05, 0.13, 0.0, 0.22, (240, 130, 100)),
    ("pizza", 2.65, 0.10, 0.33, 0.11, (200, 90, 50)),
    ("french fries", 3.10, 0.15, 0.41, 0.034, (230, 180, 60)),
    ("brownie", 4.10, 0.17, 0.60, 0.05, (90, 55, 35)),
    ("watermelon", 0.30, 0.002, 0.075, 0.006, (230, 70, 90)),
]


def _image(color, rng, size) -> Image.Image:
    base = np.array(color, dtype=float)
    img = np.clip(base + rng.normal(0, 25, (size, size, 3)), 0, 255)
    yy, xx = np.mgrid[:size, :size]
    plate = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 > (0.42 * size) ** 2
    img[plate] = 245
    return Image.fromarray(img.astype(np.uint8))


def make(out: Path, n_train=60, n_val=20, n_items=12, size=96, seed=0) -> None:
    rng = np.random.default_rng(seed)
    n5k = out / "nutrition5k"
    (n5k / "metadata").mkdir(parents=True, exist_ok=True)
    (n5k / "dish_ids" / "splits").mkdir(parents=True, exist_ok=True)

    ids = [f"dish_{1550000000 + i}" for i in range(n_train + n_val)]
    rows = []
    for i, dish in enumerate(ids):
        name, dens, fat, carb, prot, color = FOODS[i % len(FOODS)]
        mass = 0.0 if i == 3 else float(rng.uniform(80, 450))  # one zero-mass dish, like the real data
        jitter = rng.normal(1, 0.08)
        # dominant ingredient + a little oil, in Nutrition5k's 7-fields-per-ingredient layout
        main_g, oil_g = mass * 0.95, mass * 0.05
        rows.append([dish, dens * mass * jitter, mass, fat * mass, carb * mass, prot * mass,
                     "ingr_0000000001", name, main_g, dens * main_g, fat * main_g, carb * main_g, prot * main_g,
                     "ingr_0000000002", "olive oil", oil_g, 8.8 * oil_g, oil_g, 0.0, 0.0])
        if i != 5:  # one dish without an overhead image, like the real data
            d = n5k / "imagery" / "realsense_overhead" / dish
            d.mkdir(parents=True, exist_ok=True)
            _image(color, rng, size).save(d / "rgb.png")
    half = len(rows) // 2
    for k, chunk in ((1, rows[:half]), (2, rows[half:])):
        with open(n5k / "metadata" / f"dish_metadata_cafe{k}.csv", "w", newline="") as f:
            csv.writer(f).writerows(chunk)
    (n5k / "dish_ids" / "splits" / "rgb_train_ids.txt").write_text("\n".join(ids[:n_train]) + "\n")
    (n5k / "dish_ids" / "splits" / "rgb_test_ids.txt").write_text("\n".join(ids[n_train:]) + "\n")

    dining = out / "dining_hall"
    (dining / "images").mkdir(parents=True, exist_ok=True)
    header = ["image_file", "item_name", "dining_hall", "date", "angle", "serving_kcal", "serving_g",
              "serving_g_source", "serving_fat_g", "serving_carb_g", "serving_protein_g", "photo_portion_g", "notes"]
    with open(dining / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for j in range(n_items):
            name, dens, fat, carb, prot, color = FOODS[j % len(FOODS)]
            serving_g = float(rng.choice([85, 113, 150, 227]))
            for angle in ("overhead", "angled"):
                fname = f"20261209_ike_{name.replace(' ', '-')}{j}_{angle}.jpg"
                _image(color, rng, size).save(dining / "images" / fname)
                macros = ["", "", ""] if j % 4 == 0 else [round(x * serving_g, 1) for x in (fat, carb, prot)]
                w.writerow([fname, f"{name} {j}", "IKE", "2026-12-09", angle, round(dens * serving_g),
                            serving_g, "posted_grams", *macros, round(rng.uniform(100, 300)), "synthetic"])
    print(f"fake Nutrition5k ({len(ids)} dishes) and dining set ({2 * n_items} photos) -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/fake")
    args = ap.parse_args()
    make(Path(args.out))


if __name__ == "__main__":
    main()
