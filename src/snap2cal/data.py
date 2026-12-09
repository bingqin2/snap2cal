"""Datasets for Snap-to-Calories.

Every split is a DataFrame with the same columns, so baselines, training and evaluation treat
Nutrition5k and the dining-hall photos alike:

    image_id, image_path, group, angle, label, kcal_per_g, fat_per_g, carb_per_g, protein_per_g

``group`` is the unit of independence for bootstrap CIs and significance tests (several photos of
one dining-hall item are not independent samples). ``label`` is a food name: the heaviest
ingredient for a Nutrition5k dish, the item name for a dining-hall photo.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from . import TARGETS

COLUMNS = ["image_id", "image_path", "group", "angle", "label", *TARGETS]

# Nutrition5k dish_metadata_cafe*.csv rows look like
#   dish_id, total_calories, total_mass, total_fat, total_carb, total_protein,
#   then 7 fields per ingredient: ingr_id, ingr_name, grams, calories, fat, carb, protein
_N5K_INGR_FIELDS = 7


def read_n5k_metadata(n5k_root: str | Path) -> pd.DataFrame:
    """Parse both Nutrition5k cafe metadata files (rows have a variable number of fields)."""
    meta_dir = Path(n5k_root) / "metadata"
    files = sorted(meta_dir.glob("dish_metadata_cafe*.csv"))
    if not files:
        raise FileNotFoundError(f"No dish_metadata_cafe*.csv in {meta_dir}. Run scripts/download_nutrition5k.sh")
    rows = []
    for path in files:
        with open(path, newline="") as f:
            for rec in csv.reader(f):
                if not rec or not rec[0].startswith("dish_"):
                    continue
                cal, mass, fat, carb, protein = (float(x) for x in rec[1:6])
                ingr = rec[6:]
                names, grams = [], []
                for i in range(0, len(ingr) - _N5K_INGR_FIELDS + 1, _N5K_INGR_FIELDS):
                    names.append(ingr[i + 1].strip())
                    grams.append(float(ingr[i + 2]))
                rows.append({
                    "dish_id": rec[0],
                    "total_calories": cal,
                    "total_mass": mass,
                    "total_fat": fat,
                    "total_carb": carb,
                    "total_protein": protein,
                    "n_ingredients": len(names),
                    "dominant_ingredient": names[int(np.argmax(grams))] if names else "unknown",
                    "cafe": path.stem.replace("dish_metadata_", ""),
                })
    return pd.DataFrame(rows).drop_duplicates("dish_id").set_index("dish_id")


def load_n5k_split(n5k_root: str | Path, split: str, min_mass_g: float = 10,
                   max_kcal_per_g: float = 9.5) -> pd.DataFrame:
    """Nutrition5k overhead RGB images for the official ``train`` or ``test`` split."""
    root = Path(n5k_root)
    meta = read_n5k_metadata(root)
    ids_file = root / "dish_ids" / "splits" / f"rgb_{split}_ids.txt"
    ids = [line.strip() for line in ids_file.read_text().splitlines() if line.strip()]

    df = meta.loc[meta.index.intersection(ids)].copy()
    df["image_path"] = [str(root / "imagery" / "realsense_overhead" / d / "rgb.png") for d in df.index]
    has_image = df["image_path"].map(lambda p: Path(p).exists())
    n_total = len(df)
    df = df[has_image & (df["total_mass"] >= min_mass_g)]
    m = df["total_mass"]
    df["kcal_per_g"] = df["total_calories"] / m
    df["fat_per_g"] = df["total_fat"] / m
    df["carb_per_g"] = df["total_carb"] / m
    df["protein_per_g"] = df["total_protein"] / m
    df = df[(df["kcal_per_g"] > 0) & (df["kcal_per_g"] <= max_kcal_per_g)]
    if len(df) < n_total:
        print(f"[n5k:{split}] kept {len(df)}/{n_total} dishes "
              f"(dropped missing images, mass < {min_mass_g} g, or kcal/g outside (0, {max_kcal_per_g}])")

    df = df.reset_index().rename(columns={"dish_id": "image_id", "dominant_ingredient": "label"})
    df["group"] = df["image_id"]
    df["angle"] = "overhead"
    return df[COLUMNS + ["total_mass"]].reset_index(drop=True)


DINING_REQUIRED = ["image_file", "item_name", "angle", "serving_kcal", "serving_g"]
DINING_MACROS = {"fat_per_g": "serving_fat_g", "carb_per_g": "serving_carb_g", "protein_per_g": "serving_protein_g"}


def load_dining_labels(dining_root: str | Path, max_kcal_per_g: float = 9.5,
                       check_images: bool = True) -> pd.DataFrame:
    """Your own UIUC dining-hall photos: ``<dining_root>/labels.csv`` + ``<dining_root>/images/``.

    Ground truth density = posted kcal per serving / grams per serving (see data/dining_hall/PROTOCOL.md).
    """
    root = Path(dining_root)
    labels = pd.read_csv(root / "labels.csv", skipinitialspace=True)
    missing = [c for c in DINING_REQUIRED if c not in labels.columns]
    if missing:
        raise ValueError(f"{root / 'labels.csv'} is missing columns {missing}")
    labels = labels.dropna(subset=["image_file"])

    problems = []
    for col in ("item_name", "angle", "serving_kcal", "serving_g"):
        blank = labels.loc[labels[col].isna(), "image_file"].tolist()
        if blank:
            problems.append(f"{col} is blank for {blank[:5]}{' ...' if len(blank) > 5 else ''}")
    if (labels["serving_g"] <= 0).any():
        problems.append("serving_g must be a positive number of grams")
    if problems:
        raise ValueError("labels.csv problems:\n  - " + "\n  - ".join(problems))
    df = pd.DataFrame({
        "image_id": labels["image_file"].map(lambda s: Path(s).stem),
        "image_path": labels["image_file"].map(lambda s: str(root / "images" / s)),
        "group": labels["item_name"].str.strip().str.lower(),
        "angle": labels["angle"].fillna("unknown").str.strip().str.lower(),
        "label": labels["item_name"].str.strip(),
        "kcal_per_g": labels["serving_kcal"] / labels["serving_g"],
    })
    for target, col in DINING_MACROS.items():
        df[target] = labels[col] / labels["serving_g"] if col in labels.columns else np.nan
    df["serving_g_source"] = labels.get("serving_g_source", pd.Series("", index=labels.index)).fillna("")

    bad_density = df[(df["kcal_per_g"] <= 0) | (df["kcal_per_g"] > max_kcal_per_g)]
    if len(bad_density):
        problems.append(f"implausible kcal/g for {bad_density['image_id'].tolist()}")
    if df["image_id"].duplicated().any():
        problems.append(f"duplicate image files: {df.loc[df['image_id'].duplicated(), 'image_id'].tolist()}")
    if check_images:
        absent = [p for p in df["image_path"] if not Path(p).exists()]
        if absent:
            problems.append(f"{len(absent)} images listed in labels.csv not found, e.g. {absent[:3]}")
    if problems:
        raise ValueError("labels.csv problems:\n  - " + "\n  - ".join(problems))
    return df.reset_index(drop=True)


def load_split(cfg: dict, split: str) -> pd.DataFrame | None:
    """train / val come from Nutrition5k; test is the dining-hall set (None until you have labels)."""
    d = cfg["data"]
    if split == "train":
        return load_n5k_split(d["n5k_root"], "train", d["min_mass_g"], d["max_kcal_per_g"])
    if split == "val":
        return load_n5k_split(d["n5k_root"], "test", d["min_mass_g"], d["max_kcal_per_g"])
    if split == "test":
        if not (Path(d["dining_root"]) / "labels.csv").exists():
            warnings.warn(f"No {d['dining_root']}/labels.csv yet; skipping the dining-hall test split.")
            return None
        df = load_dining_labels(d["dining_root"], d["max_kcal_per_g"])
        return df if len(df) else None
    raise ValueError(f"unknown split {split!r}")


# --------------------------------------------------------------------------------------- images

def open_rgb(path: str | Path) -> Image.Image:
    img = Image.open(path)
    img.load()
    return img.convert("RGB")


def build_transform(train: bool, image_size: int, mean, std, augment: str = "strong"):
    """Eval: resize + center crop. Train: augmentations that push Nutrition5k's fixed overhead
    camera toward varied phone photos (perspective = camera tilt, jitter/blur = lighting, phone).
    Hue jitter stays small because color carries real signal (fried vs. steamed)."""
    norm = [T.ToTensor(), T.Normalize(mean, std)]
    if not train or augment == "none":
        return T.Compose([T.Resize(image_size), T.CenterCrop(image_size), *norm])
    if augment == "light":
        return T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            *norm,
        ])
    if augment == "strong":
        return T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.4, 1.0), ratio=(0.75, 1.33)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),  # overhead plates have no canonical "up"
            T.RandomPerspective(distortion_scale=0.4, p=0.5),
            T.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.25, hue=0.02),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
            *norm,
        ])
    raise ValueError(f"augment must be strong | light | none, got {augment!r}")


class FoodImages(Dataset):
    """Returns (image tensor, targets tensor with NaN for unknown macros, row index)."""

    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["image_path"].tolist()
        self.targets = torch.tensor(df[TARGETS].to_numpy(dtype=np.float32))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(open_rgb(self.paths[i])), self.targets[i], i
