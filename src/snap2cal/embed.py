"""Frozen image (and CLIP text) embeddings, cached to disk per backbone and split."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .backbones import Backbone
from .data import FoodImages, build_transform


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


@torch.no_grad()
def embed_images(bb: Backbone, df: pd.DataFrame, image_size: int, batch_size: int,
                 device: torch.device, num_workers: int = 0) -> np.ndarray:
    tf = build_transform(False, image_size, bb.mean, bb.std)
    loader = DataLoader(FoodImages(df, tf), batch_size=batch_size, num_workers=num_workers)
    net = bb.net.to(device).eval()
    feats = [net(x.to(device)).float().cpu().numpy() for x, _, _ in tqdm(loader, desc="embed", leave=False)]
    return _l2(np.concatenate(feats))


@torch.no_grad()
def embed_text(bb: Backbone, prompts: list[str], device: torch.device) -> np.ndarray:
    if not bb.is_clip:
        raise ValueError(f"{bb.spec} has no text encoder; zero-shot needs a clip: backbone")
    model = bb.clip_model.to(device).eval()
    return _l2(model.encode_text(bb.tokenizer(prompts).to(device)).float().cpu().numpy())


def cached_embeddings(bb: Backbone, df: pd.DataFrame, split: str, cache_dir: Path, image_size: int,
                      batch_size: int, device: torch.device, num_workers: int = 0) -> np.ndarray:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", bb.spec)
    path = Path(cache_dir) / f"{safe}_{split}_{image_size}.npz"
    ids = df["image_id"].astype(str).to_numpy()
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if np.array_equal(z["ids"], ids):
            return z["feats"]
    feats = embed_images(bb, df, image_size, batch_size, device, num_workers)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ids=ids, feats=feats)
    return feats
