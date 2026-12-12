"""Image backbones, named by a short spec string:

    "clip:ViT-B-16/openai"     open_clip model / pretrained tag (image size must be 224)
    "timm:efficientnet_b0"     any timm model, ImageNet-pretrained
    "timm:resnet18@random"     random init (only for smoke tests)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass
class Backbone:
    spec: str
    net: nn.Module          # image batch -> feature batch
    dim: int
    mean: tuple
    std: tuple
    clip_model: nn.Module | None = None   # full CLIP model, for zero-shot text prompts
    tokenizer: Callable | None = None

    @property
    def is_clip(self) -> bool:
        return self.clip_model is not None


def build_backbone(spec: str, pretrained: bool = True) -> Backbone:
    """``pretrained=False`` skips the weight download (used when a checkpoint will be loaded)."""
    kind, _, name = spec.partition(":")
    if kind == "clip":
        import open_clip

        arch, _, tag = name.partition("/")
        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=(tag or None) if pretrained else None)
        visual = model.visual
        return Backbone(
            spec=spec,
            net=visual,
            dim=visual.output_dim,
            mean=tuple(getattr(visual, "image_mean", None) or CLIP_MEAN),
            std=tuple(getattr(visual, "image_std", None) or CLIP_STD),
            clip_model=model,
            tokenizer=open_clip.get_tokenizer(arch),
        )
    if kind == "timm":
        import timm

        arch, _, flag = name.partition("@")
        net = timm.create_model(arch, pretrained=pretrained and flag != "random", num_classes=0)
        cfg = timm.data.resolve_model_data_config(net)
        return Backbone(spec=spec, net=net, dim=net.num_features,
                        mean=tuple(cfg["mean"]), std=tuple(cfg["std"]))
    raise ValueError(f"backbone spec must start with clip: or timm:, got {spec!r}")


def pick_device() -> torch.device:
    """CUDA, then MPS, then CPU. Set SNAP2CAL_DEVICE (e.g. cpu) to override."""
    if os.environ.get("SNAP2CAL_DEVICE"):
        return torch.device(os.environ["SNAP2CAL_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
