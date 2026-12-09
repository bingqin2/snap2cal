"""Proposed model: pretrained backbone + multi-task head predicting kcal, fat, carb and protein per gram."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import TARGETS
from .backbones import build_backbone


class DensityRegressor(nn.Module):
    def __init__(self, backbone: str, head_hidden: int = 512, dropout: float = 0.1,
                 n_outputs: int = len(TARGETS), pretrained: bool = True):
        super().__init__()
        bb = build_backbone(backbone, pretrained=pretrained)
        self.spec, self.mean, self.std = backbone, bb.mean, bb.std
        self.backbone = bb.net
        self.head = nn.Sequential(
            nn.LayerNorm(bb.dim),
            nn.Dropout(dropout),
            nn.Linear(bb.dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, n_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x).float())

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(trainable)


class TargetScaler:
    """Optional log transform, then per-target standardization (fit on train only)."""

    def __init__(self, log: bool = True, eps: float = 0.05):
        self.log, self.eps = log, eps
        self.mu = self.sd = None

    def _fwd(self, y):
        return np.log(y + self.eps) if self.log else y

    def fit(self, Y: np.ndarray) -> "TargetScaler":
        Z = self._fwd(Y)
        self.mu, self.sd = np.nanmean(Z, axis=0), np.nanstd(Z, axis=0) + 1e-8
        return self

    def encode(self, Y: torch.Tensor) -> torch.Tensor:
        Z = torch.log(Y + self.eps) if self.log else Y
        return (Z - torch.as_tensor(self.mu, dtype=Z.dtype, device=Z.device)) / torch.as_tensor(
            self.sd, dtype=Z.dtype, device=Z.device)

    def decode(self, Z: np.ndarray) -> np.ndarray:
        Y = Z * self.sd + self.mu
        Y = np.exp(Y) - self.eps if self.log else Y
        return np.clip(Y, 0, None)

    def to_dict(self) -> dict:
        return {"log": self.log, "eps": self.eps, "mu": self.mu.tolist(), "sd": self.sd.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "TargetScaler":
        s = cls(d["log"], d["eps"])
        s.mu, s.sd = np.array(d["mu"]), np.array(d["sd"])
        return s


def masked_l1(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """L1 over targets that are known (dining-hall photos may lack macros); NaN targets are ignored."""
    mask = ~torch.isnan(target)
    w = weights.expand_as(target) * mask
    err = torch.abs(pred - torch.nan_to_num(target)) * w
    return err.sum() / w.sum().clamp_min(1e-8)


def load_checkpoint(path, device="cpu") -> tuple[DensityRegressor, TargetScaler, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = ckpt["model_args"]
    model = DensityRegressor(m["backbone"], m["head_hidden"], m["dropout"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), TargetScaler.from_dict(ckpt["scaler"]), ckpt
