from pathlib import Path

from snap2cal.config import load_config

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_overrides_parse_types():
    cfg = load_config(DEFAULT, [
        "train.lr_backbone=1e-4",          # PyYAML alone would leave this a string
        "train.epochs=3",
        "train.log_targets=false",
        "model.backbone=timm:efficientnet_b0",
        "baselines.knn_ks=[1, 5]",
    ])
    assert cfg["train"]["lr_backbone"] == 1e-4 and isinstance(cfg["train"]["lr_backbone"], float)
    assert cfg["train"]["epochs"] == 3
    assert cfg["train"]["log_targets"] is False
    assert cfg["model"]["backbone"] == "timm:efficientnet_b0"
    assert cfg["baselines"]["knn_ks"] == [1, 5]


def test_default_numbers_are_numbers():
    cfg = load_config(DEFAULT)
    for key in ("lr_backbone", "lr_head", "weight_decay", "macro_weight"):
        assert isinstance(cfg["train"][key], float), key
