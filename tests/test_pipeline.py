"""End-to-end smoke test on synthetic data: baselines -> fine-tune -> evaluate -> predict.
Uses randomly initialized ResNet-18 (no downloads); it checks the plumbing, not accuracy."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from snap2cal.fake_data import make

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True)


def test_full_pipeline(tmp_path):
    make(tmp_path / "data")
    res = tmp_path / "results"
    common = ["--config", "configs/smoke.yaml", "--set",
              f"data.n5k_root={tmp_path / 'data' / 'nutrition5k'}",
              f"data.dining_root={tmp_path / 'data' / 'dining_hall'}",
              f"results_dir={res}"]

    run("snap2cal.baselines", *common)
    run("snap2cal.train", *common[:2], "--name", "smoke_ft", *common[2:])

    # --eval-only rebuilds the test predictions from best.pt alone, without touching the run's config
    run_dir, test_csv = res / "runs" / "smoke_ft", res / "preds" / "test" / "smoke_ft.csv"
    trained, config_before = pd.read_csv(test_csv), (run_dir / "config.yaml").read_text()
    test_csv.unlink()
    run("snap2cal.train", *common[:2], "--name", "smoke_ft", "--eval-only", *common[2:])
    rescored = pd.read_csv(test_csv)
    assert np.allclose(rescored.filter(like="pred_"), trained.filter(like="pred_"), atol=1e-5, equal_nan=True)
    assert (run_dir / "config.yaml").read_text() == config_before
    assert "test" in json.loads((run_dir / "summary.json").read_text())

    for split in ("val", "test"):
        run("snap2cal.evaluate", *common[:2], "--split", split, "--n-boot", "200", *common[2:])

    methods = {p.stem for p in (res / "preds" / "test").glob("*.csv")}
    assert methods == {"mean", "ridge", "knn", "lookup_logreg", "smoke_ft"}
    metrics = pd.read_csv(res / "tables" / "test_metrics.csv")
    assert len(metrics) == 5 and metrics["mape"].notna().all()
    assert (res / "tables" / "test_mape_by_angle.csv").exists()
    assert (res / "figures" / "test_mape.png").exists()

    img = next((tmp_path / "data" / "dining_hall" / "images").glob("*.jpg"))
    out = subprocess.run([sys.executable, "-m", "snap2cal.predict", "--ckpt", str(res / "runs" / "smoke_ft" / "best.pt"),
                          "--image", str(img), "--grams", "250"], cwd=ROOT, check=True, capture_output=True, text=True)
    assert "kcal/g" in out.stdout and "250 g portion" in out.stdout
