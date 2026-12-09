import numpy as np
import pandas as pd
import pytest

from snap2cal.data import load_dining_labels, load_n5k_split, read_n5k_metadata
from snap2cal.fake_data import make


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    out = tmp_path_factory.mktemp("fake")
    make(out)
    return out


def test_metadata_parses_variable_length_rows(fake):
    meta = read_n5k_metadata(fake / "nutrition5k")
    assert len(meta) == 80
    assert (meta["n_ingredients"] == 2).all()
    # the dominant ingredient is the heaviest one, not the oil
    assert "olive oil" not in set(meta["dominant_ingredient"])


def test_n5k_split_filters_and_targets(fake):
    train = load_n5k_split(fake / "nutrition5k", "train")
    # dish 3 has zero mass and dish 5 has no image -> both dropped
    assert len(train) == 58
    assert not train["image_id"].isin(["dish_1550000003", "dish_1550000005"]).any()
    assert train["kcal_per_g"].between(0.1, 5).all()
    # per-gram macros = dish total / dish mass (synthetic chicken dishes are 3.6% fat)
    chicken = train[train["label"] == "chicken"]
    assert np.allclose(chicken["fat_per_g"], 0.036)


def test_dining_labels_compute_density(fake):
    df = load_dining_labels(fake / "dining_hall")
    assert len(df) == 24
    assert set(df["angle"]) == {"overhead", "angled"}
    assert df["group"].nunique() == 12
    assert df["protein_per_g"].isna().sum() == 6  # rows with blank macros stay NaN


def test_dining_labels_report_problems(tmp_path):
    (tmp_path / "images").mkdir()
    pd.DataFrame([{"image_file": "a.jpg", "item_name": "rice", "angle": "overhead",
                   "serving_kcal": 200, "serving_g": None}]).to_csv(tmp_path / "labels.csv", index=False)
    with pytest.raises(ValueError, match="serving_g is blank"):
        load_dining_labels(tmp_path)
