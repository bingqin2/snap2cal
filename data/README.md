# Data

| Split | Source | Role | Location |
|---|---|---|---|
| train | Nutrition5k official RGB **train** split (overhead cafeteria photos) | training | `data/raw/nutrition5k/` |
| val | Nutrition5k official RGB **test** split | model / hyperparameter selection | `data/raw/nutrition5k/` |
| test | **UIUC dining-hall photos you collect** | final evaluation only | `data/dining_hall/` |

```bash
bash scripts/download_nutrition5k.sh      # ~1.4 GB: metadata, splits, overhead rgb.png
```

Labels: Nutrition5k weighed every ingredient, so per-gram targets are `total_X / total_mass`.
Dishes with mass under 10 g or density above 9.5 kcal/g are dropped as label errors
(`data.min_mass_g`, `data.max_kcal_per_g`). The dining-hall labels are described in
[dining_hall/PROTOCOL.md](dining_hall/PROTOCOL.md).

The spec forbids a final test set that someone else curated for ML. Nutrition5k is used **only**
for training and validation. The test set is photos and labels you collected yourselves.

`data/fake/` (from `python -m snap2cal.fake_data`) is synthetic data for smoke tests only.
