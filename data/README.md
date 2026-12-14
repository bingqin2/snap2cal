# Data

| Split | Source | Role | Location |
|---|---|---|---|
| train | Nutrition5k official RGB **train** split (overhead cafeteria photos) | training | `data/raw/nutrition5k/` |
| val | Nutrition5k official RGB **test** split | model / hyperparameter selection | `data/raw/nutrition5k/` |
| test | **Web food photos we collected and labeled** (restaurant menu photos + Wikimedia Commons) | final evaluation only | `data/dining_hall/` (from Drive) |

```bash
bash scripts/download_nutrition5k.sh      # ~1.4 GB: metadata, splits, overhead rgb.png
```

Labels: Nutrition5k weighed every ingredient, so per-gram targets are `total_X / total_mass`.
Dishes with mass under 10 g or density above 9.5 kcal/g are dropped as label errors
(`data.min_mass_g`, `data.max_kcal_per_g`). The test-set labels (posted restaurant nutrition, or
USDA values per 100 g) are described in [dining_hall/PROTOCOL.md](dining_hall/PROTOCOL.md).

The course requires a final test set the team collected itself, not an existing ML dataset. Nutrition5k is used **only**
for training and validation. The test set is photos we gathered from restaurant sites and Wikimedia Commons and labeled
ourselves; it is not an existing ML dataset.

`data/fake/` (from `python -m snap2cal.fake_data`) is synthetic data for smoke tests only.
