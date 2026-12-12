# Progress log

`results/` is git-ignored, so the numbers that matter are copied here. Rerun the commands at the
bottom to regenerate them.

**Last updated:** Fri Dec 11, 2026. **Due:** Sun Dec 13, 11:59 pm.

## Status

| Step | State |
|---|---|
| Scaffold, tests, Colab notebook, dining-hall labeling protocol | Done |
| Download Nutrition5k (overhead RGB, metadata, splits) | Done |
| Baselines on frozen CLIP features (mean, ridge, kNN, classify+lookup) | Done |
| Fine-tune CLIP ViT-B/16, multi-task (proposed model) | Done |
| Comparisons: EfficientNet-B0, no augmentation, kcal-only | Done |
| Validation evaluation with CIs and significance tests | Done |
| **Dining-hall test photos + `data/dining_hall/labels.csv`** | **Not started** (critical path) |
| `dining check`, `evaluate --split test`, MAPE by photo angle | Waiting on the photos |
| Report, video, Gradescope submission | To do |

## Setup used

- Apple M5 laptop, PyTorch on MPS, Python 3.12, seed 441, `configs/default.yaml` unchanged except
  for the overrides listed per run.
- Fine-tuning: 15 epochs, batch 32, AdamW (backbone lr 1e-5, head lr 1e-3), backbone frozen for
  epoch 0, strong augmentation, macro loss weight 0.5, model selected by val MAPE.
- Time per run: CLIP about 140 s/epoch (about 36 min); EfficientNet-B0 about 50 s/epoch (about 13 min).

## Data

| Split | Source | Kept | Notes |
|---|---|---|---|
| train | Nutrition5k `rgb_train_ids` | 2743 of 4059 dishes | Dropped: no overhead image (most), mass < 10 g, kcal/g outside (0, 9.5] |
| val | Nutrition5k `rgb_test_ids` | 502 of 709 dishes | No dish overlaps train |
| test | UIUC dining-hall photos | 0 | Not collected yet |

- Predicting the training mean gives **78% MAPE** on val (35% median error). The proposal's
  "about 35%" matches the median, not the MAPE.
- 41% of val images have a train image with CLIP cosine similarity ≥ 0.95 (the same cafeteria
  serves the same dishes). Val is therefore optimistic; the dining-hall test set is the real
  measure of generalization.

## Validation results (kcal/g, n = 502)

CI = 95% group bootstrap. Macro columns are MAE in g per g.

| Method | MAE | MAPE | MAPE 95% CI | Median APE | Within 20% | Fat | Carb | Protein |
|---|---|---|---|---|---|---|---|---|
| **clip_ft** (proposed) | 0.169 | **13.4%** | 11.7–15.4% | 8.2% | 79.7% | 0.016 | 0.021 | 0.015 |
| clip_ft_noaug | 0.181 | 14.3% | 12.7–16.0% | 9.8% | 76.7% | 0.015 | 0.022 | 0.015 |
| clip_ft_single (kcal only) | 0.193 | 14.4% | 12.7–16.2% | 9.4% | 77.7% | n/a* | n/a* | n/a* |
| effnet_ft | 0.281 | 21.5% | 19.0–24.2% | 14.1% | 63.3% | 0.022 | 0.033 | 0.023 |
| knn (k = 10) | 0.270 | 22.3% | 19.6–25.2% | 13.3% | 62.5% | 0.023 | 0.031 | 0.024 |
| ridge (α = 0.1) | 0.378 | 37.5% | 33.2–42.3% | 21.2% | 46.8% | 0.033 | 0.037 | 0.029 |
| lookup_logreg (C = 10) | 0.427 | 38.5% | 33.8–43.5% | 22.6% | 45.8% | 0.034 | 0.042 | 0.037 |
| lookup_zeroshot | 0.615 | 50.5% | 44.6–57.4% | 30.9% | 35.9% | 0.048 | 0.049 | 0.048 |
| mean | 0.730 | 78.0% | 68.8–87.4% | 35.3% | 33.7% | 0.061 | 0.064 | 0.059 |

\* With `macro_weight=0` the macro outputs are never trained, so their errors (about 0.06) mean nothing.

### Paired comparison against clip_ft

A positive difference means worse than clip_ft. The CI is a paired bootstrap; the Wilcoxon test is
on per-dish errors.

| Method | MAPE diff (pt) | 95% CI | p (bootstrap) | p (Wilcoxon) |
|---|---|---|---|---|
| clip_ft_noaug | +0.8 | 0.0 to 1.7 | 0.043 | 0.011 |
| clip_ft_single | +1.0 | 0.3 to 1.6 | 0.003 | 0.0006 |
| effnet_ft | +8.1 | 6.2 to 10.3 | < 0.001 | < 0.001 |
| knn | +8.9 | 6.5 to 11.4 | < 0.001 | < 0.001 |
| ridge | +24.1 | 20.1 to 28.5 | < 0.001 | < 0.001 |
| lookup_logreg | +25.1 | 20.7 to 29.9 | < 0.001 | < 0.001 |
| lookup_zeroshot | +37.1 | 31.2 to 44.2 | < 0.001 | < 0.001 |
| mean | +64.6 | 55.7 to 74.4 | < 0.001 | < 0.001 |

### Baseline hyperparameters (chosen on val)

| Method | Grid | Chosen | Val MAPE |
|---|---|---|---|
| ridge | α ∈ {0.01, 0.1, 1, 10, 100} | 0.1 | 37.5% |
| knn (cosine, distance-weighted) | k ∈ {1, 3, 5, 10, 20, 50} | 10 | 22.3% |
| lookup_logreg (top 40 dominant ingredients) | C ∈ {0.1, 1, 10} | 10 (edge of grid) | 38.5% |
| lookup_zeroshot | none | n/a | 50.5% |

## Findings so far

1. Fine-tuned CLIP meets the ≤ 20% MAPE target on val (13.4%) and beats every baseline (p < 0.001).
2. The backbone matters most. Fine-tuned EfficientNet-B0 (21.5%) only roughly matches kNN on frozen
   CLIP features (22.3%); their CIs overlap.
3. Training on fat/carb/protein as well helps the kcal/g prediction (+1.0 pt without it,
   p = 0.003), and gives macro errors of about 0.015 to 0.02 g/g.
4. Augmentation helps slightly (+0.8 pt without it). This is borderline after correcting for two
   ablation tests (bootstrap p = 0.043). Its main purpose is the overhead-to-phone-angle shift,
   which only the dining-hall test can measure.
5. Demo on val dishes, predicted vs. true total kcal: cantaloupe 15 vs 14, fish 510 vs 437,
   bacon 123 vs 124.

## Caveats to state in the report

- Each configuration was trained once (seed 441). Gaps of about 1 pt are close to seed-to-seed noise.
- All three CLIP runs did best on their last epoch (epoch 14 of 0–14). Longer training may help.
- EfficientNet used a single, untuned backbone learning rate (1e-4).
- The classify+lookup C sits at the edge of its grid.
- Val is in-domain and has near-duplicates of train dishes (see Data).

## Fixes

- `--set` values such as `1e-4` were read as strings by PyYAML and crashed the LR scheduler. They
  are now parsed as floats (`config._parse_value`, tested in `tests/test_config.py`).

- Fine-tuned models had no way to produce test predictions without retraining. Added
  `train --eval-only`. On the real checkpoints it reproduces the training-time val predictions
  exactly (max difference 0).
- The four checkpoints are zipped (935 MB, `results/snap2cal_models_2026-12-11.zip`) for the team
  Google Drive. Unzip into the repo root.

## Next steps

1. Photograph and label dining-hall items per [data/dining_hall/PROTOCOL.md](data/dining_hall/PROTOCOL.md)
   (target ≥ 150 photos of ≥ 50 items, overhead and angled), then `python -m snap2cal.dining check`.
2. Rerun `python -m snap2cal.baselines`, then score each trained model without retraining:
   `python -m snap2cal.train --name clip_ft --eval-only` (likewise `clip_ft_noaug`,
   `clip_ft_single`, `effnet_ft`; about 20 s each on the M5). Then
   `python -m snap2cal.evaluate --split test` gives the final numbers, including MAPE by photo angle.
3. Optional if time allows: clip_ft for 25 epochs; a second seed of clip_ft, noaug and single.
4. Write the report from [report/report_outline.md](report/report_outline.md); record the video
   yourselves (no AI-generated video or slides).

## Commands that produced these results

```bash
bash scripts/download_nutrition5k.sh
python -m snap2cal.baselines
python -m snap2cal.train --name clip_ft
python -m snap2cal.train --name clip_ft_noaug  --set train.augment=none
python -m snap2cal.train --name clip_ft_single --set train.macro_weight=0
python -m snap2cal.train --name effnet_ft      --set model.backbone=timm:efficientnet_b0 train.lr_backbone=1e-4
python -m snap2cal.evaluate --split val
```
