# Progress log

`results/` is git-ignored, so the numbers that matter are copied here. Rerun the commands at the
bottom to regenerate them.

**Last updated:** Sat Dec 12, 2026. **Due:** Sun Dec 13, 11:59 pm.

## Status

| Step | State |
|---|---|
| Scaffold, tests, Colab notebook, test-set labeling protocol | Done |
| Download Nutrition5k (overhead RGB, metadata, splits) | Done |
| Baselines on frozen CLIP features (mean, ridge, kNN, classify+lookup) | Done |
| Fine-tune CLIP ViT-B/16, multi-task (proposed model) | Done |
| Comparisons: EfficientNet-B0, no augmentation, kcal-only | Done |
| Validation evaluation with CIs and significance tests | Done |
| Test set: 199 web photos + `labels.csv` (replaces the dining-hall plan) | Done Dec 11; passes `dining check` |
| Test predictions for every method, `evaluate --split test` | Done Dec 12 (see Test results) |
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
| test | Web photos we collected (restaurant menu photos + Wikimedia Commons) | 199 photos, 160 items | 126 restaurant photos (posted kcal and grams), 73 Commons photos of 34 foods (USDA per 100 g). See [PROTOCOL.md](data/dining_hall/PROTOCOL.md) |

- Predicting the training mean gives **78% MAPE** on val (35% median error). The proposal's
  "about 35%" matches the median, not the MAPE.
- 41% of val images have a train image with CLIP cosine similarity ≥ 0.95 (the same cafeteria
  serves the same dishes). Val is therefore optimistic; the web test set is the real
  measure of generalization.

## Test results (kcal/g, n = 199 photos, 160 items)

Run Dec 12 on CPU with the Dec 8 checkpoints (`train --eval-only`) and the frozen-CLIP
baselines refit on CPU. CI = 95% group bootstrap. Macro columns are MAE in g per g.

| Method | MAE | MAPE | MAPE 95% CI | Median APE | Within 20% | Fat | Carb | Protein |
|---|---|---|---|---|---|---|---|---|
| **clip_ft** (proposed) | 0.815 | **35.7%** | 31.2–41.0% | 28.9% | 31.2% | 0.057 | 0.113 | 0.030 |
| clip_ft_single (kcal only) | 0.855 | 37.0% | 32.2–42.3% | 31.8% | 31.2% | n/a* | n/a* | n/a* |
| clip_ft_noaug | 0.854 | 37.2% | 32.8–42.3% | 34.5% | 28.1% | 0.057 | 0.116 | 0.031 |
| knn (k = 10) | **0.724** | 38.6% | 31.1–48.9% | 30.2% | **36.2%** | 0.052 | 0.124 | 0.038 |
| ridge (α = 0.1) | 0.793 | 45.7% | 35.7–61.3% | 35.2% | 27.6% | 0.058 | 0.110 | 0.055 |
| effnet_ft | 1.098 | 48.8% | 42.9–56.3% | 41.7% | 13.6% | 0.064 | 0.148 | 0.043 |
| lookup_zeroshot | 1.252 | 60.5% | 50.0–72.7% | 46.5% | 21.1% | 0.095 | 0.154 | 0.060 |
| lookup_logreg (C = 10) | 1.327 | 65.2% | 54.8–78.6% | 56.8% | 8.0% | 0.077 | 0.164 | 0.047 |
| mean | 1.185 | 70.6% | 53.5–91.5% | 48.7% | 9.5% | 0.066 | 0.153 | 0.046 |

### Paired comparison against clip_ft (test)

| Method | MAPE diff (pt) | 95% CI | p (bootstrap) | p (Wilcoxon) |
|---|---|---|---|---|
| clip_ft_single | +1.3 | −0.6 to 3.1 | 0.16 | 0.008 |
| clip_ft_noaug | +1.5 | −0.5 to 3.4 | 0.14 | 0.0006 |
| knn | +2.9 | −2.6 to 9.6 | 0.36 | 0.21 |
| ridge | +10.0 | 1.8 to 22.3 | 0.008 | 0.37 |
| effnet_ft | +13.2 | 7.9 to 18.3 | < 0.001 | < 0.001 |
| lookup_zeroshot | +24.8 | 15.8 to 35.0 | < 0.001 | < 0.001 |
| lookup_logreg | +29.5 | 20.5 to 40.2 | < 0.001 | < 0.001 |
| mean | +35.0 | 18.9 to 53.6 | < 0.001 | < 0.001 |

### Test MAPE by source and by density

| Method | Chick-fil-A (81) | Taco Bell (45) | Commons (73) | < 1 kcal/g (32) | 1–2.5 (94) | > 2.5 (73) | Mean bias (kcal/g) |
|---|---|---|---|---|---|---|---|
| clip_ft | 35.2% | 21.8% | **44.7%** | **46.2%** | **27.6%** | 41.4% | −0.68 (75% under) |
| knn | **31.7%** | **20.6%** | 57.4% | 78.7% | 29.7% | **32.4%** | −0.49 (69% under) |
| effnet_ft | 44.3% | 37.9% | 60.6% | 71.4% | 34.3% | 57.7% | −0.99 |
| mean | 44.0% | 45.1% | 115.9% | 211.5% | 30.4% | 60.7% | −0.94 |

Worst clip_ft errors: lettuce (true 0.15, predicted 0.61), chicken noodle soup (0.24 vs 0.55),
grilled nuggets (1.38 vs 3.42), hummus (2.37 vs 0.45), mac & cheese (1.99 vs 0.43).

\* As on val: with `macro_weight=0` the macro outputs are never trained.

## Validation results (kcal/g, n = 502)

From Bingqin's Dec 8 run on MPS. Refitting the baselines on CPU on Dec 12 reproduced kNN and
zero-shot exactly and ridge / lookup_logreg within 0.3 pt (37.8%, 38.8%), with the same
hyperparameters. Running clip_ft on CPU reproduced the saved val predictions exactly (20 dishes checked).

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
   **On the web test set it does not (35.7%)**, but it is still the best method and halves the
   mean baseline's error (70.6%).
2. **Fine-tuning's lead over kNN does not transfer.** On val, clip_ft beats kNN on frozen CLIP
   features by 8.9 pt (p < 0.001); on test the gap is 2.9 pt and not significant (p = 0.36).
   kNN even has the lower MAE and does better on the restaurant photos, while clip_ft is clearly
   better on the Commons photos (44.7% vs 57.4%). Fine-tuning appears to fit the Nutrition5k
   cafeteria (whose val split has near-duplicates of train) more than food in general.
3. **The test error is mostly a domain and label shift.** Nutrition5k dishes average 1.27 kcal/g;
   the test photos have a median of 2.19. clip_ft predicts too low for 75% of test photos (mean
   bias −0.68 kcal/g; predicted vs. true correlation 0.59). Much of the density is not visible
   (oil, cheese, fillings; grilled vs. fried nuggets), and MAPE heavily penalizes small absolute
   errors on very light foods (< 1 kcal/g: 46%).
4. The backbone matters on both splits: fine-tuned CLIP beats fine-tuned EfficientNet-B0 by
   8.1 pt on val and 13.2 pt on test (both p < 0.001). Classify-then-look-up is far worse than
   direct regression on test (60–65%).
5. On val, fine-tuned EfficientNet-B0 (21.5%) only roughly matches kNN on frozen CLIP features
   (22.3%); their CIs overlap.
6. Training on fat/carb/protein as well helps the kcal/g prediction slightly: +1.0 pt without it
   on val (p = 0.003), +1.3 pt on test (Wilcoxon p = 0.008, bootstrap p = 0.16). Macro errors are
   about 0.015 to 0.02 g/g on val and 0.03 to 0.11 g/g on test.
7. Augmentation helps slightly: +0.8 pt without it on val (bootstrap p = 0.043), +1.5 pt on test
   (Wilcoxon p = 0.0006, bootstrap p = 0.14). It does not close the domain gap.
8. Demo on val dishes, predicted vs. true total kcal: cantaloupe 15 vs 14, fish 510 vs 437,
   bacon 123 vs 124.

## Caveats to state in the report

- Each configuration was trained once (seed 441). Gaps of about 1 pt are close to seed-to-seed noise.
- All three CLIP runs did best on their last epoch (epoch 14 of 0–14). Longer training may help.
- EfficientNet used a single, untuned backbone learning rate (1e-4).
- The classify+lookup C sits at the edge of its grid.
- Val is in-domain and has near-duplicates of train dishes (see Data).
- Test labels differ in precision: restaurant labels are exact for the item, Commons labels are
  typical USDA values (see PROTOCOL.md). Test photo angle is not labeled.
- Bootstrap and Wilcoxon disagree on the ablations (bootstrap CIs include 0); call those effects
  small and borderline.
- We did not tune anything on the test set.

## Fixes

- `--set` values such as `1e-4` were read as strings by PyYAML and crashed the LR scheduler. They
  are now parsed as floats (`config._parse_value`, tested in `tests/test_config.py`).

- Fine-tuned models had no way to produce test predictions without retraining. Added
  `train --eval-only`. On the real checkpoints it reproduces the training-time val predictions
  exactly (max difference 0).
- The four checkpoints are zipped (935 MB, `results/snap2cal_models_2026-12-11.zip`) for the team
  Google Drive. Unzip into the repo root.

## Next steps

1. Write the report from [report/report_outline.md](report/report_outline.md); record the video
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

# Test, from the saved checkpoints (no retraining). Prefix SNAP2CAL_DEVICE=cpu if MPS crashes.
for m in clip_ft clip_ft_noaug clip_ft_single effnet_ft; do
  python -m snap2cal.train --name $m --eval-only
done
python -m snap2cal.evaluate --split test
```

`python -m snap2cal.baselines` writes the baselines' test predictions too once
`data/dining_hall/labels.csv` exists. Future work (not done): fine-tune with some web photos from a
source kept out of the test set; a second seed per configuration.
