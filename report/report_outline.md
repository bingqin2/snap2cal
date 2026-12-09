# Report checklist (mirrors the FA26 report template)

Fill in the official Google Doc template and submit once per group on Gradescope, with every member
added and pages tagged to sections. This file maps each section to the evidence this repo produces.
Points are out of 165, with 150 as the target.

## Problem Description (15)
- [ ] **Motivation** (2–4 sentences): proposal 2a and 2c.
- [ ] **Use case** (2–4 sentences): proposal 2b, about logging a dining-hall meal before eating.
- [ ] **ML formulation** (2–4 sentences): input is a 224×224 RGB photo; outputs are kcal, fat, carb
      and protein per gram; total = density × user-entered grams. Explain why density and not
      total calories.

## ML Approach (40: design 5, training 5, quality/innovation 30)
For each of: mean, ridge, kNN, classify+lookup (logreg / zero-shot), fine-tuned CLIP, fine-tuned
EfficientNet, give (1) model and features, (2) why it is a fair baseline or a promising approach,
(3) how it is trained, (4) which hyperparameters were tested.
- [ ] Hyperparameter grids: `configs/default.yaml` and `results/tuning/baselines_val.csv`; per-epoch curves in `results/runs/*/history.csv`
- [ ] **Innovation** (needed for above-average credit): density target instead of total calories;
      multi-task macro head; augmentation aimed at the overhead-to-phone domain gap; log-target
      regression for relative error; group-aware statistics.

## Data (40: sources 5, curation 5, quality/effort 30)
- [ ] Nutrition5k: what it is, the official train split for training and the official test split
      for val, the filters (mass ≥ 10 g, ≤ 9.5 kcal/g), and how many dishes remain (printed by the scripts).
- [ ] Dining-hall test set: halls, dates, number of photos and items, angles, density bands. Paste
      the output of `python -m snap2cal.dining check`.
- [ ] **How ground truth was obtained**, from the `serving_g_source` counts. This answers the proposal's yellow flag.
- [ ] **Effort/innovation**: weighing servings, single-item protocol, paired overhead and angled shots.

## Experiments & Analysis (40: presentation 10, conclusions 10, thoroughness 20)
- [ ] Validation table: `results/tables/val_report.md`, figure `results/figures/val_mape.png`
- [ ] Final test table with 95% CIs: `results/tables/test_report.md`, `results/figures/test_mape.png`
- [ ] Significance: `results/tables/test_vs_best.csv` (paired bootstrap and Wilcoxon p-values)
- [ ] Domain gap: `results/tables/test_mape_by_angle.csv`
- [ ] Ablations: augmentation on/off, multi-task vs. single-task, backbone, learning rate
- [ ] Predicted vs. true scatter: `results/figures/test_scatter_<best>.png`, plus 2–3 failure cases with photos
- [ ] Conclusions must cite the tables. Did the method reach ≤ 20% MAPE? Where does it fail (sauces, mixed dishes)?

## Video (30): 5–6 minutes, made by you (no AI-generated video or slides)
1. Application and motivation (~1 min)
2. ML problem, one or two input/output examples, data collection and labeling, baseline vs.
   proposed (2–3 min)
3. Key results and conclusions (1–2 min)
4. Optional demo of `snap2cal.predict` (≤ 1 min)

## Acknowledgments / attribution (checklist penalties)
- [ ] Link to code (required, −30 if missing)
- [ ] Link to data: the dining-hall images and labels.csv, or a data card if private
- [ ] Citations: Nutrition5k (Thames et al., CVPR 2021), CLIP (Radford et al., 2021),
      EfficientNet (Tan & Le, 2019), open_clip, timm
- [ ] Group member contributions, equal or not, with explanation (−10 if missing)
