# Snap-to-Calories: estimating food calorie density from a photo

CS 441 Applied Machine Learning, Fall 2026, final project.
Team: Yinan Rao, Haoran Fan, Bingqin Wang.
**Due Sun Dec 13, 11:59 pm. No late days.**

From one phone photo of a food, predict its **calorie density (kcal/g)** and its fat, carb and
protein per gram. Total calories = density × portion weight, with the weight entered by the user.
Density does not depend on camera distance or framing; total calories cannot be read reliably
from one photo.

- **Train:** Nutrition5k overhead cafeteria photos with weighed ingredients (official train split)
- **Val:** Nutrition5k official test split (model and hyperparameter selection)
- **Test:** 199 food photos we collected from the web and labeled ourselves: 126 official
  Chick-fil-A and Taco Bell menu photos (posted kcal and grams) and 73 openly licensed Wikimedia
  Commons photos of 34 common foods (USDA values per 100 g). Final evaluation only. See
  [data/dining_hall/PROTOCOL.md](data/dining_hall/PROTOCOL.md).
- **Metric:** MAE and MAPE on kcal/g. Target is ≤ 20% MAPE; predicting the training mean gives
  78% on val (35% median error).

**Current status and results:** [PROGRESS.md](PROGRESS.md). Fine-tuned CLIP reaches 13.4% val
MAPE on validation and 35.7% on our web test set, the best of the nine methods on both.

## Changes from the proposal feedback

| Feedback | Where it's handled |
|---|---|
| Yellow flag: how will you get true kcal/g for your photos? | [data/dining_hall/PROTOCOL.md](data/dining_hall/PROTOCOL.md): restaurant photos use posted kcal ÷ posted serving grams; Commons photos use USDA kcal per 100 g; `python -m snap2cal.dining check` validates the labels |
| Test set size not stated | 199 photos of 160 distinct items, 0.15–5.1 kcal/g |
| Output lists only kcal/g but the task mentions macros | Multi-task head predicts all four per-gram targets ([model.py](src/snap2cal/model.py)); `train.macro_weight=0` is the single-task ablation |
| Nutrition5k is overhead, phone photos are not | Perspective, crop, color and blur augmentation ([data.py](src/snap2cal/data.py)). The web test photos are taken from many angles and settings, so they test this shift; angle is not labeled per photo |
| Try a classify-then-look-up baseline | `lookup_logreg` and `lookup_zeroshot` in [baselines.py](src/snap2cal/baselines.py) |
| CLIP fine-tuning needs a GPU | [notebooks/colab_train.ipynb](notebooks/colab_train.ipynb). The code also uses Apple-silicon MPS locally. |

## Layout

```
PROGRESS.md                 status, validation results, next steps
configs/default.yaml        all hyperparameters (override with --set key=value)
configs/smoke.yaml          tiny synthetic run for testing the pipeline
scripts/download_nutrition5k.sh
data/README.md              splits and label definitions
data/dining_hall/           test set: PROTOCOL.md, release/ (labels.csv, credits.csv); images/ from Drive
src/snap2cal/
  data.py                   Nutrition5k parsing, test-set labels, transforms, Dataset
  backbones.py, embed.py    CLIP / timm backbones, cached frozen embeddings
  baselines.py              mean, ridge, kNN, classify+lookup (logreg, zero-shot)
  model.py, train.py        proposed fine-tuned multi-task regressor
  metrics.py, evaluate.py   MAE/MAPE, group-bootstrap CIs, paired significance tests, plots
  predict.py                the "app": photo + grams -> calories and macros
  dining.py                 validate the test set's labels.csv (and resize phone photos)
  fake_data.py              synthetic data in the real layout (for tests)
notebooks/colab_train.ipynb GPU training on Colab
report/report_outline.md    report template sections -> which result files to use
tests/                      unit tests + end-to-end pipeline test
```

## Setup

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"          # or: pip install -e ".[dev]"
pytest -q                            # ~30 s; includes an end-to-end run on synthetic data
```

## Running it

```bash
# 1. Data
bash scripts/download_nutrition5k.sh               # ~1.4 GB into data/raw/nutrition5k
# copy images/ from MyDrive/snap2cal/dining_hall/, and release/labels.csv + release/credits.csv, into data/dining_hall/
python -m snap2cal.dining check                    # validates the test set

# 2. Baselines on frozen CLIP features (val sweep saved to results/tuning/)
python -m snap2cal.baselines

# 3. Proposed model (GPU recommended), plus comparisons and ablations
python -m snap2cal.train --name clip_ft
python -m snap2cal.train --name effnet_ft      --set model.backbone=timm:efficientnet_b0 train.lr_backbone=1e-4
python -m snap2cal.train --name clip_ft_noaug  --set train.augment=none
python -m snap2cal.train --name clip_ft_single --set train.macro_weight=0
python -m snap2cal.train --name clip_ft_lr3e-5 --set train.lr_backbone=3e-5

# 3b. Score a saved checkpoint without retraining (default split: test; add --splits val test)
python -m snap2cal.train --name clip_ft --eval-only

# 4. Compare everything: tables + CIs + significance + plots in results/tables, results/figures
python -m snap2cal.evaluate --split val
python -m snap2cal.evaluate --split test

# 5. Demo
python -m snap2cal.predict --ckpt results/runs/clip_ft/best.pt --image my_lunch.jpg --grams 350
```

Each method writes `results/preds/<split>/<name>.csv`. `evaluate` compares every file it finds, so
delete runs you don't want in the final table. Choose the final model on **val**, not test.

The test split is skipped, with a warning, until `data/dining_hall/labels.csv` exists, so
baselines and training can run before the photos are collected. Once it exists, rerun
`python -m snap2cal.baselines` and score each trained model with `--eval-only`; no retraining is
needed. The trained checkpoints are shared as a zip on the team's Google Drive: unzip it into the
repo root.

## Evaluation details

- MAPE, MAE, median APE and % within 20% on kcal/g, plus MAE for fat, carb and protein per gram
  wherever labels exist.
- 95% CIs come from a **group bootstrap**: photos of the same item (`item_name`) are resampled
  together, so repeated photos of one food don't inflate confidence.
- Significance vs. the best model uses a paired bootstrap on the MAPE difference and a Wilcoxon
  signed-rank test on per-item mean errors (the spec asks which models are significantly better).
- Report the test results for restaurant and Commons photos separately too: their labels differ
  in precision (exact menu item vs. typical USDA values).

## Plan to Dec 13

| When | What | Status |
|---|---|---|
| Dec 8 to 9 | Download Nutrition5k, run baselines. | Done Dec 8 |
| Dec 10 to 11 | Fine-tune CLIP and EfficientNet plus ablations. Build the test set and run `dining check`. | Fine-tunes done Dec 8 (locally on MPS); web test set done Dec 11 |
| Dec 12 | `evaluate --split test`, write the report from report/report_outline.md | To do |
| Dec 13 | Record the 5 to 6 minute video, submit to Gradescope with all members added | To do |

## Course rules to remember

- The final test data must be collected by you, not a benchmark or Kaggle set. Ours is web photos
  we gathered and labeled ourselves. Nutrition5k is only for training and validation.
- Don't commit the restaurant photos to the public repo (they're copyrighted); share them on Drive
  and credit the Commons photos (`credits.csv`).
- The report must link to the code (−30 if missing) and the data (or a data card), and list group
  contributions (−10 if missing).
- **No AI-generated video or slides** (spec). Make those yourselves.
