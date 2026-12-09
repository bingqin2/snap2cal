#!/usr/bin/env bash
# Download the parts of Nutrition5k this project uses (about 1.4 GB):
#   metadata/            per-dish calories, mass, fat, carb, protein (+ ingredients)
#   dish_ids/splits/     official RGB train/test split
#   imagery/realsense_overhead/<dish>/rgb.png   (depth images and side-angle videos are skipped)
# Source: public bucket gs://nutrition5k_dataset (github.com/google-research-datasets/Nutrition5k).
# Needs gsutil (Google Cloud SDK; preinstalled on Colab).
set -euo pipefail

DEST="${1:-data/raw/nutrition5k}"
SRC="gs://nutrition5k_dataset/nutrition5k_dataset"
mkdir -p "$DEST/imagery/realsense_overhead"

gsutil -m cp -r "$SRC/metadata" "$SRC/dish_ids" "$DEST/"
gsutil -m rsync -r -x '.*depth_.*' "$SRC/imagery/realsense_overhead" "$DEST/imagery/realsense_overhead"

echo "Done: $(find "$DEST/imagery/realsense_overhead" -name rgb.png | wc -l | tr -d ' ') overhead RGB images in $DEST"
