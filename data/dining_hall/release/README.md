# Test set: labels and image credits

The final evaluation set: 199 food photos of 160 items that we collected and labeled ourselves.
How it was built and labeled: [../PROTOCOL.md](../PROTOCOL.md).

- `labels.csv`: one row per photo with the item, source, serving kcal, serving grams, where the grams
  came from (`serving_g_source`) and fat, carbohydrate and protein per serving. Ground truth is
  `serving_kcal / serving_g` (and the same for each macro).
- `credits.csv`: source, author, license and URL of every photo.

The photos are not in this repository. The 126 Chick-fil-A and Taco Bell menu photos are copyrighted
and used only for evaluation; their source URLs are in `credits.csv`. The 73 Wikimedia Commons photos
are openly licensed and can be downloaded from the URLs in `credits.csv`.

To run the code on the test set, put the photos in `data/dining_hall/images/` and copy these two
files to `data/dining_hall/`. The code reads `data/dining_hall/labels.csv`, not this folder, so a
fresh clone without the photos still skips the test split instead of failing.
