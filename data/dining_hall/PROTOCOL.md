# Test set: how it was built and labeled

This set is the **final evaluation**. Never train on it or tune hyperparameters on it. Choose models
on the Nutrition5k val split, then run each finalized model on this set once.

The proposal planned to photograph and weigh UIUC dining-hall food. We replaced that with food
photos we collected from the web, because dining-hall serving weights are rarely posted and weighing
50+ items was not feasible in the time left. We collected and labeled the set ourselves; it is not
an existing ML dataset. The folder keeps its original name, `data/dining_hall/`, so the code and
configs did not have to change.

It also answers the proposal's **yellow flag**: *"How will you determine the true kcal/g for your
photos?"*

## Contents (collected Nov 8 and Dec 11, 2026)

| Source (`dining_hall` column) | Photos | Items | kcal/g min / median / max | Ground truth |
|---|---|---|---|---|
| `web:chickfila`: official menu photos | 81 | 81 | 0.50 / 2.19 / 5.12 | posted kcal ÷ posted serving grams |
| `web:tacobell`: official menu photos | 45 | 45 | 1.18 / 2.46 / 4.80 | posted kcal ÷ serving grams from the linked nutrition label |
| `web:wikimedia_commons`: openly licensed photos | 73 | 34 | 0.15 / 1.55 / 4.92 | USDA FoodData Central (SR Legacy) values per 100 g |
| **Total** | **199** | **160** | 0.15 / 2.19 / 5.12 | |

Density bands from `python -m snap2cal.dining check`: 32 photos under 1 kcal/g (vegetables, fruit,
soup), 94 at 1–2.5, and 73 above 2.5 (fried food, desserts). Fat, carb and protein are known for
every photo.

## Ground truth

kcal/g = `serving_kcal` ÷ `serving_g`, and the same for each macro. `serving_g_source` records where
the weight came from:

| `serving_g_source` | Rows | Meaning |
|---|---|---|
| `posted_grams` | 126 | The restaurant publishes the serving weight in grams, so the label is exact for that menu item |
| `usda_sr_legacy_100g` | 73 | `serving_kcal` and the macros are USDA values per 100 g, so `serving_g` = 100. The `notes` column gives the FDC id and food description |

**Label quality differs by source.** Restaurant labels describe the exact item shown. USDA labels
describe a typical version of the food, so the specific dish in a Commons photo can differ from the
label, roughly by 10–20%. Report results for the two sources separately as well as combined.

## How the photos were chosen

- **Restaurants:** every food item on the Chick-fil-A and Taco Bell sites that has a photo,
  calories and a serving weight. Drinks were excluded. We dropped Sweetgreen (no serving weights)
  and 34 rows where one photo was shared by items with different densities (ambiguous labels).
  Transparent PNGs were composited onto white and saved as JPEG (max side 1024 px).
- **Wikimedia Commons:** for 45 common foods with a matching cooked USDA entry, we searched Commons,
  kept only CC BY, CC BY-SA, CC0 and public-domain bitmaps, and reviewed every candidate by eye.
  We kept a photo only when it shows mostly that food in the prepared form the USDA entry describes.
  We rejected raw or dried versions (uncooked rice, dried corn kernels), mixed plates, heavy
  toppings and unrelated hits. 34 foods ended up with 1–4 photos each.
- `angle` is `unknown` for every photo, so the overhead-vs-angled breakdown does not apply.
  Restaurant photos are studio shots, often on a white background. Commons photos are real
  photos from many cameras and settings.

## Files

```
data/dining_hall/
  images/       JPEGs used by the code (git-ignored: restaurant photos are copyrighted)
  labels.csv    one row per image
  credits.csv   source, author, license and URL for every image
```

The images are shared with the team on Google Drive (`MyDrive/snap2cal/dining_hall/`), not on GitHub.
`labels.csv` and `credits.csv` are also published in [`release/`](release/) so the test set can be
inspected without the photos; copy them into this folder to run the code. Check them with:

```bash
python -m snap2cal.dining check    # validates labels.csv and prints coverage statistics
```

## Adding your own phone photos (optional)

The same format accepts your own photos. Put them in `raw/`, run `python -m snap2cal.dining resize`,
and add rows with `serving_g_source` = `posted_grams`, `posted_oz` (oz × 28.35), `weighed` (one
serving weighed on a scale) or `package_label`. Use one food item per photo and set `angle` to
`overhead` or `angled`.

## For the report (Data section)

- Give the table above, the density bands and how ground truth was obtained (the counts per `serving_g_source`).
- Explain why we switched from the dining-hall plan.
- State the label-quality difference between the two sources.
- Attribute the Commons photos (`credits.csv`). Say that the restaurant photos are used only for evaluation and are not redistributed.
