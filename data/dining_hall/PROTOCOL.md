# Dining-hall test set: collection protocol

This set is the **final evaluation** and the part of the project the spec requires you to collect
yourselves. Never train on it or tune hyperparameters on it. Choose models on the Nutrition5k val
split, then run each finalized model on this set once.

It also answers the proposal's **yellow flag**: *"How will you determine the true kcal/g for your
dining hall photos?"*

## Ground truth: kcal/g = kcal per serving ÷ grams per serving

Posted nutrition info gives calories (and fat/carb/protein) **per serving**. Density needs the
serving's **weight in grams**. Record where that weight came from in `serving_g_source`:

| `serving_g_source` | When | How to get `serving_g` |
|---|---|---|
| `posted_grams` | serving size is posted in grams | use it directly |
| `posted_oz` | serving size is posted in ounces (weight) | oz × 28.35 |
| `weighed` | serving is a volume or count ("1 cup", "1 each", "1 slice") | take exactly one serving and weigh it on a kitchen scale (tare the plate). Weigh 2 or 3 servings and average if you can. |
| `package_label` | packaged items (yogurt, bars, drinks) | grams per serving from the label |

Density does not depend on how much is on the plate, so the photo can show any portion.
`photo_portion_g` (optional) is the weight of what is in the photo. It is used only to demo total
calories in the video.

Write down `serving_fat_g`, `serving_carb_g`, `serving_protein_g` when posted. Leave them blank
when not; macro metrics then use only the rows that have them.

## What to photograph

- **One food item per photo, not mixed plates** (feedback point). Use a plain plate or bowl. A
  little visible garnish is fine.
- Cover the density range: low (salad, vegetables, fruit, soup), medium (rice, pasta, lean meat),
  high (fried food, pizza, desserts, cheese). Run `python -m snap2cal.dining check` to see the bands.
- For each item take **one overhead shot and one or two angled (~45°) phone shots**, and set
  `angle` to `overhead` or `angled`. This lets you measure the domain gap: Nutrition5k is all
  overhead, while phone photos usually are not (feedback point).
- Vary days, dining halls and lighting. Don't crop or filter. No people or faces in the frame.
- **Target: at least 150 photos of at least 50 distinct items.** Several photos of one item count
  as one group in the statistics (`group` = `item_name`), so more distinct items gives more
  statistical power.

## Files

```
data/dining_hall/
  raw/          original phone photos (git-ignored; HEIC ok with `pip install pillow-heif`)
  images/       resized JPEGs used by the code  <- python -m snap2cal.dining resize
  labels.csv    one row per image               <- copy labels_template.csv
```

File naming: `YYYYMMDD_hall_item_angle_n.jpg`, for example `20261209_ike_mac-and-cheese_angled_2.jpg`.
`item_name` must be spelled the same way in every photo of one item.

Then run:

```bash
python -m snap2cal.dining resize   # raw/ -> images/ (fixes phone rotation, max side 1024 px)
python -m snap2cal.dining check    # validates labels.csv and prints coverage statistics
```

## For the report (Data section)

State the number of photos and items, the dining halls and dates, how `serving_g` was obtained
(counts per `serving_g_source`), and the density histogram. The weighing in particular is the
"effort" the Data rubric rewards. Also note any items whose posted info seemed unreliable and how
you handled them.
