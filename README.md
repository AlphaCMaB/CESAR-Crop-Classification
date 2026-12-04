# CESAR-Crop-Classification

# CESAR Land Cover and Crop Classification

This repository contains our Google Earth Engine scripts, labeled datasets, and experiment results for land-cover and crop classification in Kaski, Nepal.

We studied two classification tasks:

- Six land-cover classes — built-up, snow, forest, cropland, barren land, and water.
- Three crop types — mustard, paddy, and potato.

We tested Dynamic World predictions and trained local classifiers using Dynamic World probabilities or AlphaEarth satellite embeddings.

## Repository contents

- `scripts/` — classification experiments and model comparisons.
- `scripts/labeling/` — scripts for displaying and augmenting crop labels.
- `data/` — exported Earth Engine datasets.
- `docs/` — code descriptions, results, and meeting materials.

## Scripts

| File | Purpose |
|---|---|
| `00_farmland_baseline.js` | Preliminary farmland versus non-farmland experiment. |
| `01_dynamic_world_local_rf.js` | Trains Random Forest using Dynamic World probabilities to predict six land-cover classes. |
| `02_alphaearth_rf_overfitting_check.js` | Compares training and spatial validation accuracy across Random Forest tree counts. |
| `03_dynamic_world_zero_shot.js` | Evaluates Dynamic World predictions against CESAR labels without local training. |
| `04_dynamic_world_vs_alphaearth_rf.js` | Compares pure Dynamic World with AlphaEarth + Random Forest on the same valid points. |
| `05_land_cover_classifier_comparison.js` | Compares Random Forest, gradient-boosted trees, CART, KNN, and SVM for land-cover classification. |
| `06_crop_gtb_cart_comparison.js` | Compares gradient-boosted trees and CART using the original crop labels. |
| `07_crop_rf_tree_comparison.js` | Evaluates Random Forest across tree counts using the original crop labels and a random 80/20 split. |
| `08_augmented_crop_classifier_comparison.js` | Compares classifiers using manually augmented crop points. |
| `labeling/display_original_crop_points.js` | Displays the original crop points and satellite imagery. |
| `labeling/augment_display_export_paddy_points.js` | Combines existing and manually added paddy points, displays them, and prepares an export. |

## Data and satellite features

The labeled datasets include CESAR land-cover points, original crop points received from CESAR, and manually added crop points and field polygons.

Satellite inputs include:

- AlphaEarth 2024 annual embeddings, with 64 features per pixel.
- Dynamic World 2024 land-cover probabilities and predictions.

See `data/README.md` for the dataset inventory.

## Running the scripts

1. Open the Google Earth Engine Code Editor at https://code.earthengine.google.com/.
2. Select an Earth Engine-enabled Google Cloud project.
3. Copy a script from this repository into the editor.
4. Check its asset paths, required geometry imports, and label properties.
5. Click **Run** to view console results, charts, and map layers.
6. For scripts containing exports, start the export from the **Tasks** tab.

Most scripts reference assets under:

`projects/cesar-509002/assets/`

You need access to those assets. Alternatively, import the exported datasets into your own Earth Engine project using a supported table format and update the asset paths.

Asset names are case-sensitive. Check the exact spelling and capitalization in each script.

## Results

| Task and approach | Reported accuracy |
|---|---:|
| Six-class land cover — pure Dynamic World | 55.1% |
| Six-class land cover — Dynamic World probabilities + Random Forest | 67.2% |
| Six-class land cover — AlphaEarth + Random Forest | 80.7% |
| Six-class land cover — best reported SVM setting | 87.5% |
| Original three-crop data — Random Forest | 68.6% |

The direct Dynamic World versus AlphaEarth + Random Forest comparison used the same 2,063 valid points. AlphaEarth + Random Forest achieved kappa 0.737, compared with 0.430 for Dynamic World.

Pure Dynamic World predictions were restricted to the six categories matching our CESAR labels. Grass, flooded vegetation, and shrub/scrub were excluded from the final class selection.

Results come from different experiments. Check the dataset, split method, and model settings before comparing scores.

## Evaluation and limitations

Most spatial experiments group points into approximately 3 km grid cells and use five-fold cross-validation. Adjacent cells can belong to different folds, so this does not guarantee a geographic buffer between training and validation points.

The original crop Random Forest script uses a random 80/20 point split. Nearby points may appear in both sets.

Manually augmented crop labels were inferred from satellite imagery and may contain labeling errors. Multiple points within one field also provide fewer independent examples than points from separate fields.

Increasing validation accuracy alone does not establish that a model is free of overfitting. We examine training–validation gaps and learning curves to assess generalization. Scores used to select model settings still need confirmation on independent data.

## Acknowledgments

This work was developed as part of the CESAR project using data provided by CESAR and satellite products available through Google Earth Engine.
