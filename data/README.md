# CESAR Datasets

This folder contains GeoJSON exports of the Earth Engine assets used in our Kaski land-cover and crop-classification experiments.

GeoJSON files preserve feature geometry and exported properties. The exports are snapshots of the assets at the time they were downloaded.

## Dataset inventory

| File | Description |
|---|---|
| `CESAR_training_points_v1.geojson` | Labeled points for six land-cover classes. |
| `Kaski.geojson` | Kaski study-area boundary. |
| `Kaski_Admin.geojson` | Administrative boundary dataset for Kaski. |
| `Mustard.geojson` | Original mustard points received from CESAR. |
| `Paddy.geojson` | Original paddy points received from CESAR. |
| `Potato.geojson` | Original potato points received from CESAR. |
| `Mustard_Augmented_Points.geojson` | Mustard point dataset with manually added labels. |
| `Paddy_Augmented_Points.geojson` | Paddy point dataset with manually added labels. |
| `Potato_Augmented_Points.geojson` | Potato point dataset with manually added labels. |
| `Mustard_Field_Polygons.geojson` | Manually delineated mustard field polygons. |
| `Paddy_Field_Polygons.geojson` | Manually delineated paddy field polygons. |
| `Potato_Field_Polygons.geojson` | Manually delineated potato field polygons. |
| `crop_samples_points_v1.geojson` | Sampled feature table prepared for crop-classification experiments. Consult the generating script for its feature definitions. |

## Label conventions

The six-class land-cover experiments use:

| Class ID | Land-cover class |
|---|---|
| 0 | Built-up |
| 1 | Snow |
| 2 | Forest |
| 3 | Cropland |
| 4 | Barren land |
| 5 | Water |

Crop class IDs vary between scripts. For example, `07_crop_rf_tree_comparison.js` assigns 0 to paddy, 1 to potato, and 2 to mustard.

Check the class mapping in the script before combining datasets or interpreting a confusion matrix. Individual crop datasets may receive their class properties when loaded by the script.

## Original and augmented labels

The original mustard, paddy, and potato datasets were received from CESAR.

Augmented points and field polygons were added through visual interpretation of satellite imagery. Their crop identities require independent confirmation.

Some assets may contain MultiPoint features. A feature count therefore may differ from the number of individual point locations. Nearby points can also fall within the same satellite pixel.

## Using these files

The Earth Engine scripts generally load assets from:

`projects/cesar-509002/assets/`

Uploading these exports to GitHub does not change those references or grant access to the Earth Engine assets.

To use the data in another Earth Engine project:

1. Convert the GeoJSON to a supported upload format, such as a zipped shapefile or a CSV with longitude and latitude for point data.
2. Upload it as a table asset.
3. Preserve the label properties needed by the experiment.
4. Update the asset path in the script.

## Data checks

Before training, check the label properties, geometry types, duplicate locations, class counts, and satellite-data coverage.

Match imagery dates to the confirmed survey or growing season where available. For field polygons, check that the boundaries avoid roads, buildings, water, and neighboring fields.

Keep points from the same field together when evaluating performance on unseen fields.
