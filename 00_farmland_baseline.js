// Geometry Imports required: aoi, farmland, residential, river.

// 1. Load the annual Satellite Embedding dataset.
var embeddings = ee.ImageCollection(
  'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL'
);

// 2. Show the area of interest.
Map.setOptions('SATELLITE');
Map.centerObject(aoi, 12);
Map.addLayer(aoi, {color: 'yellow'}, 'Area of interest');

// 3. Find 2024 embedding tiles covering our area.
var localEmbeddings = embeddings
  .filterDate('2024-01-01', '2025-01-01')
  .filterBounds(aoi);

print('Number of local tiles:', localEmbeddings.size());
print('First local image:', localEmbeddings.first());

// 4. Combine the tiles and retain all 64 feature bands.
var embeddingImage = localEmbeddings
  .mosaic()
  .select('A.*');

print('Embedding bands (expect A00–A63):',
      embeddingImage.bandNames());

// 5. Display three bands as a false-color preview.
// Sampling below still uses ALL 64 bands.
var vis = {
  min: -0.3,
  max: 0.3,
  bands: ['A01', 'A16', 'A09']
};

Map.addLayer(
  embeddingImage.clip(aoi),
  vis,
  'Satellite Embedding 2024 (preview)'
);

// 6. Label the example polygons.
// 1 = farmland; 0 = non-farmland.
var farmlandFeature = ee.Feature(farmland, {
  'class': 1,
  'label': 'farmland'
});

var residentialFeature = ee.Feature(residential, {
  'class': 0,
  'label': 'nonfarmland'
});

var riverFeature = ee.Feature(river, {
  'class': 0,
  'label': 'nonfarmland'
});

var labels = ee.FeatureCollection([
  farmlandFeature,
  residentialFeature,
  riverFeature
]);

Map.addLayer(labels, {color: 'red'}, 'Labeled polygons');

// 7. Extract the embedding values beneath labeled polygons.
var samples = embeddingImage.sampleRegions({
  collection: labels,
  properties: ['class', 'label'],
  scale: 10,
  geometries: true
});

print('Number of sampled pixels:', samples.size());
print('First sampled pixel:', samples.first());
print('First 10 sampled pixels:', samples.limit(10));
