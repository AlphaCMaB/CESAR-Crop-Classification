// ============================================================
// LOAD THREE CROP DATASETS
// ============================================================

var paddy = ee.FeatureCollection('projects/cesar-509002/assets/Paddy');
var potato = ee.FeatureCollection('projects/cesar-509002/assets/potato');
var mustard = ee.FeatureCollection('projects/cesar-509002/assets/Mustard');

print('Paddy size:', paddy.size());
print('Potato size:', potato.size());
print('Mustard size:', mustard.size());
print('Paddy first:', paddy.first());
print('Potato first:', potato.first());
print('Mustard first:', mustard.first());

// ============================================================
// ASSIGN CLASS LABELS
// ============================================================
// 0 = paddy
// 1 = potato
// 2 = mustard

function setClass(fc, className, classId) {
  return fc.map(function(f) {
    return f.set({
      class: className,
      class_id: classId
    });
  });
}

var paddyLabeled = setClass(paddy, 'paddy', 0);
var potatoLabeled = setClass(potato, 'potato', 1);
var mustardLabeled = setClass(mustard, 'mustard', 2);

var allPoints = paddyLabeled
  .merge(potatoLabeled)
  .merge(mustardLabeled);

print('Total labeled points:', allPoints.size());
print('Points per class:', allPoints.aggregate_histogram('class'));

Map.centerObject(allPoints, 9);
Map.addLayer(paddyLabeled.style({color: '00FF00', pointSize: 4}), {}, 'Paddy');
Map.addLayer(potatoLabeled.style({color: 'FFA500', pointSize: 4}), {}, 'Potato');
Map.addLayer(mustardLabeled.style({color: 'FFFF00', pointSize: 4}), {}, 'Mustard');

// ============================================================
// SAMPLE GOOGLE SATELLITE EMBEDDINGS
// ============================================================

var aoi = allPoints.geometry().bounds();

var embeddingImage = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
  .filterDate('2024-01-01', '2025-01-01')
  .filterBounds(aoi)
  .mosaic()
  .select('A.*');

var samples = embeddingImage.sampleRegions({
  collection: allPoints,
  properties: ['class', 'class_id'],
  scale: 10,
  geometries: true
});

var featureBands = embeddingImage.bandNames();

print('Samples with embeddings:', samples.size());
print('First sample:', samples.first());
print('Input features:', featureBands);
print('Samples per class:', samples.aggregate_histogram('class'));

// ============================================================
// TRAIN / TEST SPLIT (80 / 20)
// ============================================================

var withRandom = samples.randomColumn('random', 42);
var training = withRandom.filter(ee.Filter.lt('random', 0.8));
var testing  = withRandom.filter(ee.Filter.gte('random', 0.8));

print('Training samples:', training.size());
print('Testing samples:', testing.size());
print('Train class counts:', training.aggregate_histogram('class'));
print('Test class counts:', testing.aggregate_histogram('class'));

// ============================================================
// TRAIN RANDOM FOREST
// ============================================================

var rf = ee.Classifier.smileRandomForest({
  numberOfTrees: 200,
  seed: 40
}).train({
  features: training,
  classProperty: 'class_id',
  inputProperties: featureBands
});

print('Random Forest:', rf);

// ============================================================
// TEST
// ============================================================

var classOrder = [0, 1, 2];
var classNames = ['paddy', 'potato', 'mustard'];

var tested = testing.classify(rf);
var cm = tested.errorMatrix('class_id', 'classification', classOrder);

print('Confusion matrix:', cm);
print('Overall accuracy:', cm.accuracy());
print('Kappa:', cm.kappa());
print('Recall (producer):', cm.producersAccuracy());
print('Precision (consumer):', cm.consumersAccuracy());

var recall = ee.Array(cm.producersAccuracy()).toList();
var precision = ee.List(ee.Array(cm.consumersAccuracy()).toList().get(0));

var metrics = ee.Dictionary.fromLists(
  classNames,
  ee.List.sequence(0, 2).map(function(i) {
    i = ee.Number(i);
    return ee.Dictionary({
      recall: recall.get(i),
      precision: precision.get(i)
    });
  })
);

print('Metrics by class:', metrics);

// ============================================================
// CLASSIFY THE FULL AREA + DISPLAY
// ============================================================

var classified = embeddingImage.classify(rf);

var classVis = {
  min: 0,
  max: 2,
  palette: [
    '00FF00', // paddy
    'FFA500', // potato
    'FFFF00'  // mustard
  ]
};

Map.addLayer(classified.clip(aoi), classVis, 'RF Crop Classification');


// ============================================================
// COMPARE RF WITH DIFFERENT NUMBER OF TREES
// ============================================================

var treeCounts = [10, 50, 100, 200, 300, 500];
var treeResults = [];

for (var i = 0; i < treeCounts.length; i++) {
  var nTrees = treeCounts[i];

  var rfN = ee.Classifier.smileRandomForest({
    numberOfTrees: nTrees,
    seed: 42
  }).train({
    features: training,
    classProperty: 'class_id',
    inputProperties: featureBands
  });

  var testedN = testing.classify(rfN);
  var cmN = testedN.errorMatrix('class_id', 'classification', [0, 1, 2]);

  print('Trees = ' + nTrees + ' accuracy:', cmN.accuracy());
  print('Trees = ' + nTrees + ' kappa:', cmN.kappa());

  treeResults.push(
    ee.Feature(null, {
      numberOfTrees: nTrees,
      accuracy: cmN.accuracy(),
      kappa: cmN.kappa()
    })
  );
}

var treeComparison = ee.FeatureCollection(treeResults);

print('Tree comparison table:', treeComparison);

// Accuracy vs number of trees
print(
  ui.Chart.feature.byFeature({
    features: treeComparison.sort('numberOfTrees'),
    xProperty: 'numberOfTrees',
    yProperties: ['accuracy']
  })
  .setChartType('LineChart')
  .setOptions({
    title: 'Random Forest Accuracy vs Number of Trees',
    hAxis: {title: 'Number of Trees'},
    vAxis: {
      title: 'Accuracy',
      viewWindow: {min: 0, max: 1}
    },
    pointSize: 6,
    lineWidth: 2
  })
);

// Kappa vs number of trees
print(
  ui.Chart.feature.byFeature({
    features: treeComparison.sort('numberOfTrees'),
    xProperty: 'numberOfTrees',
    yProperties: ['kappa']
  })
  .setChartType('LineChart')
  .setOptions({
    title: 'Random Forest Kappa vs Number of Trees',
    hAxis: {title: 'Number of Trees'},
    vAxis: {
      title: 'Kappa',
      viewWindow: {min: 0, max: 1}
    },
    pointSize: 6,
    lineWidth: 2
  })
);

// Both metrics on one chart
print(
  ui.Chart.feature.byFeature({
    features: treeComparison.sort('numberOfTrees'),
    xProperty: 'numberOfTrees',
    yProperties: ['accuracy', 'kappa']
  })
  .setChartType('ColumnChart')
  .setOptions({
    title: 'RF Accuracy & Kappa by Number of Trees',
    hAxis: {title: 'Number of Trees'},
    vAxis: {
      title: 'Score',
      viewWindow: {min: 0, max: 1}
    }
  })
);
