// ============================================================
// CESAR FAIR COMPARISON
// DYNAMIC WORLD vs ALPHAEARTH + RANDOM FOREST
// SAME VALID POINTS, SAME SPATIAL CV
// ============================================================


// ============================================================
// 1. LOAD KASKI
// ============================================================

var kaski = ee.FeatureCollection(
  'projects/cesar-509002/assets/Kaski'
);

var aoi = kaski.geometry();

Map.centerObject(aoi, 9);

Map.addLayer(
  kaski.style({
    color: 'FF0000',
    fillColor: '00000000',
    width: 2
  }),
  {},
  'Kaski AOI'
);


// ============================================================
// 2. LOAD CESAR TRAINING POINTS
// ============================================================

var rawTrainingPoints = ee.FeatureCollection(
  'projects/cesar-509002/assets/CESAR_training_points_v1'
);

print(
  'Raw CESAR points:',
  rawTrainingPoints.size()
);


// ============================================================
// 3. GIVE EVERY POINT A UNIQUE ID
// ============================================================
//
// This prevents Earth Engine from throwing:
// "collection contains a feature with no id"
//

var pointList = rawTrainingPoints.toList(
  rawTrainingPoints.size()
);

var pointIndices = ee.List.sequence(
  0,
  rawTrainingPoints.size().subtract(1)
);

var trainingPoints = ee.FeatureCollection(
  pointIndices.map(function(i) {

    i = ee.Number(i);

    var f = ee.Feature(
      pointList.get(i)
    );

    var id = i.format('%05d');

    return ee.Feature(
      f.geometry(),
      f.toDictionary()
    )
    .set('point_id', id)
    .set('system:index', id);

  })
);


print(
  'Indexed CESAR points:',
  trainingPoints.size()
);

print(
  'First indexed point:',
  trainingPoints.first()
);

print(
  'Points per class:',
  trainingPoints.aggregate_histogram('class')
);


// ============================================================
// 4. LOAD 2024 DYNAMIC WORLD
// ============================================================

var dw2024 = ee.ImageCollection(
  'GOOGLE/DYNAMICWORLD/V1'
)
.filterDate(
  '2024-01-01',
  '2025-01-01'
)
.filterBounds(aoi);


print(
  'Number of Dynamic World images:',
  dw2024.size()
);


// ============================================================
// 5. CREATE 6-CLASS DYNAMIC WORLD PREDICTION
// ============================================================
//
// CESAR IDs:
//
// 0 = builtup
// 1 = snow
// 2 = forest
// 3 = cropland
// 4 = barrenland
// 5 = water
//
// Dynamic World probability bands are placed in
// exactly that same order.
//

var dwSixBands = [
  'built',
  'snow_and_ice',
  'trees',
  'crops',
  'bare',
  'water'
];


// Mean probability across 2024
var dwMeanProb = dw2024
  .select(dwSixBands)
  .mean();


// Highest-probability class
var dwSixLabel = dwMeanProb
  .toArray()
  .arrayArgmax()
  .arrayGet([0])
  .rename('dw_class');


// ============================================================
// 6. LOAD 2024 GOOGLE SATELLITE EMBEDDINGS
// ============================================================

var embeddings = ee.ImageCollection(
  'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL'
);

var embeddingImage = embeddings
  .filterDate(
    '2024-01-01',
    '2025-01-01'
  )
  .filterBounds(aoi)
  .mosaic()
  .select('A.*');


var featureBands = embeddingImage.bandNames();


print(
  'AlphaEarth feature bands:',
  featureBands
);


// ============================================================
// 7. COMBINE ALPHAEARTH + DYNAMIC WORLD
// ============================================================
//
// Sampling this combined image means:
//
// if either model is masked,
// the point is excluded.
//
// This gives us the exact common-valid dataset.
//

var combinedImage = embeddingImage
  .addBands(dwSixLabel);


// ============================================================
// 8. SAMPLE BOTH MODELS AT CESAR POINTS
// ============================================================

var commonSamples = combinedImage.sampleRegions({
  collection: trainingPoints,

  properties: [
    'class',
    'class_id',
    'point_id'
  ],

  scale: 10,

  geometries: true
});


print(
  'Common samples available to both methods:',
  commonSamples.size()
);

print(
  'Common samples per class:',
  commonSamples.aggregate_histogram('class')
);

print(
  'First common sample:',
  commonSamples.first()
);


// ============================================================
// 9. REASSIGN IDS AFTER SAMPLING
// ============================================================
//
// sampleRegions may generate new features.
// We therefore explicitly give these samples IDs again.
//

var commonList = commonSamples.toList(
  commonSamples.size()
);

var commonIndices = ee.List.sequence(
  0,
  commonSamples.size().subtract(1)
);


var indexedCommonSamples = ee.FeatureCollection(
  commonIndices.map(function(i) {

    i = ee.Number(i);

    var f = ee.Feature(
      commonList.get(i)
    );

    var id = i.format('%05d');

    return ee.Feature(
      f.geometry(),
      f.toDictionary()
    )
    .set('sample_id', id)
    .set('system:index', id);

  })
);


print(
  'Indexed common samples:',
  indexedCommonSamples.size()
);


// ============================================================
// 10. CREATE SPATIAL 5-FOLD ASSIGNMENT
// ============================================================
//
// Same geographic split as your previous experiment.
//
// 0.03 degrees ~ 3 km
//

var cellSize = 0.03;


var spatialSamples = indexedCommonSamples.map(
  function(feature) {

    var coords =
      feature.geometry().coordinates();

    var lon =
      ee.Number(coords.get(0));

    var lat =
      ee.Number(coords.get(1));


    var gridX =
      lon
        .divide(cellSize)
        .floor();


    var gridY =
      lat
        .divide(cellSize)
        .floor();


    var gridId =
      gridX
        .format()
        .cat('_')
        .cat(
          gridY.format()
        );


    var spatialFold =
      gridX
        .add(
          gridY.multiply(3)
        )
        .mod(5)
        .int();


    return feature.set({
      grid_x: gridX,
      grid_y: gridY,
      grid_id: gridId,
      spatial_fold: spatialFold
    });
  }
);


print(
  'Number of geographic grid cells:',
  spatialSamples.aggregate_count_distinct('grid_id')
);

print(
  'Points per spatial fold:',
  spatialSamples.aggregate_histogram('spatial_fold')
);



// ============================================================
// OVERFITTING CHECK:
// TRAINING ACCURACY vs SPATIAL VALIDATION ACCURACY
// ============================================================

var treeCounts = [
  5,
  10,
  25,
  50,
  100,
  200,
  300
];

var curveFeatures = [];


// ------------------------------------------------------------
// Loop over number of trees
// ------------------------------------------------------------

treeCounts.forEach(function(nTrees) {

  var totalTrainCorrect = ee.Number(0);
  var totalTrainN = ee.Number(0);

  var totalValCorrect = ee.Number(0);
  var totalValN = ee.Number(0);


  // ----------------------------------------------------------
  // 5 spatial folds
  // ----------------------------------------------------------

  for (var f = 0; f < 5; f++) {

    var foldTrain = spatialSamples.filter(
      ee.Filter.neq(
        'spatial_fold',
        f
      )
    );

    var foldTest = spatialSamples.filter(
      ee.Filter.eq(
        'spatial_fold',
        f
      )
    );


    // Train RF
    var rf = ee.Classifier
      .smileRandomForest({
        numberOfTrees: nTrees,
        seed: 42
      })
      .train({
        features: foldTrain,
        classProperty: 'class_id',
        inputProperties: featureBands
      });


    // ========================================================
    // TRAINING ACCURACY
    // ========================================================

    var trainPredictions = foldTrain.classify(
      rf,
      'prediction'
    );

    var trainMatrix = trainPredictions.errorMatrix(
      'class_id',
      'prediction',
      [0, 1, 2, 3, 4, 5]
    );


    var trainN = foldTrain.size();

    var trainCorrect = ee.Number(
      trainMatrix.accuracy()
    ).multiply(trainN);


    totalTrainCorrect =
      totalTrainCorrect.add(
        trainCorrect
      );

    totalTrainN =
      totalTrainN.add(
        trainN
      );


    // ========================================================
    // SPATIAL VALIDATION ACCURACY
    // ========================================================

    var valPredictions = foldTest.classify(
      rf,
      'prediction'
    );

    var valMatrix = valPredictions.errorMatrix(
      'class_id',
      'prediction',
      [0, 1, 2, 3, 4, 5]
    );


    var valN = foldTest.size();

    var valCorrect = ee.Number(
      valMatrix.accuracy()
    ).multiply(valN);


    totalValCorrect =
      totalValCorrect.add(
        valCorrect
      );

    totalValN =
      totalValN.add(
        valN
      );
  }


  // ----------------------------------------------------------
  // Weighted accuracy across all folds
  // ----------------------------------------------------------

  var trainAccuracy =
    totalTrainCorrect.divide(
      totalTrainN
    );

  var valAccuracy =
    totalValCorrect.divide(
      totalValN
    );


  // Convert accuracy to error
  var trainError =
    ee.Number(1).subtract(
      trainAccuracy
    );

  var valError =
    ee.Number(1).subtract(
      valAccuracy
    );


  curveFeatures.push(
    ee.Feature(null, {

      trees:
        nTrees,

      training_accuracy:
        trainAccuracy,

      validation_accuracy:
        valAccuracy,

      training_error:
        trainError,

      validation_error:
        valError

    })
  );
});


// ============================================================
// 11. RUN RANDOM FOREST 5-FOLD SPATIAL CV
// ============================================================

var allRFPredictions = ee.FeatureCollection([]);


for (var f = 0; f < 5; f++) {

  var foldTrain = spatialSamples.filter(
    ee.Filter.neq(
      'spatial_fold',
      f
    )
  );


  var foldTest = spatialSamples.filter(
    ee.Filter.eq(
      'spatial_fold',
      f
    )
  );


  print(
    'Fold ' + f + ' train size:',
    foldTrain.size()
  );

  print(
    'Fold ' + f + ' test size:',
    foldTest.size()
  );


  var rf = ee.Classifier
    .smileRandomForest({
      numberOfTrees: 50,
      seed: 42
    })
    .train({
      features: foldTrain,
      classProperty: 'class_id',
      inputProperties: featureBands
    });


  var foldPredictions = foldTest.classify(
    rf,
    'rf_class'
  );


  allRFPredictions = allRFPredictions.merge(
    foldPredictions
  );
}


// ============================================================
// 12. REINDEX RF PREDICTIONS
// ============================================================
//
// We give the merged prediction features IDs as well,
// to avoid any ID-related error later.
//

var predictionList = allRFPredictions.toList(
  allRFPredictions.size()
);

var predictionIndices = ee.List.sequence(
  0,
  allRFPredictions.size().subtract(1)
);


var indexedPredictions = ee.FeatureCollection(
  predictionIndices.map(function(i) {

    i = ee.Number(i);

    var f = ee.Feature(
      predictionList.get(i)
    );

    var id = i.format('%05d');

    return ee.Feature(
      f.geometry(),
      f.toDictionary()
    )
    .set('prediction_id', id)
    .set('system:index', id);

  })
);


print(
  'Total out-of-fold RF predictions:',
  indexedPredictions.size()
);


// ============================================================
// 13. CLASS ORDER
// ============================================================

var classOrder = [
  0,
  1,
  2,
  3,
  4,
  5
];


// ============================================================
// 14. RANDOM FOREST CONFUSION MATRIX
// ============================================================

var rfMatrix = indexedPredictions.errorMatrix(
  'class_id',
  'rf_class',
  classOrder
);


print(
  '=========================================='
);

print(
  'ALPHAEARTH + RF RESULTS'
);

print(
  'RF confusion matrix:',
  rfMatrix
);

print(
  'RF overall accuracy:',
  rfMatrix.accuracy()
);

print(
  'RF kappa:',
  rfMatrix.kappa()
);

print(
  'RF recall / producer accuracy:',
  rfMatrix.producersAccuracy()
);

print(
  'RF precision / user accuracy:',
  rfMatrix.consumersAccuracy()
);


// ============================================================
// 15. DYNAMIC WORLD CONFUSION MATRIX
// ============================================================
//
// Uses the exact same points as the RF predictions.
//

var dwMatrix = indexedPredictions.errorMatrix(
  'class_id',
  'dw_class',
  classOrder
);


print(
  '=========================================='
);

print(
  'DYNAMIC WORLD RESULTS'
);

print(
  'DW confusion matrix:',
  dwMatrix
);

print(
  'DW overall accuracy:',
  dwMatrix.accuracy()
);

print(
  'DW kappa:',
  dwMatrix.kappa()
);

print(
  'DW recall / producer accuracy:',
  dwMatrix.producersAccuracy()
);

print(
  'DW precision / user accuracy:',
  dwMatrix.consumersAccuracy()
);


// ============================================================
// 16. FAIR SAME-POINT COMPARISON
// ============================================================

print(
  '=========================================='
);

print(
  'FAIR SAME-POINT COMPARISON'
);

print(
  'Number of compared points:',
  indexedPredictions.size()
);

print(
  'RF accuracy:',
  rfMatrix.accuracy()
);

print(
  'Dynamic World accuracy:',
  dwMatrix.accuracy()
);

print(
  'RF minus Dynamic World:',
  ee.Number(
    rfMatrix.accuracy()
  ).subtract(
    dwMatrix.accuracy()
  )
);


// ============================================================
// 17. COUNT CORRECT / INCORRECT
// ============================================================

var rfCorrect = indexedPredictions.filter(
  ee.Filter.equals({
    leftField: 'class_id',
    rightField: 'rf_class'
  })
);

var rfIncorrect = indexedPredictions.filter(
  ee.Filter.notEquals({
    leftField: 'class_id',
    rightField: 'rf_class'
  })
);


var dwCorrect = indexedPredictions.filter(
  ee.Filter.equals({
    leftField: 'class_id',
    rightField: 'dw_class'
  })
);

var dwIncorrect = indexedPredictions.filter(
  ee.Filter.notEquals({
    leftField: 'class_id',
    rightField: 'dw_class'
  })
);


print(
  'RF correct:',
  rfCorrect.size()
);

print(
  'RF incorrect:',
  rfIncorrect.size()
);

print(
  'DW correct:',
  dwCorrect.size()
);

print(
  'DW incorrect:',
  dwIncorrect.size()
);


// ============================================================
// 18. FIND MODEL DISAGREEMENTS
// ============================================================

var disagreement = indexedPredictions.filter(
  ee.Filter.notEquals({
    leftField: 'rf_class',
    rightField: 'dw_class'
  })
);


print(
  'RF vs Dynamic World disagreements:',
  disagreement.size()
);


// ============================================================
// 19. DISPLAY DYNAMIC WORLD MAP
// ============================================================

var classVis = {

  min: 0,

  max: 5,

  palette: [
    'FF00FF', // builtup
    'FFFFFF', // snow
    '006400', // forest
    '7CFC00', // cropland
    'FFA500', // barrenland
    '0000FF'  // water
  ]
};


Map.addLayer(
  dwSixLabel.clip(aoi),
  classVis,
  'Dynamic World - CESAR 6 Classes'
);


// ============================================================
// 20. DISPLAY ERROR POINTS
// ============================================================

Map.addLayer(
  dwIncorrect.style({
    color: 'FF0000',
    pointSize: 6
  }),
  {},
  'Dynamic World Errors',
  false
);


Map.addLayer(
  rfIncorrect.style({
    color: 'FFFF00',
    pointSize: 6
  }),
  {},
  'RF Errors',
  false
);


Map.addLayer(
  disagreement.style({
    color: '00FFFF',
    pointSize: 5
  }),
  {},
  'RF vs DW Disagreement',
  false
);


// ============================================================
// 21. FINAL SUMMARY
// ============================================================

print(
  '=========================================='
);

print(
  'FINAL SUMMARY'
);

print(
  'Original CESAR labels:',
  trainingPoints.size()
);

print(
  'Common valid points:',
  indexedCommonSamples.size()
);

print(
  'RF evaluated points:',
  indexedPredictions.size()
);

print(
  'RF spatial CV accuracy:',
  rfMatrix.accuracy()
);

print(
  'RF kappa:',
  rfMatrix.kappa()
);

print(
  'Dynamic World accuracy:',
  dwMatrix.accuracy()
);

print(
  'Dynamic World kappa:',
  dwMatrix.kappa()
);

print(
  'Accuracy improvement of RF over DW:',
  ee.Number(
    rfMatrix.accuracy()
  ).subtract(
    dwMatrix.accuracy()
  )
);

// ============================================================
// 22. READABLE CONFUSION MATRICES + PER-CLASS METRICS
// ============================================================
//
// Matrix convention:
//
// ROW    = actual CESAR class
// COLUMN = predicted class
//
// Class order:
// 0 builtup
// 1 snow
// 2 forest
// 3 cropland
// 4 barrenland
// 5 water
// ============================================================


var classNames = [
  'builtup',
  'snow',
  'forest',
  'cropland',
  'barrenland',
  'water'
];


// ============================================================
// FUNCTION TO ANALYZE A CONFUSION MATRIX
// ============================================================

function analyzeMatrix(matrix, modelName) {

  var array = ee.Array(matrix.array());

  print(
    '=========================================='
  );

  print(
    modelName + ' — LABELED CONFUSION MATRIX'
  );


  // ----------------------------------------------------------
  // Print each actual-class row separately
  // ----------------------------------------------------------

  for (var i = 0; i < 6; i++) {

    var row = array
      .slice(0, i, i + 1)
      .toList()
      .get(0);

    print(
      'Actual ' + classNames[i] +
      ' → predicted [builtup, snow, forest, cropland, barrenland, water]:',
      row
    );
  }


  // ----------------------------------------------------------
  // Calculate per-class metrics
  // ----------------------------------------------------------

  var metrics = [];

  for (var c = 0; c < 6; c++) {

    // True positives
    var TP = ee.Number(
      array.get([c, c])
    );


    // Total actual examples of this class
    var actualTotal = ee.Number(
      array
        .slice(0, c, c + 1)
        .reduce(
          ee.Reducer.sum(),
          [1]
        )
        .get([0, 0])
    );


    // Total predictions assigned to this class
    var predictedTotal = ee.Number(
      array
        .slice(1, c, c + 1)
        .reduce(
          ee.Reducer.sum(),
          [0]
        )
        .get([0, 0])
    );


    // Recall:
    // Of all actual examples of this class,
    // how many did the model correctly identify?
    var recall = ee.Algorithms.If(
      actualTotal.gt(0),
      TP.divide(actualTotal),
      null
    );


    // Precision:
    // Of everything predicted as this class,
    // how many were actually correct?
    var precision = ee.Algorithms.If(
      predictedTotal.gt(0),
      TP.divide(predictedTotal),
      null
    );


    // F1 score
    var precisionNumber = ee.Number(
      ee.Algorithms.If(
        predictedTotal.gt(0),
        TP.divide(predictedTotal),
        0
      )
    );

    var recallNumber = ee.Number(
      ee.Algorithms.If(
        actualTotal.gt(0),
        TP.divide(actualTotal),
        0
      )
    );


    var f1 = ee.Algorithms.If(
      precisionNumber
        .add(recallNumber)
        .gt(0),

      precisionNumber
        .multiply(recallNumber)
        .multiply(2)
        .divide(
          precisionNumber.add(recallNumber)
        ),

      0
    );


    metrics.push(
      ee.Feature(null, {

        model:
          modelName,

        class_id:
          c,

        class_name:
          classNames[c],

        actual_count:
          actualTotal,

        predicted_count:
          predictedTotal,

        correct:
          TP,

        recall:
          recall,

        precision:
          precision,

        f1:
          f1

      })
    );
  }


  var metricsFC =
    ee.FeatureCollection(metrics);


  print(
    modelName + ' — PER-CLASS METRICS:',
    metricsFC
  );


  return metricsFC;
}


// ============================================================
// 23. ANALYZE RANDOM FOREST
// ============================================================

var rfMetrics = analyzeMatrix(
  rfMatrix,
  'AlphaEarth + RF'
);


// ============================================================
// 24. ANALYZE DYNAMIC WORLD
// ============================================================

var dwMetrics = analyzeMatrix(
  dwMatrix,
  'Dynamic World'
);


// ============================================================
// 25. COMBINE METRICS FOR EASY COMPARISON
// ============================================================

var allMetrics =
  rfMetrics.merge(
    dwMetrics
  );


print(
  '=========================================='
);

print(
  'ALL PER-CLASS METRICS',
  allMetrics
);
