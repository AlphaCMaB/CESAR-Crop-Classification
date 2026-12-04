// ============================================================
// CESAR RF OVERFITTING CHECK
// TRAINING vs SPATIAL VALIDATION ACCURACY
// ============================================================


// ============================================================
// 1. LOAD KASKI
// ============================================================

var kaski = ee.FeatureCollection(
  'projects/cesar-509002/assets/Kaski'
);

var aoi = kaski.geometry();

Map.centerObject(aoi, 9);


// ============================================================
// 2. LOAD CESAR POINTS
// ============================================================

var trainingPoints = ee.FeatureCollection(
  'projects/cesar-509002/assets/CESAR_training_points_v1'
);

print(
  'Total CESAR points:',
  trainingPoints.size()
);

print(
  'Points per class:',
  trainingPoints.aggregate_histogram('class')
);


// ============================================================
// 3. LOAD 2024 ALPHAEARTH EMBEDDINGS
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
  'Number of AlphaEarth bands:',
  featureBands.size()
);


// ============================================================
// 4. SAMPLE EMBEDDINGS AT CESAR POINTS
// ============================================================

var samples = embeddingImage.sampleRegions({
  collection: trainingPoints,
  properties: [
    'class',
    'class_id'
  ],
  scale: 10,
  geometries: true
});

print(
  'Usable AlphaEarth samples:',
  samples.size()
);


// ============================================================
// 5. CREATE SAME SPATIAL 5-FOLD SPLIT
// ============================================================
//
// 0.03 degrees ≈ 3 km around Nepal
//

var cellSize = 0.03;


var spatialSamples = samples.map(function(feature) {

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


  var spatialFold =
    gridX
      .add(
        gridY.multiply(3)
      )
      .mod(5)
      .int();


  return feature.set({
    spatial_fold:
      spatialFold
  });

});


print(
  'Points per spatial fold:',
  spatialSamples.aggregate_histogram('spatial_fold')
);


// ============================================================
// 6. TREE COUNTS TO TEST
// ============================================================
//
// Start small to avoid memory problems.
//

var treeCounts = [
  10,
  25,
  50,
  100,
  200
];


// ============================================================
// 7. FUNCTION TO TEST ONE TREE COUNT
// ============================================================

function evaluateTrees(nTrees) {

  nTrees = ee.Number(nTrees);

  var foldResults = [];


  // ----------------------------------------------------------
  // Evaluate each of the 5 spatial folds
  // ----------------------------------------------------------

  for (var f = 0; f < 5; f++) {

    var train = spatialSamples.filter(
      ee.Filter.neq(
        'spatial_fold',
        f
      )
    );


    var validation = spatialSamples.filter(
      ee.Filter.eq(
        'spatial_fold',
        f
      )
    );


    var classifier = ee.Classifier
      .smileRandomForest({
        numberOfTrees: nTrees,
        seed: 42
      })
      .train({
        features: train,
        classProperty: 'class_id',
        inputProperties: featureBands
      });


    // ========================================================
    // TRAINING ACCURACY
    // ========================================================

    var trainPred = train.classify(
      classifier,
      'pred'
    );

    var trainMatrix = trainPred.errorMatrix(
      'class_id',
      'pred',
      [0, 1, 2, 3, 4, 5]
    );

    var trainAccuracy =
      trainMatrix.accuracy();


    // ========================================================
    // VALIDATION ACCURACY
    // ========================================================

    var valPred = validation.classify(
      classifier,
      'pred'
    );

    var valMatrix = valPred.errorMatrix(
      'class_id',
      'pred',
      [0, 1, 2, 3, 4, 5]
    );

    var valAccuracy =
      valMatrix.accuracy();


    // --------------------------------------------------------
    // Save only summary numbers
    // --------------------------------------------------------

    foldResults.push(
      ee.Feature(null, {

        fold:
          f,

        train_n:
          train.size(),

        val_n:
          validation.size(),

        train_accuracy:
          trainAccuracy,

        val_accuracy:
          valAccuracy

      })
    );
  }


  var foldFC =
    ee.FeatureCollection(
      foldResults
    );


  // ==========================================================
  // WEIGHTED TRAINING ACCURACY
  // ==========================================================

  var trainCorrect =
    foldFC.map(function(ft) {

      var n =
        ee.Number(
          ft.get('train_n')
        );

      var acc =
        ee.Number(
          ft.get('train_accuracy')
        );

      return ft.set(
        'train_correct',
        n.multiply(acc)
      );

    });


  var weightedTrainAccuracy =
    ee.Number(
      trainCorrect.aggregate_sum(
        'train_correct'
      )
    )
    .divide(
      trainCorrect.aggregate_sum(
        'train_n'
      )
    );


  // ==========================================================
  // WEIGHTED VALIDATION ACCURACY
  // ==========================================================

  var valCorrect =
    foldFC.map(function(ft) {

      var n =
        ee.Number(
          ft.get('val_n')
        );

      var acc =
        ee.Number(
          ft.get('val_accuracy')
        );

      return ft.set(
        'val_correct',
        n.multiply(acc)
      );

    });


  var weightedValAccuracy =
    ee.Number(
      valCorrect.aggregate_sum(
        'val_correct'
      )
    )
    .divide(
      valCorrect.aggregate_sum(
        'val_n'
      )
    );


  // ==========================================================
  // RETURN ONE ROW FOR THIS TREE COUNT
  // ==========================================================

  return ee.Feature(null, {

    trees:
      nTrees,

    training_accuracy:
      weightedTrainAccuracy,

    validation_accuracy:
      weightedValAccuracy,

    training_error:
      ee.Number(1)
        .subtract(
          weightedTrainAccuracy
        ),

    validation_error:
      ee.Number(1)
        .subtract(
          weightedValAccuracy
        )

  });

}


// ============================================================
// 8. RUN THE TREE-COUNT EXPERIMENT
// ============================================================

var results = ee.FeatureCollection(
  ee.List(treeCounts).map(
    evaluateTrees
  )
);


print(
  'RF overfitting results:',
  results
);


// ============================================================
// 9. TRAINING vs VALIDATION ACCURACY
// ============================================================

var accuracyChart =
  ui.Chart.feature.byFeature(
    results,
    'trees',
    [
      'training_accuracy',
      'validation_accuracy'
    ]
  )
  .setChartType(
    'LineChart'
  )
  .setOptions({

    title:
      'Random Forest: Training vs Spatial Validation Accuracy',

    hAxis: {
      title:
        'Number of Trees'
    },

    vAxis: {
      title:
        'Accuracy',
      viewWindow: {
        min: 0,
        max: 1
      }
    },

    lineWidth:
      2,

    pointSize:
      6,

    legend: {
      position:
        'bottom'
    }

  });


print(
  accuracyChart
);


// ============================================================
// 10. TRAINING vs VALIDATION ERROR
// ============================================================

var errorChart =
  ui.Chart.feature.byFeature(
    results,
    'trees',
    [
      'training_error',
      'validation_error'
    ]
  )
  .setChartType(
    'LineChart'
  )
  .setOptions({

    title:
      'Random Forest: Training vs Spatial Validation Error',

    hAxis: {
      title:
        'Number of Trees'
    },

    vAxis: {
      title:
        'Error Rate',
      viewWindow: {
        min: 0,
        max: 1
      }
    },

    lineWidth:
      2,

    pointSize:
      6,

    legend: {
      position:
        'bottom'
    }

  });


print(
  errorChart
);


// ============================================================
// 11. PRINT EACH TREE COUNT CLEARLY
// ============================================================

treeCounts.forEach(function(nTrees) {

  var row = results.filter(
    ee.Filter.eq(
      'trees',
      nTrees
    )
  ).first();


  print(
    'Trees = ' + nTrees,
    row
  );

});
