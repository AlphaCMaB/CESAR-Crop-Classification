// ============================================================
// CESAR: DYNAMIC WORLD PROBABILITIES + RANDOM FOREST
// Spatial 5-fold cross-validation
//
// Goal:
// Use Dynamic World probability outputs as FEATURES,
// then train a local Random Forest using CESAR labels.
//
// Compare against:
//
// 1. Dynamic World zero-shot
// 2. AlphaEarth + RF
//
// Class IDs:
// 0 = builtup
// 1 = snow
// 2 = forest
// 3 = cropland
// 4 = barrenland
// 5 = water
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
// 2. LOAD CESAR LABELS
// ============================================================

var points = ee.FeatureCollection(
  'projects/cesar-509002/assets/CESAR_training_points_v1'
);

print(
  'Original CESAR points:',
  points.size()
);

print(
  'Original class counts:',
  points.aggregate_histogram('class')
);


// ============================================================
// 3. LOAD 2024 DYNAMIC WORLD
// ============================================================

var dw = ee.ImageCollection(
  'GOOGLE/DYNAMICWORLD/V1'
)
  .filterBounds(aoi)
  .filterDate(
    '2024-01-01',
    '2025-01-01'
  );

print(
  'Dynamic World images in 2024:',
  dw.size()
);


// ============================================================
// 4. DYNAMIC WORLD PROBABILITY BANDS
// ============================================================
//
// These are the original 9 Dynamic World classes:
//
// 0 water
// 1 trees
// 2 grass
// 3 flooded_vegetation
// 4 crops
// 5 shrub_and_scrub
// 6 built
// 7 bare
// 8 snow_and_ice
//

var dwBands = [
  'water',
  'trees',
  'grass',
  'flooded_vegetation',
  'crops',
  'shrub_and_scrub',
  'built',
  'bare',
  'snow_and_ice'
];


// ============================================================
// 5. CREATE ANNUAL MEAN PROBABILITY IMAGE
// ============================================================
//
// For every pixel:
//
// water_prob
// trees_prob
// crops_prob
// etc.
//
// We are NOT using argmax here.
// We keep the full probability vector.
//

var dwProb = dw
  .select(dwBands)
  .mean()
  .rename([
    'dw_water',
    'dw_trees',
    'dw_grass',
    'dw_flooded',
    'dw_crops',
    'dw_shrub',
    'dw_built',
    'dw_bare',
    'dw_snow'
  ]);


// ============================================================
// 6. SAMPLE DW PROBABILITIES AT CESAR POINTS
// ============================================================

var samples = dwProb.sampleRegions({

  collection:
    points,

  properties: [
    'class',
    'class_id'
  ],

  scale:
    10,

  geometries:
    true

});

print(
  'Valid Dynamic World samples:',
  samples.size()
);

print(
  'Valid class counts:',
  samples.aggregate_histogram('class')
);


// ============================================================
// 7. FEATURE BANDS
// ============================================================

var featureBands = [
  'dw_water',
  'dw_trees',
  'dw_grass',
  'dw_flooded',
  'dw_crops',
  'dw_shrub',
  'dw_built',
  'dw_bare',
  'dw_snow'
];

print(
  'Input features:',
  featureBands
);


// ============================================================
// 8. CREATE SPATIAL FOLDS
// ============================================================
//
// Same logic as your earlier experiment.
//
// ~3 km geographic cells
//

var cellSize = 0.03;


var spatialSamples = samples.map(function(feature) {

  var coords =
    feature.geometry().coordinates();

  var lon =
    ee.Number(
      coords.get(0)
    );

  var lat =
    ee.Number(
      coords.get(1)
    );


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

    grid_id:
      gridId,

    spatial_fold:
      spatialFold

  });

});


print(
  'Geographic grid cells:',
  spatialSamples.aggregate_count_distinct(
    'grid_id'
  )
);

print(
  'Points per fold:',
  spatialSamples.aggregate_histogram(
    'spatial_fold'
  )
);


// ============================================================
// 9. CLASS ORDER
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
// 10. RUN 5-FOLD SPATIAL CV
// ============================================================

var predictions =
  ee.FeatureCollection([]);


for (var f = 0; f < 5; f++) {

  // ----------------------------------------------------------
  // TRAIN / TEST SPLIT
  // ----------------------------------------------------------

  var train =
    spatialSamples.filter(
      ee.Filter.neq(
        'spatial_fold',
        f
      )
    );


  var test =
    spatialSamples.filter(
      ee.Filter.eq(
        'spatial_fold',
        f
      )
    );


  print(
    '=========================================='
  );

  print(
    'Fold ' + f
  );

  print(
    'Train:',
    train.size()
  );

  print(
    'Test:',
    test.size()
  );


  // ----------------------------------------------------------
  // RANDOM FOREST
  // ----------------------------------------------------------

  var rf =
    ee.Classifier
      .smileRandomForest({

        numberOfTrees:
          50,

        seed:
          42

      })
      .train({

        features:
          train,

        classProperty:
          'class_id',

        inputProperties:
          featureBands

      });


  // ----------------------------------------------------------
  // PREDICT HELD-OUT SPATIAL FOLD
  // ----------------------------------------------------------

  var foldPred =
    test.classify(
      rf,
      'prediction'
    );


  predictions =
    predictions.merge(
      foldPred
    );


  // ----------------------------------------------------------
  // FOLD ACCURACY
  // ----------------------------------------------------------

  var foldMatrix =
    foldPred.errorMatrix(
      'class_id',
      'prediction',
      classOrder
    );


  print(
    'Fold ' + f + ' accuracy:',
    foldMatrix.accuracy()
  );

}


// ============================================================
// 11. OVERALL CONFUSION MATRIX
// ============================================================

var matrix =
  predictions.errorMatrix(
    'class_id',
    'prediction',
    classOrder
  );


print(
  '=========================================='
);

print(
  'DW PROBABILITIES + RF'
);

print(
  'Overall confusion matrix:',
  matrix
);

print(
  'Overall accuracy:',
  matrix.accuracy()
);

print(
  'Kappa:',
  matrix.kappa()
);


// ============================================================
// 12. CONFUSION MATRIX ARRAY
// ============================================================

var arr =
  ee.Array(
    matrix.array()
  );


// ============================================================
// 13. PER-CLASS PRECISION, RECALL, F1
// ============================================================

var classNames = [
  'builtup',
  'snow',
  'forest',
  'cropland',
  'barrenland',
  'water'
];


var metricFeatures = [];


for (var c = 0; c < 6; c++) {

  var TP =
    ee.Number(
      arr.get([c, c])
    );


  // Actual total = row sum
  var actualTotal =
    ee.Number(
      arr
        .slice(
          0,
          c,
          c + 1
        )
        .reduce(
          ee.Reducer.sum(),
          [1]
        )
        .get([0, 0])
    );


  // Predicted total = column sum
  var predictedTotal =
    ee.Number(
      arr
        .slice(
          1,
          c,
          c + 1
        )
        .reduce(
          ee.Reducer.sum(),
          [0]
        )
        .get([0, 0])
    );


  var precision =
    ee.Number(
      ee.Algorithms.If(

        predictedTotal.gt(0),

        TP.divide(
          predictedTotal
        ),

        0

      )
    );


  var recall =
    ee.Number(
      ee.Algorithms.If(

        actualTotal.gt(0),

        TP.divide(
          actualTotal
        ),

        0

      )
    );


  var f1 =
    ee.Number(
      ee.Algorithms.If(

        precision
          .add(recall)
          .gt(0),

        precision
          .multiply(recall)
          .multiply(2)
          .divide(
            precision.add(recall)
          ),

        0

      )
    );


  metricFeatures.push(

    ee.Feature(
      null,
      {

        class_id:
          c,

        class_name:
          classNames[c],

        precision:
          precision,

        recall:
          recall,

        f1:
          f1,

        support:
          actualTotal

      }
    )

  );

}


var metrics =
  ee.FeatureCollection(
    metricFeatures
  );


print(
  'Per-class metrics:',
  metrics
);


// ============================================================
// 14. MACRO F1
// ============================================================

var macroF1 =
  ee.Number(
    metrics.aggregate_mean(
      'f1'
    )
  );


print(
  'Macro F1:',
  macroF1
);


// ============================================================
// 15. CROPLAND METRICS
// ============================================================

var cropMetrics =
  metrics.filter(
    ee.Filter.eq(
      'class_id',
      3
    )
  ).first();


print(
  '=========================================='
);

print(
  'CROPLAND METRICS'
);

print(
  'Cropland precision:',
  cropMetrics.get(
    'precision'
  )
);

print(
  'Cropland recall:',
  cropMetrics.get(
    'recall'
  )
);

print(
  'Cropland F1:',
  cropMetrics.get(
    'f1'
  )
);


// ============================================================
// 16. FINAL SUMMARY
// ============================================================

print(
  '=========================================='
);

print(
  'FINAL SUMMARY'
);

print(
  'Samples:',
  predictions.size()
);

print(
  'Accuracy:',
  matrix.accuracy()
);

print(
  'Kappa:',
  matrix.kappa()
);

print(
  'Macro F1:',
  macroF1
);

print(
  'Cropland recall:',
  cropMetrics.get(
    'recall'
  )
);

print(
  'Cropland F1:',
  cropMetrics.get(
    'f1'
  )
);


// ============================================================
// 17. OPTIONAL: TRAIN FINAL MODEL ON ALL DW-VALID POINTS
// ============================================================
//
// This is NOT used for evaluation.
// It is only for visualization.
//

var finalRF =
  ee.Classifier
    .smileRandomForest({

      numberOfTrees:
        50,

      seed:
        42

    })
    .train({

      features:
        spatialSamples,

      classProperty:
        'class_id',

      inputProperties:
        featureBands

    });


var classified =
  dwProb.classify(
    finalRF
  );


// ============================================================
// 18. DISPLAY MAP
// ============================================================

var palette = [
  'FF00FF',  // builtup
  '00FFFF',  // snow
  '008000',  // forest
  '7FFF00',  // cropland
  'FFA500',  // barren
  '0000FF'   // water
];


Map.addLayer(

  classified.clip(aoi),

  {
    min:
      0,

    max:
      5,

    palette:
      palette
  },

  'DW probabilities + Local RF'

);
