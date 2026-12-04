// ============================================================
// CESAR: GRADIENT TREE BOOST AND CART
//
// Includes:
// - Parameter search
// - Spatial 5-fold cross-validation
// - Training versus validation plots
// - Training-size learning curves
// - Accuracy and Macro-F1
// - CSV exports
//
// Classes:
//   0 = Mustard
//   1 = Paddy
//   2 = Potato
//
// Validation scores select parameters.
// They are not independent final test scores.
// ============================================================


// ============================================================
// 1. SETTINGS
// ============================================================

// Confirm that this year matches your crop labels.
var YEAR = 2024;

var SEED = 42;
var CRS = 'EPSG:32644';
var SCALE = 10;
var CELL_METERS = 3000;

// ALL = both models.
// Alternatively use 'GTB' or 'CART'.
var RUN_TYPE = 'ALL';

var RANK_BY = 'validation_macro_f1';
// Alternative: 'validation_accuracy'

// Sample 24 settings from the larger GTB parameter grid.
var GTB_LIMIT = 24;

var RUN_LEARNING_CURVES = true;
var FRACTIONS = [0.4, 0.6, 0.8, 1.0];

var FOLDS = [0, 1, 2, 3, 4];
var NAMES = ['Mustard', 'Paddy', 'Potato'];
var EXPORT_FOLDER = 'CESAR';


// ============================================================
// 2. ASSETS AND EMBEDDINGS
// ============================================================

var boundary = ee.FeatureCollection(
  'projects/cesar-509002/assets/Kaski'
);

function label(path, classID) {
  return ee.FeatureCollection(path).map(function(feature) {
    return feature.set({
      class_id: classID,
      class_name: NAMES[classID],
      point_id: ee.String(NAMES[classID])
        .cat('_')
        .cat(feature.id())
    });
  });
}

var labels = label(
  'projects/cesar-509002/assets/Mustard', 0
)
  .merge(label(
    'projects/cesar-509002/assets/Paddy', 1
  ))
  .merge(label(
    'projects/cesar-509002/assets/Potato', 2
  ));

var aoi = boundary.geometry();

print(
  'Labels before boundary filtering',
  labels.aggregate_histogram('class_name')
);

labels = labels.filterBounds(aoi);

print(
  'Labels inside Kaski',
  labels.aggregate_histogram('class_name')
);

Map.centerObject(boundary, 10);

Map.addLayer(
  boundary.style({
    color: 'ffffff',
    fillColor: '00000000'
  }),
  {},
  'Kaski'
);

Map.addLayer(
  labels,
  {color: 'ff9900'},
  'Crop labels'
);

var tiles = ee.ImageCollection(
  'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL'
)
  .filterBounds(aoi)
  .filterDate(
    YEAR + '-01-01',
    (YEAR + 1) + '-01-01'
  );

var embedding = tiles
  .mosaic()
  .select('A.*')
  .toFloat();

var bands = embedding.bandNames();

var samples = embedding.sampleRegions({
  collection: labels,
  properties: [
    'class_id',
    'class_name',
    'point_id'
  ],
  scale: SCALE,
  projection: ee.Projection(CRS).atScale(SCALE),
  geometries: true,
  tileScale: 4
}).filter(
  ee.Filter.notNull(bands)
);

print('Embedding tiles', tiles.size());

print(
  'Retained samples',
  samples.aggregate_histogram('class_name')
);


// ============================================================
// 3. FIXED SPATIAL FOLDS
// ============================================================

// All points in the same 3 km cell share a fold.
// Points across cell borders may still be close.
// Keep these folds fixed across all settings.

var spatial = samples.map(function(feature) {
  var xy = feature.geometry()
    .transform(CRS, 1)
    .coordinates();

  var x = ee.Number(xy.get(0))
    .divide(CELL_METERS)
    .floor();

  var y = ee.Number(xy.get(1))
    .divide(CELL_METERS)
    .floor();

  return feature.set({
    grid_id: x.format('%d')
      .cat('_')
      .cat(y.format('%d')),

    spatial_fold: x
      .add(y.multiply(3))
      .mod(5)
      .toInt()
  });
}).randomColumn(
  'learning_order',
  SEED,
  'uniform',
  ['point_id']
);

var diagnostics = ee.FeatureCollection(
  FOLDS.map(function(fold) {
    var train = spatial.filter(
      ee.Filter.neq('spatial_fold', fold)
    );

    var validation = spatial.filter(
      ee.Filter.eq('spatial_fold', fold)
    );

    return ee.Feature(null, {
      fold: fold,
      training_n: train.size(),
      validation_n: validation.size(),

      training_classes:
        train.aggregate_count_distinct('class_id'),

      training_counts:
        train.aggregate_histogram('class_name'),

      validation_counts:
        validation.aggregate_histogram('class_name')
    });
  })
);

print('Fold diagnostics', diagnostics);


// ============================================================
// 4. PARAMETER SEARCH
// ============================================================

function grid(type, family, values) {
  var rows = [{
    type: type,
    family: family
  }];

  Object.keys(values).forEach(function(key) {
    var next = [];

    rows.forEach(function(row) {
      values[key].forEach(function(value) {
        var result = {};

        Object.keys(row).forEach(function(property) {
          result[property] = row[property];
        });

        result[key] = value;
        next.push(result);
      });
    });

    rows = next;
  });

  return rows;
}

function subset(rows, limit, seed) {
  var shuffled = rows.slice();
  var state = seed;

  for (var i = shuffled.length - 1; i > 0; i--) {
    state = (
      state * 1664525 + 1013904223
    ) % 4294967296;

    var j = Math.floor(
      state / 4294967296 * (i + 1)
    );

    var temporary = shuffled[i];
    shuffled[i] = shuffled[j];
    shuffled[j] = temporary;
  }

  return shuffled.slice(
    0,
    Math.min(limit, shuffled.length)
  );
}

var configs = subset(
  grid('GTB', 'Gradient Tree Boost', {
    trees: [100, 200, 400],
    shrinkage: [0.005, 0.02, 0.05, 0.1],
    maxNodes: [4, 8, 16],
    samplingRate: [0.6, 0.8]
  }),
  GTB_LIMIT,
  SEED + 1
).concat(
  grid('CART', 'CART', {
    maxNodes: [4, 8, 16, 32, null],
    minLeafPopulation: [1, 2, 4, 8]
  })
);

configs.forEach(function(config, index) {
  config.name = config.type + '_' + (index + 1);
});

configs = configs.filter(function(config) {
  return RUN_TYPE === 'ALL' || config.type === RUN_TYPE;
});

function parameterJSON(config) {
  var parameters = {};

  Object.keys(config).forEach(function(key) {
    if (['name', 'type', 'family'].indexOf(key) < 0) {
      parameters[key] = config[key];
    }
  });

  return JSON.stringify(parameters);
}

print(
  'Configurations selected: 44 for both models',
  configs.length
);


// ============================================================
// 5. CLASSIFIERS
// ============================================================

function build(config) {
  if (config.type === 'GTB') {
    return ee.Classifier.smileGradientTreeBoost({
      numberOfTrees: config.trees,
      shrinkage: config.shrinkage,
      samplingRate: config.samplingRate,
      maxNodes: config.maxNodes,
      seed: SEED
    });
  }

  if (config.type === 'CART') {
    return ee.Classifier.smileCart({
      maxNodes: config.maxNodes,
      minLeafPopulation: config.minLeafPopulation
    });
  }

  throw new Error(
    'Unknown classifier type: ' + config.type
  );
}


// ============================================================
// 6. TRAINING-SIZE SUBSETS AND PREDICTIONS
// ============================================================

// Subsample only the training data.
// Validation points remain fixed.
//
// Within each crop, subsets use prefixes of a fixed random
// ordering. Smaller subsets are nested inside larger ones.
//
// Keep up to 3 points per crop as a floor.
// Plot actual training sizes, not just requested fractions.

function trainingSubset(collection, fraction) {
  if (fraction === 1) {
    return collection;
  }

  return ee.FeatureCollection(
    [0, 1, 2].map(function(classID) {
      var part = collection
        .filter(ee.Filter.eq('class_id', classID))
        .sort('learning_order');

      var n = part.size();

      var keep = n
        .multiply(fraction)
        .floor()
        .max(3)
        .min(n)
        .toInt();

      return part.limit(keep);
    })
  ).flatten();
}

function predict(config, fraction) {
  return ee.FeatureCollection(
    FOLDS.map(function(fold) {
      var train = trainingSubset(
        spatial.filter(
          ee.Filter.neq('spatial_fold', fold)
        ),
        fraction
      );

      var validation = spatial.filter(
        ee.Filter.eq('spatial_fold', fold)
      );

      var model = build(config).train({
        features: train,
        classProperty: 'class_id',
        inputProperties: bands
      });

      function compact(collection, role) {
        return collection
          .classify(model, 'prediction')
          .map(function(feature) {
            return ee.Feature(null, {
              truth: feature.get('class_id'),
              prediction: feature.get('prediction'),
              role: role,
              evaluation_fold: fold
            });
          });
      }

      // Same fitted model predicts both datasets.
      return compact(train, 'train')
        .merge(compact(validation, 'validation'));
    })
  ).flatten();
}


// ============================================================
// 7. METRICS
// ============================================================

function metrics(rows) {
  if (!rows.length) {
    throw new Error('No prediction rows.');
  }

  var matrix = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ];

  rows.forEach(function(row) {
    matrix[Number(row.truth)][Number(row.prediction)]++;
  });

  var actual = [0, 0, 0];
  var predicted = [0, 0, 0];
  var correct = 0;

  for (var i = 0; i < 3; i++) {
    correct += matrix[i][i];

    for (var j = 0; j < 3; j++) {
      actual[i] += matrix[i][j];
      predicted[j] += matrix[i][j];
    }
  }

  var macroF1 = 0;
  var balancedAccuracy = 0;

  var perClass = NAMES.map(function(name, classID) {
    var precision = predicted[classID]
      ? matrix[classID][classID] / predicted[classID]
      : 0;

    var recall = actual[classID]
      ? matrix[classID][classID] / actual[classID]
      : 0;

    var denominator =
      actual[classID] + predicted[classID];

    var f1 = denominator
      ? 2 * matrix[classID][classID] / denominator
      : 0;

    macroF1 += f1 / 3;
    balancedAccuracy += recall / 3;

    return {
      class_id: classID,
      class_name: name,
      support: actual[classID],
      precision: precision,
      recall: recall,
      f1: f1
    };
  });

  return {
    accuracy: correct / rows.length,
    macro_f1: macroF1,
    balanced_accuracy: balancedAccuracy,
    matrix: matrix,
    perClass: perClass
  };
}

function mean(values) {
  return values.reduce(function(sum, value) {
    return sum + value;
  }, 0) / values.length;
}

function sd(values) {
  var average = mean(values);

  return Math.sqrt(
    values.reduce(function(sum, value) {
      return sum + Math.pow(value - average, 2);
    }, 0) / (values.length - 1)
  );
}

function summarize(features, config, fraction, settingIndex) {
  var rows = features.map(function(feature) {
    return feature.properties;
  });

  var trainRows = rows.filter(function(row) {
    return row.role === 'train';
  });

  var validationRows = rows.filter(function(row) {
    return row.role === 'validation';
  });

  var trainScore = metrics(trainRows);
  var validationScore = metrics(validationRows);

  var foldRows = FOLDS.map(function(fold) {
    var train = trainRows.filter(function(row) {
      return Number(row.evaluation_fold) === fold;
    });

    var validation = validationRows.filter(function(row) {
      return Number(row.evaluation_fold) === fold;
    });

    var trainingMetrics = metrics(train);
    var validationMetrics = metrics(validation);

    return {
      model: config.name,
      family: config.family,
      fraction: fraction,
      fold: fold,

      training_n: train.length,
      validation_n: validation.length,

      train_accuracy: trainingMetrics.accuracy,
      validation_accuracy: validationMetrics.accuracy,

      accuracy_gap:
        trainingMetrics.accuracy -
        validationMetrics.accuracy,

      validation_mustard_n:
        validationMetrics.perClass[0].support,

      validation_paddy_n:
        validationMetrics.perClass[1].support,

      validation_potato_n:
        validationMetrics.perClass[2].support
    };
  });

  // Training metrics pool resubstitution predictions from
  // all five fitted models. A point can occur in up to four
  // training folds.
  //
  // Validation metrics contain one held-out prediction per point.
  // Repeated training predictions are not independent samples.

  var summary = {
    model: config.name,
    family: config.family,
    type: config.type,
    setting_index: settingIndex,
    parameters: parameterJSON(config),
    fraction: fraction,

    mean_training_n: mean(
      foldRows.map(function(row) {
        return row.training_n;
      })
    ),

    validation_n: validationRows.length,

    train_accuracy: trainScore.accuracy,
    validation_accuracy: validationScore.accuracy,

    train_macro_f1: trainScore.macro_f1,
    validation_macro_f1: validationScore.macro_f1,

    accuracy_gap:
      trainScore.accuracy - validationScore.accuracy,

    macro_f1_gap:
      trainScore.macro_f1 - validationScore.macro_f1,

    validation_fold_accuracy_sd: sd(
      foldRows.map(function(row) {
        return row.validation_accuracy;
      })
    )
  };

  return {
    config: config,
    row: summary,
    folds: foldRows,
    validation: validationScore
  };
}

function table(rows) {
  return ee.FeatureCollection(
    rows.map(function(row) {
      return ee.Feature(null, row);
    })
  );
}

function rank(results) {
  return results.slice().sort(function(a, b) {
    return (
      b.row[RANK_BY] - a.row[RANK_BY] ||
      b.row.validation_accuracy - a.row.validation_accuracy
    );
  });
}

function exportRows(rows, name) {
  if (rows.length) {
    Export.table.toDrive({
      collection: table(rows),
      description: name + '_' + YEAR,
      folder: EXPORT_FOLDER,
      fileFormat: 'CSV'
    });
  }
}


// ============================================================
// 8. TRAINING / VALIDATION PLOTS
// ============================================================

function diagnosticPanel(family, familyResults, best) {
  var learningRows = [];
  var message = 'Learning curves are pending.';

  var plots = ui.Panel();

  var selector = ui.Select({
    items: ['Accuracy', 'Macro-F1'],
    value: 'Accuracy'
  });

  var panel = ui.Panel([
    ui.Label(family, {
      fontWeight: 'bold'
    }),
    selector,
    plots
  ]);

  function draw() {
    var metric = selector.getValue() === 'Accuracy'
      ? 'accuracy'
      : 'macro_f1';

    var series = [
      'train_' + metric,
      'validation_' + metric
    ];

    plots.clear();

    plots.add(
      ui.Label(
        'Best tested setting: ' +
        best.config.name + ' ' +
        parameterJSON(best.config)
      )
    );

    // Settings vary multiple parameters.
    // These bars compare configurations, not training epochs.
    plots.add(
      ui.Chart.feature.byFeature(
        table(
          familyResults.map(function(result) {
            return result.row;
          })
        ),
        'model',
        series
      )
        .setChartType('ColumnChart')
        .setOptions({
          title: family +
            ': training vs held-out validation by setting',

          colors: ['3366cc', 'dc3912'],
          height: 320,

          vAxis: {
            title: selector.getValue(),
            viewWindow: {
              min: 0,
              max: 1
            }
          },

          hAxis: {
            title: 'Setting ID: see parameter table',
            slantedText: true,
            slantedTextAngle: 60
          }
        })
    );

    if (learningRows.length) {
      plots.add(
        ui.Chart.feature.byFeature(
          table(learningRows).sort('mean_training_n'),
          'mean_training_n',
          series
        )
          .setChartType('LineChart')
          .setOptions({
            title: family +
              ': training-size learning curve',

            colors: ['3366cc', 'dc3912'],
            pointSize: 5,
            lineWidth: 2,
            height: 320,

            hAxis: {
              title: 'Mean training points per fold'
            },

            vAxis: {
              title: selector.getValue(),
              viewWindow: {
                min: 0,
                max: 1
              }
            }
          })
      );
    }

    plots.add(ui.Label(message));
  }

  selector.onChange(draw);

  draw();
  print(panel);

  return function(rows, status) {
    learningRows = rows;
    message = status;
    draw();
  };
}


// ============================================================
// 9. RUN PARAMETER SETTINGS SEQUENTIALLY
// ============================================================

function evaluate(config, fraction, index, callback) {
  predict(config, fraction).evaluate(function(data, error) {
    if (error) {
      callback(null, String(error));
      return;
    }

    var result;

    try {
      result = summarize(
        data.features,
        config,
        fraction,
        index
      );
    } catch (exception) {
      callback(null, String(exception));
      return;
    }

    callback(result, null);
  });
}

function startSearch() {
  var results = [];
  var failures = [];

  function next(index) {
    if (index === configs.length) {
      finishTuning(results, failures);
      return;
    }

    var config = configs[index];

    print(
      'Training + validation: ' +
      (index + 1) + '/' + configs.length,
      config
    );

    evaluate(config, 1, index, function(result, error) {
      if (error) {
        print('FAILED ' + config.name, error);

        failures.push({
          model: config.name,
          reason: error
        });
      } else {
        results.push(result);

        print(
          config.name + ' scores: 0 to 1',
          result.row
        );
      }

      next(index + 1);
    });
  }

  next(0);
}


// ============================================================
// 10. DISPLAY TUNING RESULTS
// ============================================================

function finishTuning(results, failures) {
  if (!results.length) {
    print('No models completed.', failures);
    return;
  }

  var ordered = rank(results);
  var winners = [];
  var seen = {};

  ordered.forEach(function(result) {
    var family = result.config.family;

    if (!seen[family]) {
      seen[family] = true;
      winners.push(result);
    }
  });

  print(
    'ALL SETTINGS: training and spatial validation scores',
    table(
      ordered.map(function(result) {
        return result.row;
      })
    )
  );

  print(
    'BEST TESTED SETTING PER FAMILY',
    table(
      winners.map(function(result) {
        return result.row;
      })
    )
  );

  print(
    'Best held-out confusion matrix: Mustard, Paddy, Potato',
    ee.Array(ordered[0].validation.matrix)
  );

  print(
    'Best held-out per-class metrics',
    table(ordered[0].validation.perClass)
  );

  exportRows(
    results.map(function(result) {
      return result.row;
    }),
    'CESAR_GTB_CART_train_validation_settings'
  );

  exportRows(
    winners.map(function(result) {
      return result.row;
    }),
    'CESAR_GTB_CART_train_validation_family_best'
  );

  var foldRows = [];

  results.forEach(function(result) {
    foldRows = foldRows.concat(result.folds);
  });

  exportRows(
    foldRows,
    'CESAR_GTB_CART_train_validation_folds'
  );

  if (failures.length) {
    print('FAILED / SKIPPED SETTINGS', failures);

    exportRows(
      failures,
      'CESAR_GTB_CART_failed_settings'
    );
  }

  print(
    ui.Chart.feature.byFeature(
      table(
        winners.map(function(result) {
          return result.row;
        })
      ),
      'family',
      ['train_accuracy', 'validation_accuracy']
    )
      .setChartType('ColumnChart')
      .setOptions({
        title: 'Best settings: training vs spatial validation',

        colors: ['3366cc', 'dc3912'],
        height: 400,

        vAxis: {
          title: 'Accuracy',
          viewWindow: {
            min: 0,
            max: 1
          }
        },

        hAxis: {
          slantedText: true,
          slantedTextAngle: 40
        }
      })
  );

  var updaters = winners.map(function(best) {
    var familyResults = results.filter(function(result) {
      return result.config.family === best.config.family;
    });

    return diagnosticPanel(
      best.config.family,
      familyResults,
      best
    );
  });

  if (!RUN_LEARNING_CURVES) {
    updaters.forEach(function(update) {
      update([], 'Learning curves disabled.');
    });

    return;
  }

  runLearning(winners, updaters);
}


// ============================================================
// 11. LEARNING CURVES FOR EACH FAMILY'S BEST SETTING
// ============================================================

// Hyperparameters remain fixed as training size increases.
// Validation folds remain fixed.
// The 100% result is reused from the parameter search.

function runLearning(winners, updaters) {
  var allRows = [];
  var allFolds = [];
  var learningFailures = [];

  function familyNext(index) {
    if (index === winners.length) {
      exportRows(
        allRows,
        'CESAR_GTB_CART_training_size_learning_curves'
      );

      exportRows(
        allFolds,
        'CESAR_GTB_CART_learning_curve_folds'
      );

      exportRows(
        learningFailures,
        'CESAR_GTB_CART_learning_curve_failures'
      );

      print(
        'Finished. Each model panel has an ' +
        'Accuracy / Macro-F1 selector.'
      );

      print(
        'A training-validation gap suggests possible overfitting. ' +
        'A small gap does not prove good generalization.'
      );

      return;
    }

    var best = winners[index];
    var rows = [];

    function fractionNext(fractionIndex) {
      if (fractionIndex === FRACTIONS.length) {
        updaters[index](
          rows,
          'Learning curve complete. Missing sizes, if any, ' +
          'are listed in Console.'
        );

        familyNext(index + 1);
        return;
      }

      var fraction = FRACTIONS[fractionIndex];

      if (fraction === 1) {
        rows.push(best.row);
        allRows.push(best.row);
        allFolds = allFolds.concat(best.folds);

        fractionNext(fractionIndex + 1);
        return;
      }

      print(
        'Learning curve: ' + best.config.family +
        ', requested training fraction ' + fraction
      );

      evaluate(
        best.config,
        fraction,
        best.row.setting_index,
        function(result, error) {
          if (error) {
            print(
              'SKIPPED learning size',
              best.config.name,
              fraction,
              error
            );

            learningFailures.push({
              model: best.config.name,
              fraction: fraction,
              reason: error
            });
          } else {
            rows.push(result.row);
            allRows.push(result.row);
            allFolds = allFolds.concat(result.folds);
          }

          updaters[index](
            rows,
            'Learning curves are running.'
          );

          fractionNext(fractionIndex + 1);
        }
      );
    }

    fractionNext(0);
  }

  familyNext(0);
}


// ============================================================
// 12. PREFLIGHT AND START
// ============================================================

if (
  [
    'validation_macro_f1',
    'validation_accuracy'
  ].indexOf(RANK_BY) < 0
) {
  throw new Error('Invalid RANK_BY setting.');
}

diagnostics.evaluate(function(data, error) {
  if (error) {
    print('INPUT CHECK FAILED', error);
    return;
  }

  var valid = true;

  data.features.forEach(function(feature) {
    var properties = feature.properties;

    if (
      properties.training_classes !== 3 ||
      properties.validation_n < 1
    ) {
      valid = false;
    }
  });

  if (!valid || !configs.length) {
    print(
      'STOP: Need three crop classes in every training fold, ' +
      'nonempty validation folds, and selected settings.'
    );

    return;
  }

  // Reuse the small sampled feature table so every model
  // does not need to resample the satellite imagery.
  spatial.evaluate(function(points, samplingError) {
    if (samplingError) {
      print('SAMPLE TABLE FAILED', samplingError);
      return;
    }

    spatial = ee.FeatureCollection(points);

    print(
      'Starting GTB and CART diagnostics. ' +
      'Blue = training; red = spatial validation.'
    );

    startSearch();
  });
});
