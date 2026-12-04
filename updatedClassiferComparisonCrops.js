// ============================================================
// USES the new set of crop type data points (hand labeled)
// Uses 5 fold validation, and ensures crops within a 
// 3km square are not in the same fold
// This one has a pretty high accuracy
// CROP CLASSIFIER COMPARISON: MUSTARD vs PADDY vs POTATO
// RF, GTB, CART, KNN, SVM (each across several parameters),
// then the best setting of each is compared.
// Spatial 5-fold CV. No imports needed.
//
// Each model is run as its own small request, so the whole
// thing doesn't hit the "User memory limit exceeded" error.
// Results appear in the Console as they finish; the charts
// appear at the end.
// ============================================================

// ---------- ASSETS ----------
var P = 'projects/cesar-509002/assets/';
var aoi = ee.FeatureCollection(P + 'Kaski').geometry();   // or 'Kaski_Admin'

var mustard = ee.FeatureCollection(P + 'Mustard_Augmented_Points')
  .map(function(f) { return ee.Feature(f.geometry(), {class_id: 0, 'class': 'mustard'}); });
var paddy = ee.FeatureCollection(P + 'Paddy_Augmented_Points')
  .map(function(f) { return ee.Feature(f.geometry(), {class_id: 1, 'class': 'paddy'}); });
var potato = ee.FeatureCollection(P + 'Potato_Augmented_Points')
  .map(function(f) { return ee.Feature(f.geometry(), {class_id: 2, 'class': 'potato'}); });

var classOrder = [0, 1, 2];   // 0 mustard, 1 paddy, 2 potato
var embeddingYear = 2024;

// ---------- SAMPLES ----------
var labeled = mustard.merge(paddy).merge(potato).filterBounds(aoi);

var embeddingImage = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
  .filterDate(embeddingYear + '-01-01', (embeddingYear + 1) + '-01-01')
  .filterBounds(aoi)
  .mosaic()
  .select('A.*');

var featureBands = embeddingImage.bandNames();

var samples = embeddingImage.sampleRegions({
  collection: labeled,
  properties: ['class', 'class_id'],
  scale: 10,
  geometries: true,
  tileScale: 4
});

// Spatial folds (3 km grid cells -> 5 folds)
var cellSize = 0.03;
var spatialSamples = samples.map(function(feature) {
  var coords = feature.geometry().coordinates();
  var gridX = ee.Number(coords.get(0)).divide(cellSize).floor();
  var gridY = ee.Number(coords.get(1)).divide(cellSize).floor();
  return feature.set({
    spatial_fold: gridX.add(gridY.multiply(3)).mod(5).int()
  });
});

print('Samples per class:', spatialSamples.aggregate_histogram('class'));
print('Points per spatial fold:', spatialSamples.aggregate_histogram('spatial_fold'));

// ---------- CLASSIFIERS ----------
function buildClassifier(c) {
  if (c.type === 'RF') {
    return ee.Classifier.smileRandomForest({numberOfTrees: c.trees, seed: 42});
  } else if (c.type === 'GTB') {
    return ee.Classifier.smileGradientTreeBoost({numberOfTrees: c.trees, seed: 42});
  } else if (c.type === 'CART') {
    return ee.Classifier.smileCart({maxNodes: c.maxNodes});
  } else if (c.type === 'KNN') {
    return ee.Classifier.smileKNN({k: c.k});
  } else if (c.type === 'SVM') {
    return ee.Classifier.libsvm({kernelType: 'RBF', cost: c.cost, gamma: c.gamma});
  }
}

// ---------- SPATIAL CV FOR ONE MODEL ----------
function evaluateModel(config) {
  var foldPredictions = [0, 1, 2, 3, 4].map(function(fold) {
    var train = spatialSamples.filter(ee.Filter.neq('spatial_fold', fold));
    var test = spatialSamples.filter(ee.Filter.eq('spatial_fold', fold));
    var trained = buildClassifier(config).train({
      features: train,
      classProperty: 'class_id',
      inputProperties: featureBands
    });
    return test.classify(trained);
  });

  var all = ee.FeatureCollection(foldPredictions).flatten();
  var matrix = all.errorMatrix('class_id', 'classification', classOrder);

  var foldAcc = foldPredictions.map(function(fc) {
    return fc.errorMatrix('class_id', 'classification', classOrder).accuracy();
  });

  return ee.Dictionary({
    accuracy: matrix.accuracy(),
    kappa: matrix.kappa(),
    folds: ee.List(foldAcc)
  });
}

// ---------- ALL MODELS AND SETTINGS ----------
var modelConfigs = [];

[10, 50, 100, 200].forEach(function(n) {
  modelConfigs.push({name: 'RF ' + n, family: 'Random Forest', type: 'RF', trees: n});
});
[25, 50, 100].forEach(function(n) {
  modelConfigs.push({name: 'GTB ' + n, family: 'Gradient Tree Boost', type: 'GTB', trees: n});
});
[5, 10, 25, 50].forEach(function(n) {
  modelConfigs.push({name: 'CART maxNodes=' + n, family: 'CART', type: 'CART', maxNodes: n});
});
[1, 5, 15, 25].forEach(function(k) {
  modelConfigs.push({name: 'KNN k=' + k, family: 'KNN', type: 'KNN', k: k});
});
[1, 10, 100].forEach(function(c) {
  [0.1, 1].forEach(function(g) {
    modelConfigs.push({name: 'SVM c=' + c + ' g=' + g, family: 'SVM RBF',
                       type: 'SVM', cost: c, gamma: g});
  });
});

var total = modelConfigs.length;
print('Models to test:', total, '(results appear below as each finishes)');

// ---------- RUN EACH MODEL AS ITS OWN REQUEST ----------
var results = [];     // filled in by the callbacks
var finished = 0;

modelConfigs.forEach(function(config, i) {
  evaluateModel(config).evaluate(function(res, err) {
    if (err || !res) {
      print('FAILED: ' + config.name, err);
      results[i] = null;
    } else {
      results[i] = {
        name: config.name,
        family: config.family,
        config: config,
        accuracy: res.accuracy,
        kappa: res.kappa,
        folds: res.folds
      };
      print(config.name + ': accuracy ' + res.accuracy.toFixed(3) +
            ', kappa ' + res.kappa.toFixed(3));
    }
    finished++;
    if (finished === total) { showSummary(); }
  });
});

// ---------- CHARTS (built in the browser once all models are done) ----------
function showSummary() {
  var ok = results.filter(function(r) { return r !== null; });

  // Per-family charts (settings in sweep order)
  var families = [];
  ok.forEach(function(r) {
    if (families.indexOf(r.family) === -1) { families.push(r.family); }
  });

  families.forEach(function(fam) {
    var rows = [['Model', 'Accuracy', 'Kappa']];
    ok.filter(function(r) { return r.family === fam; }).forEach(function(r) {
      rows.push([r.name, r.accuracy, r.kappa]);
    });
    if (rows.length < 3) { return; }
    print(ui.Chart(rows, 'ColumnChart', {
      title: fam + ': accuracy and kappa by setting',
      vAxis: {viewWindow: {min: 0, max: 1}},
      hAxis: {slantedText: true},
      height: 350
    }));
  });

  // Best setting from each family
  var best = families.map(function(fam) {
    var fr = ok.filter(function(r) { return r.family === fam; });
    fr.sort(function(a, b) { return b.accuracy - a.accuracy; });
    return fr[0];
  });
  best.sort(function(a, b) { return b.accuracy - a.accuracy; });

  var tableRows = [['Rank', 'Best setting', 'Classifier', 'Accuracy', 'Kappa']];
  best.forEach(function(r, i) {
    tableRows.push([i + 1, r.name, r.family,
                    Math.round(r.accuracy * 1000) / 1000,
                    Math.round(r.kappa * 1000) / 1000]);
  });
  print('BEST SETTING OF EACH CLASSIFIER:');
  print(ui.Chart(tableRows, 'Table', {}));

  var bestRows = [['Model', 'Accuracy', 'Kappa']];
  best.forEach(function(r) { bestRows.push([r.name, r.accuracy, r.kappa]); });
  print(ui.Chart(bestRows, 'ColumnChart', {
    title: 'Best setting from each classifier (spatial CV)',
    vAxis: {viewWindow: {min: 0, max: 1}},
    hAxis: {slantedText: true},
    height: 400
  }));

  var foldRows = [['Model', 'Fold 0', 'Fold 1', 'Fold 2', 'Fold 3', 'Fold 4']];
  best.forEach(function(r) { foldRows.push([r.name].concat(r.folds)); });
  print(ui.Chart(foldRows, 'ColumnChart', {
    title: 'Best settings: accuracy by held-out fold',
    vAxis: {viewWindow: {min: 0, max: 1}},
    hAxis: {slantedText: true},
    height: 400
  }));

  // Confusion matrix for the overall winner
  var winner = best[0];
  print('OVERALL BEST: ' + winner.name);

  var predictions = ee.FeatureCollection([0, 1, 2, 3, 4].map(function(fold) {
    var train = spatialSamples.filter(ee.Filter.neq('spatial_fold', fold));
    var test = spatialSamples.filter(ee.Filter.eq('spatial_fold', fold));
    return test.classify(buildClassifier(winner.config).train({
      features: train,
      classProperty: 'class_id',
      inputProperties: featureBands
    }));
  })).flatten();
  
  var withCell = spatialSamples.map(function(f) {
  var c = f.geometry().coordinates();
  var gx = ee.Number(c.get(0)).divide(cellSize).floor().int();
  var gy = ee.Number(c.get(1)).divide(cellSize).floor().int();
  return f.set('cell', ee.String(gx).cat('_').cat(ee.String(gy)));
  });

print('Occupied cells:', withCell.aggregate_count_distinct('cell'));
print('Points per cell:', withCell.aggregate_histogram('cell'));

  var matrix = predictions.errorMatrix('class_id', 'classification', classOrder);
  print('Confusion matrix (rows = true, cols = predicted; mustard, paddy, potato):', matrix);
  print('Recall per class (mustard, paddy, potato):', matrix.producersAccuracy());
  print('Precision per class (mustard, paddy, potato):', matrix.consumersAccuracy());
}
