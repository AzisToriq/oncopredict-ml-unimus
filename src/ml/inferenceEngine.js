/**
 * Pure JavaScript Machine Learning Inference Engine
 * Menjalankan 4 model terlatih asli hasil Scikit-learn GridSearchCV secara native di browser:
 *   1. Support Vector Machine (RBF) — Model Final (StandardScaler + 60 Support Vectors + Platt Scaling)
 *   2. Logistic Regression — Runner-Up (StandardScaler + L2 Coefficients + Sigmoid)
 *   3. Gradient Boosting — 120 Decision Trees (max_depth=2)
 *   4. Random Forest — 150 Decision Trees (IEEE-754 float32 parity via Math.fround)
 *
 * Pengembang: Azis Toriq Maulana (NIM: C2C023180) — S1 Informatika UNIMUS
 */

import mlModels from '../data/mlModels.json';

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

/**
 * 1. Support Vector Machine (RBF) — Model Final
 */
export function predictSVM(featureVector) {
  const { mean, scale, sv, dual_coef, intercept, gamma, probA, probB } = mlModels.svm;
  const n = mean.length;
  const z = new Array(n);
  for (let j = 0; j < n; j++) {
    z[j] = (Number(featureVector[j]) - mean[j]) / scale[j];
  }

  let dec = intercept;
  for (let i = 0; i < sv.length; i++) {
    const row = sv[i];
    let sqDist = 0;
    for (let j = 0; j < n; j++) {
      const diff = z[j] - row[j];
      sqDist += diff * diff;
    }
    dec += dual_coef[i] * Math.exp(-gamma * sqDist);
  }

  // Analytical Platt scaling aligned with LibSVM binary ordering
  const exponent = probA * dec - probB;
  const probMalignant = exponent >= 0
    ? Math.exp(-exponent) / (1 + Math.exp(-exponent))
    : 1 / (1 + Math.exp(exponent));

  return {
    decisionValue: dec,
    probabilityMalignant: Math.min(Math.max(probMalignant, 0), 1),
    probabilityBenign: Math.min(Math.max(1 - probMalignant, 0), 1),
  };
}

/**
 * 2. Logistic Regression (L2, C=0.25, balanced)
 */
export function predictLR(featureVector) {
  const { mean, scale, coef, intercept } = mlModels.lr;
  let linear = intercept;
  for (let j = 0; j < mean.length; j++) {
    const zj = (Number(featureVector[j]) - mean[j]) / scale[j];
    linear += coef[j] * zj;
  }
  const p = sigmoid(linear);
  return {
    probabilityMalignant: p,
    probabilityBenign: 1 - p,
  };
}

/**
 * 3. Gradient Boosting (120 trees, lr=0.1, max_depth=2)
 */
export function predictGB(featureVector) {
  const { init_raw, learning_rate, trees } = mlModels.gb;
  const x32 = featureVector.map((v) => Math.fround(Number(v)));
  let raw = init_raw;
  for (let t = 0; t < trees.length; t++) {
    const { f, t: thr, l, r, v } = trees[t];
    let node = 0;
    while (l[node] !== -1) {
      node = x32[f[node]] <= thr[node] ? l[node] : r[node];
    }
    raw += learning_rate * v[node];
  }
  const p = sigmoid(raw);
  return {
    probabilityMalignant: p,
    probabilityBenign: 1 - p,
  };
}

/**
 * 4. Random Forest (150 trees, balanced)
 */
export function predictRF(featureVector) {
  const { trees } = mlModels.rf;
  const x32 = featureVector.map((v) => Math.fround(Number(v)));
  let sumProb = 0;
  for (let t = 0; t < trees.length; t++) {
    const { f, t: thr, l, r, p } = trees[t];
    let node = 0;
    while (l[node] !== -1) {
      node = x32[f[node]] <= thr[node] ? l[node] : r[node];
    }
    sumProb += p[node];
  }
  const prob = sumProb / trees.length;
  return {
    probabilityMalignant: prob,
    probabilityBenign: 1 - prob,
  };
}

export function getRiskCategory(probMalignant, threshold = 0.5) {
  if (probMalignant >= 0.75) {
    return 'Risiko Tinggi Keganasan (Prioritas Konfirmasi Patologi)';
  }
  if (probMalignant >= threshold) {
    return 'Indikasi Malignant — Perlu Konfirmasi Histopatologi Lanjut';
  }
  if (probMalignant >= 0.25) {
    return 'Zona Perbatasan (Borderline) — Disarankan Observasi Klinis';
  }
  return 'Risiko Rendah (Cenderung Jinak / Benign)';
}

/**
 * Inferensi serentak pada keempat model ter-tuning (4-Model Live Arena)
 */
export function predictAllModels(featureVector, threshold = 0.5) {
  const svm = predictSVM(featureVector);
  const lr = predictLR(featureVector);
  const gb = predictGB(featureVector);
  const rf = predictRF(featureVector);

  const items = [
    {
      model: 'Support Vector Machine (RBF)',
      shortName: 'SVM (RBF)',
      isFinal: true,
      cvF1: 0.9730,
      probMalignant: svm.probabilityMalignant,
      probBenign: svm.probabilityBenign,
      predictedClass: svm.probabilityMalignant >= threshold ? 1 : 0,
      predictedLabel: svm.probabilityMalignant >= threshold ? 'Malignant' : 'Benign',
      riskCategory: getRiskCategory(svm.probabilityMalignant, threshold),
    },
    {
      model: 'Logistic Regression',
      shortName: 'Logistic Reg.',
      isFinal: false,
      cvF1: 0.9706,
      probMalignant: lr.probabilityMalignant,
      probBenign: lr.probabilityBenign,
      predictedClass: lr.probabilityMalignant >= threshold ? 1 : 0,
      predictedLabel: lr.probabilityMalignant >= threshold ? 'Malignant' : 'Benign',
      riskCategory: getRiskCategory(lr.probabilityMalignant, threshold),
    },
    {
      model: 'Gradient Boosting',
      shortName: 'Grad. Boosting',
      isFinal: false,
      cvF1: 0.9579,
      probMalignant: gb.probabilityMalignant,
      probBenign: gb.probabilityBenign,
      predictedClass: gb.probabilityMalignant >= threshold ? 1 : 0,
      predictedLabel: gb.probabilityMalignant >= threshold ? 'Malignant' : 'Benign',
      riskCategory: getRiskCategory(gb.probabilityMalignant, threshold),
    },
    {
      model: 'Random Forest',
      shortName: 'Random Forest',
      isFinal: false,
      cvF1: 0.9540,
      probMalignant: rf.probabilityMalignant,
      probBenign: rf.probabilityBenign,
      predictedClass: rf.probabilityMalignant >= threshold ? 1 : 0,
      predictedLabel: rf.probabilityMalignant >= threshold ? 'Malignant' : 'Benign',
      riskCategory: getRiskCategory(rf.probabilityMalignant, threshold),
    },
  ];

  return items;
}

/**
 * Hitung Confusion Matrix & Metrik Klasifikasi secara real-time pada threshold τ
 */
export function computeMetricsAtThreshold(yTrue, yProbs, threshold) {
  let tn = 0, fp = 0, fn = 0, tp = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const actual = yTrue[i];
    const pred = yProbs[i] >= threshold ? 1 : 0;
    if (actual === 0 && pred === 0) tn++;
    else if (actual === 0 && pred === 1) fp++;
    else if (actual === 1 && pred === 0) fn++;
    else tp++;
  }
  const total = tn + fp + fn + tp || 1;
  const accuracy = (tp + tn) / total;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const fpr = 1 - specificity;

  return { tn, fp, fn, tp, total, accuracy, precision, recall, specificity, f1, fpr };
}

/**
 * Bangun titik kurva ROC + hitung AUC (Trapezoidal rule)
 */
export function computeRocCurve(yTrue, yProbs) {
  const pairs = yTrue.map((y, idx) => ({ y, p: yProbs[idx] })).sort((a, b) => b.p - a.p);
  const totalPos = yTrue.filter((v) => v === 1).length || 1;
  const totalNeg = yTrue.filter((v) => v === 0).length || 1;

  const points = [{ fpr: 0, tpr: 0 }];
  let tp = 0;
  let fp = 0;
  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].y === 1) tp++;
    else fp++;
    if (i === pairs.length - 1 || pairs[i].p !== pairs[i + 1].p) {
      points.push({
        fpr: Number((fp / totalNeg).toFixed(4)),
        tpr: Number((tp / totalPos).toFixed(4)),
      });
    }
  }
  if (points[points.length - 1].fpr !== 1 || points[points.length - 1].tpr !== 1) {
    points.push({ fpr: 1, tpr: 1 });
  }

  let auc = 0;
  for (let i = 1; i < points.length; i++) {
    auc += (points[i].fpr - points[i - 1].fpr) * (points[i].tpr + points[i - 1].tpr) * 0.5;
  }
  return { points, auc };
}

/**
 * Parser CSV ringan untuk Batch Prediction di browser
 */
export function parseCsvText(csvText, requiredFeatureCols) {
  const lines = csvText
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .filter((line) => line.trim().length > 0);

  if (lines.length < 2) {
    return { error: 'File CSV minimal harus memiliki 1 baris header dan 1 baris data.' };
  }

  const headers = lines[0].split(',').map((h) => h.trim().replace(/^"|"$/g, ''));
  const colIndices = {};
  for (const col of requiredFeatureCols) {
    const idx = headers.indexOf(col);
    if (idx === -1) {
      return { error: `Kolom wajib tidak ditemukan pada CSV: "${col}". Pastikan header memakai 30 nama fitur WDBC.` };
    }
    colIndices[col] = idx;
  }

  const rows = [];
  for (let r = 1; r < lines.length; r++) {
    const parts = lines[r].split(',').map((v) => v.trim().replace(/^"|"$/g, ''));
    if (parts.length < headers.length) continue;
    const vec = requiredFeatureCols.map((c) => {
      const val = parseFloat(parts[colIndices[c]]);
      return Number.isFinite(val) ? val : 0;
    });
    rows.push(vec);
  }

  if (rows.length === 0) {
    return { error: 'Tidak ada baris numerik valid yang dapat dibaca dari CSV.' };
  }
  return { rows, error: null };
}
