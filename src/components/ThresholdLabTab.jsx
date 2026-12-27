import React, { useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ComposedChart,
  Line,
  Scatter,
} from 'recharts';
import { computeMetricsAtThreshold, computeRocCurve } from '../ml/inferenceEngine';

export default function ThresholdLabTab({ appData }) {
  const { tuning_summary, ablation_table, test_bundle } = appData;
  const modelNames = Object.keys(test_bundle.probs);

  const [subTab, setSubTab] = useState('threshold');
  const [selectedModel, setSelectedModel] = useState(modelNames[0]);
  const [threshold, setThreshold] = useState(0.5);

  const yTrue = test_bundle.y;
  const yProbs = test_bundle.probs[selectedModel];

  const liveMetrics = useMemo(
    () => computeMetricsAtThreshold(yTrue, yProbs, threshold),
    [yTrue, yProbs, threshold]
  );

  const rocInfo = useMemo(() => computeRocCurve(yTrue, yProbs), [yTrue, yProbs]);

  const activePoint = [{ fpr: Number(liveMetrics.fpr.toFixed(4)), activeTpr: Number(liveMetrics.recall.toFixed(4)) }];

  // Reshape ablation data for grouped bar chart
  const ablationChart = useMemo(() => {
    const map = {};
    for (const row of ablation_table) {
      if (!map[row.Model]) map[row.Model] = { Model: row.Model.replace('Support Vector Machine (RBF)', 'SVM (RBF)') };
      map[row.Model][row.Representasi] = row.CV_F1_Mean;
    }
    return Object.values(map);
  }, [ablation_table]);

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-extrabold text-slate-900">
          Model Benchmark &amp; Interactive Decision Threshold Lab
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          Eksplorasi perbandingan 4 model hasil 10-Fold Stratified CV &amp; GridSearchCV serta simulasi langsung
          pengaruh <em>decision threshold</em> (&tau;) terhadap <strong>False Negative</strong> pada 114 sampel Independent Test Set.
        </p>
      </div>

      <div className="flex flex-wrap gap-2 border-b border-slate-200 pb-3">
        {[
          { id: 'threshold', label: 'Live Decision Threshold Lab (Test Set)' },
          { id: 'benchmark', label: 'Perbandingan 4 Model (CV & Tuning)' },
          { id: 'ablation', label: 'Uji Ablasi Feature Selection / PCA' },
        ].map((t) => (
          <button
            key={t.id}
            onClick={() => setSubTab(t.id)}
            className={`px-4 py-2 rounded-xl text-sm font-semibold transition ${
              subTab === t.id
                ? 'bg-blue-600 text-white shadow-sm'
                : 'bg-white text-slate-700 border border-slate-200 hover:bg-slate-100'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {subTab === 'threshold' && (
        <div className="space-y-5">
          {/* Controls */}
          <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm grid md:grid-cols-2 gap-5 items-center">
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1.5">
                Pilih Model Ter-Tuning (Evaluasi pada 114 Sampel Independent Test Set):
              </label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm font-medium bg-white"
              >
                {modelNames.map((m) => (
                  <option key={m} value={m}>
                    {m} {m === 'Support Vector Machine (RBF)' ? '(Model Final)' : ''}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1.5">
                <span>Decision Threshold P(Malignant) &ge; &tau;</span>
                <span className="text-blue-700 font-bold text-sm">&tau; = {threshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min="0.05"
                max="0.95"
                step="0.01"
                value={threshold}
                onChange={(e) => setThreshold(parseFloat(e.target.value))}
                className="w-full"
              />
              <div className="flex justify-between text-[11px] text-slate-400 mt-1">
                <span>0.05 (Sangat Sensitif)</span>
                <span>0.50 (Default)</span>
                <span>0.95 (Sangat Konservatif)</span>
              </div>
            </div>
          </div>

          {/* Live Metrics */}
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
            <div className="bg-white rounded-xl p-4 border border-slate-200 text-center">
              <div className="text-xs text-slate-500 font-medium">Accuracy</div>
              <div className="text-2xl font-extrabold text-slate-900 mt-1">{(liveMetrics.accuracy * 100).toFixed(2)}%</div>
            </div>
            <div className="bg-white rounded-xl p-4 border border-slate-200 text-center">
              <div className="text-xs text-slate-500 font-medium">Recall (Malig.)</div>
              <div className="text-2xl font-extrabold text-rose-700 mt-1">{(liveMetrics.recall * 100).toFixed(2)}%</div>
              <div className="text-[11px] font-semibold text-rose-600">FN = {liveMetrics.fn}</div>
            </div>
            <div className="bg-white rounded-xl p-4 border border-slate-200 text-center">
              <div className="text-xs text-slate-500 font-medium">Precision</div>
              <div className="text-2xl font-extrabold text-blue-700 mt-1">{(liveMetrics.precision * 100).toFixed(2)}%</div>
              <div className="text-[11px] font-semibold text-blue-600">FP = {liveMetrics.fp}</div>
            </div>
            <div className="bg-white rounded-xl p-4 border border-slate-200 text-center">
              <div className="text-xs text-slate-500 font-medium">Specificity</div>
              <div className="text-2xl font-extrabold text-slate-800 mt-1">{(liveMetrics.specificity * 100).toFixed(2)}%</div>
            </div>
            <div className="bg-white rounded-xl p-4 border border-slate-200 text-center col-span-2 sm:col-span-1">
              <div className="text-xs text-slate-500 font-medium">F1-Score</div>
              <div className="text-2xl font-extrabold text-emerald-700 mt-1">{liveMetrics.f1.toFixed(4)}</div>
            </div>
          </div>

          <div
            className={`rounded-xl p-3.5 text-sm border ${
              liveMetrics.fn === 0
                ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
                : 'bg-blue-50 border-blue-200 text-blue-900'
            }`}
          >
            {liveMetrics.fn === 0 ? (
              <span>
                <strong>0 False Negative!</strong> Pada threshold &tau; = {threshold.toFixed(2)}, 100% (42/42)
                kasus kanker ganas berhasil terdeteksi dengan {liveMetrics.fp} False Positive.
              </span>
            ) : (
              <span>
                Pada &tau; = {threshold.toFixed(2)} terdapat <strong>{liveMetrics.fn} False Negative</strong> dan{' '}
                <strong>{liveMetrics.fp} False Positive</strong>. Geser slider ke kisaran <strong>0.10–0.20</strong>{' '}
                untuk mendemonstrasikan bagaimana penurunan threshold menekan False Negative hingga 0.
              </span>
            )}
          </div>

          {/* Live Confusion Matrix + Live ROC Curve */}
          <div className="grid lg:grid-cols-2 gap-5">
            <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
              <h3 className="font-bold text-slate-900 mb-4">
                Live Confusion Matrix (&tau; = {threshold.toFixed(2)}, n = 114)
              </h3>
              <div className="grid grid-cols-3 gap-2 text-center items-center">
                <div />
                <div className="text-xs font-bold text-slate-500 uppercase">Pred: Benign (0)</div>
                <div className="text-xs font-bold text-slate-500 uppercase">Pred: Malignant (1)</div>

                <div className="text-xs font-bold text-slate-500 uppercase text-right pr-2">Aktual: Benign (0)</div>
                <div className="rounded-xl bg-blue-900 text-white p-5">
                  <div className="text-2xl font-extrabold">TN = {liveMetrics.tn}</div>
                  <div className="text-xs text-blue-200 mt-1">{((liveMetrics.tn / 114) * 100).toFixed(1)}%</div>
                </div>
                <div className="rounded-xl bg-amber-50 border border-amber-200 text-amber-900 p-5">
                  <div className="text-2xl font-extrabold">FP = {liveMetrics.fp}</div>
                  <div className="text-xs text-amber-700 mt-1">{((liveMetrics.fp / 114) * 100).toFixed(1)}%</div>
                </div>

                <div className="text-xs font-bold text-slate-500 uppercase text-right pr-2">Aktual: Malignant (1)</div>
                <div className="rounded-xl bg-rose-50 border border-rose-200 text-rose-900 p-5">
                  <div className="text-2xl font-extrabold">FN = {liveMetrics.fn}</div>
                  <div className="text-xs text-rose-700 mt-1">{((liveMetrics.fn / 114) * 100).toFixed(1)}%</div>
                </div>
                <div className="rounded-xl bg-blue-600 text-white p-5">
                  <div className="text-2xl font-extrabold">TP = {liveMetrics.tp}</div>
                  <div className="text-xs text-blue-100 mt-1">{((liveMetrics.tp / 114) * 100).toFixed(1)}%</div>
                </div>
              </div>
            </div>

            <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
              <h3 className="font-bold text-slate-900 mb-2">
                Kurva ROC Interaktif + Titik Operasi Aktif (AUC = {rocInfo.auc.toFixed(4)})
              </h3>
              <div className="h-[290px]">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={rocInfo.points} margin={{ top: 10, right: 20, bottom: 18, left: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" dataKey="fpr" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: 'False Positive Rate (1 - Specificity)', position: 'bottom', offset: 0, fontSize: 11 }} />
                    <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: 'Recall (TPR)', angle: -90, position: 'insideLeft', fontSize: 11 }} />
                    <Tooltip />
                    <Line type="stepAfter" dataKey="tpr" name="ROC Curve" stroke="#1d4ed8" strokeWidth={3} dot={false} />
                    <Scatter data={activePoint} dataKey="activeTpr" name={`Threshold τ=${threshold.toFixed(2)}`} fill="#dc2626" />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
              <div className="text-xs text-slate-500 text-center mt-1">
                Titik merah menunjukkan posisi aktif (FPR = {liveMetrics.fpr.toFixed(3)}, Recall = {liveMetrics.recall.toFixed(3)}) pada &tau; = {threshold.toFixed(2)}.
              </div>
            </div>
          </div>
        </div>
      )}

      {subTab === 'benchmark' && (
        <div className="space-y-5">
          <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
            <h3 className="font-bold text-slate-900 mb-3">
              Perbandingan 10-Fold Stratified CV F1-Score: Baseline vs GridSearchCV (X_train = 455)
            </h3>
            <div className="h-[340px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={tuning_summary}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="Model" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0.9, 1.0]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="Baseline_CV_F1" name="Baseline (Default)" fill="#94a3b8" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="Tuned_CV_F1" name="Setelah GridSearchCV" fill="#1d4ed8" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm overflow-x-auto">
            <h3 className="font-bold text-slate-900 mb-3">Tabel Lengkap Hasil Hyperparameter Tuning (GridSearchCV)</h3>
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="bg-slate-900 text-white">
                  <th className="p-2.5">Model</th>
                  <th className="p-2.5 text-center">Base F1</th>
                  <th className="p-2.5 text-center">Tuned F1 ± Std</th>
                  <th className="p-2.5 text-center">Delta</th>
                  <th className="p-2.5 text-center">Gap</th>
                  <th className="p-2.5 text-center">Recall</th>
                  <th className="p-2.5 text-center">ROC-AUC</th>
                  <th className="p-2.5">Parameter Terbaik</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {tuning_summary.map((r, i) => (
                  <tr key={r.Model} className={i === 0 ? 'bg-blue-50 font-semibold' : ''}>
                    <td className="p-2.5">{r.Model} {i === 0 ? '🏆' : ''}</td>
                    <td className="p-2.5 text-center">{r.Baseline_CV_F1.toFixed(4)}</td>
                    <td className="p-2.5 text-center text-blue-700 font-bold">
                      {r.Tuned_CV_F1.toFixed(4)} ± {r.Tuned_CV_F1_Std.toFixed(4)}
                    </td>
                    <td className="p-2.5 text-center text-emerald-700">+{r.Delta_F1.toFixed(4)}</td>
                    <td className="p-2.5 text-center">{r.Tuned_Gap_F1.toFixed(4)}</td>
                    <td className="p-2.5 text-center">{r.Tuned_CV_Recall.toFixed(4)}</td>
                    <td className="p-2.5 text-center">{r.Tuned_CV_ROCAUC.toFixed(4)}</td>
                    <td className="p-2.5 font-mono text-[11px] text-slate-600">{r.Best_Params}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {subTab === 'ablation' && (
        <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm space-y-4">
          <div>
            <h3 className="font-bold text-slate-900">
              Uji Ablasi 10-Fold Stratified CV: Full 30 Fitur vs SelectKBest (k=15) vs PCA (95% Varians)
            </h3>
            <p className="text-xs text-slate-600 mt-1">
              SelectKBest (k=15) menurunkan F1 seluruh model (2,6%–4,3%). PCA (95%) menurunkan ROC-AUC semua model
              dan menghilangkan interpretabilitas nama fitur klinis — sehingga seluruh 30 fitur asli dipertahankan.
            </p>
          </div>
          <div className="h-[340px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ablationChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="Model" tick={{ fontSize: 11 }} />
                <YAxis domain={[0.86, 1.0]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="Full Features (30)" fill="#1d4ed8" radius={[5, 5, 0, 0]} />
                <Bar dataKey="SelectKBest (k=15)" fill="#f59e0b" radius={[5, 5, 0, 0]} />
                <Bar dataKey="PCA (95% Var)" fill="#16a34a" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}
