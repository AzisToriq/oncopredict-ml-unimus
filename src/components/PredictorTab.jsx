import React, { useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Cell,
} from 'recharts';
import { AlertTriangle, CheckCircle2, RotateCcw, Sliders, ClipboardList } from 'lucide-react';
import { predictAllModels } from '../ml/inferenceEngine';
import RiskGauge from './RiskGauge';

export default function PredictorTab({ appData }) {
  const { feature_cols, feature_stats, benign_stats, top_12_features, presets } = appData;
  const top8 = useMemo(() => Object.keys(top_12_features).slice(0, 8), [top_12_features]);

  const [presetKey, setPresetKey] = useState('test_3');
  const [values, setValues] = useState(() => [...presets.test_3.values]);
  const [threshold, setThreshold] = useState(0.5);
  const [inputMode, setInputMode] = useState('whatif'); // 'whatif' | 'full30'
  const [formGroup, setFormGroup] = useState('mean');

  const handlePresetChange = (key) => {
    setPresetKey(key);
    setValues([...presets[key].values]);
  };

  const handleValueChange = (colIdx, newVal) => {
    setValues((prev) => {
      const next = [...prev];
      next[colIdx] = Number.isFinite(newVal) ? newVal : 0;
      return next;
    });
  };

  // Real-time pure-JS inference across all 4 trained Scikit-learn models!
  const arenaResults = useMemo(() => predictAllModels(values, threshold), [values, threshold]);
  const finalResult = arenaResults[0]; // SVM (RBF)

  const arenaChartData = useMemo(
    () =>
      arenaResults.map((r) => ({
        name: r.shortName + (r.isFinal ? ' ★' : ''),
        probPct: Number((r.probMalignant * 100).toFixed(2)),
        predictedLabel: r.predictedLabel,
        isMalignant: r.predictedClass === 1,
      })),
    [arenaResults]
  );

  // Per-patient Z-Score deviation vs Benign population mean
  const zScoreData = useMemo(() => {
    return top8
      .map((feat) => {
        const idx = feature_cols.indexOf(feat);
        const bs = benign_stats[feat];
        const z = (values[idx] - bs.mean) / bs.std;
        return {
          feature: feat,
          zScore: Number(z.toFixed(2)),
          highRisk: z > 1.5,
        };
      })
      .sort((a, b) => b.zScore - a.zScore);
  }, [top8, feature_cols, benign_stats, values]);

  const groupCols = useMemo(() => {
    if (formGroup === 'mean') return feature_cols.filter((c) => c.startsWith('mean '));
    if (formGroup === 'error') return feature_cols.filter((c) => c.endsWith(' error'));
    return feature_cols.filter((c) => c.startsWith('worst '));
  }, [feature_cols, formGroup]);

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-extrabold text-slate-900">
          Live Predictor, What-If Simulator &amp; 4-Model Arena
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          100% inferensi langsung di browser menggunakan bobot asli hasil pelatihan Python Scikit-learn
          (<strong>SVM RBF, Logistic Regression, Gradient Boosting, &amp; Random Forest</strong> — tanpa angka statis).
        </p>
      </div>

      {/* Preset & Threshold Control Bar */}
      <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm grid lg:grid-cols-12 gap-4 items-center">
        <div className="lg:col-span-6">
          <label className="block text-xs font-semibold text-slate-600 mb-1.5">
            Muat Preset Sampel Pasien Nyata:
          </label>
          <div className="flex gap-2">
            <select
              value={presetKey}
              onChange={(e) => handlePresetChange(e.target.value)}
              className="flex-1 rounded-xl border border-slate-300 px-3 py-2 text-sm font-medium bg-white"
            >
              {Object.entries(presets).map(([k, p]) => (
                <option key={k} value={k}>{p.label}</option>
              ))}
            </select>
            <button
              onClick={() => handlePresetChange(presetKey)}
              title="Reset ke nilai preset"
              className="px-3 py-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-semibold inline-flex items-center gap-1"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset
            </button>
          </div>
        </div>

        <div className="lg:col-span-6">
          <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1.5">
            <span>Threshold Keputusan Aktif (&tau;)</span>
            <span className="text-blue-700 font-bold">&tau; = {threshold.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min="0.10"
            max="0.90"
            step="0.05"
            value={threshold}
            onChange={(e) => setThreshold(parseFloat(e.target.value))}
            className="w-full"
          />
          <div className="flex justify-between text-[11px] text-slate-400">
            <span>0.10 (Sensitif)</span>
            <span>0.50 (Standar)</span>
            <span>0.90 (Ketat)</span>
          </div>
        </div>
      </div>

      {/* Mode Switch + Input Controls */}
      <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm space-y-4">
        <div className="flex flex-wrap gap-2">
          <button
            onClick={() => setInputMode('whatif')}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-semibold transition ${
              inputMode === 'whatif'
                ? 'bg-blue-600 text-white shadow-sm'
                : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
            }`}
          >
            <Sliders className="w-4 h-4" />
            Quick What-If Simulator (Slider 8 Fitur Utama)
          </button>
          <button
            onClick={() => setInputMode('full30')}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-semibold transition ${
              inputMode === 'full30'
                ? 'bg-blue-600 text-white shadow-sm'
                : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
            }`}
          >
            <ClipboardList className="w-4 h-4" />
            Full Clinical Form (30 Fitur Lengkap)
          </button>
        </div>

        {inputMode === 'whatif' ? (
          <div>
            <p className="text-xs text-slate-500 mb-3">
              Geser 8 fitur dengan <em>Permutation Importance</em> tertinggi — seluruh 4 model langsung menghitung ulang probabilitas secara <em>real-time</em>:
            </p>
            <div className="grid sm:grid-cols-2 gap-x-6 gap-y-3">
              {top8.map((feat) => {
                const idx = feature_cols.indexOf(feat);
                const st = feature_stats[feat];
                const step = Math.max((st.max - st.min) / 200, 0.0001);
                return (
                  <div key={feat} className="bg-slate-50 rounded-xl p-3 border border-slate-200/80">
                    <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
                      <span>{feat}</span>
                      <span className="font-mono text-blue-700">{Number(values[idx]).toFixed(4)}</span>
                    </div>
                    <input
                      type="range"
                      min={st.min}
                      max={st.max}
                      step={step}
                      value={Math.min(Math.max(values[idx], st.min), st.max)}
                      onChange={(e) => handleValueChange(idx, parseFloat(e.target.value))}
                      className="w-full"
                    />
                    <div className="flex justify-between text-[10px] text-slate-400">
                      <span>Min: {st.min}</span>
                      <span>Median: {st.median}</span>
                      <span>Max: {st.max}</span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            <div className="flex gap-2">
              {[
                { k: 'mean', l: '10 Fitur Mean' },
                { k: 'error', l: '10 Fitur Standard Error' },
                { k: 'worst', l: '10 Fitur Worst' },
              ].map((g) => (
                <button
                  key={g.k}
                  onClick={() => setFormGroup(g.k)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold ${
                    formGroup === g.k ? 'bg-slate-900 text-white' : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  {g.l}
                </button>
              ))}
            </div>
            <div className="grid sm:grid-cols-2 lg:grid-cols-5 gap-3">
              {groupCols.map((col) => {
                const idx = feature_cols.indexOf(col);
                return (
                  <div key={col} className="bg-slate-50 p-2.5 rounded-xl border border-slate-200">
                    <label className="block text-[11px] font-semibold text-slate-600 mb-1 truncate" title={col}>
                      {col}
                    </label>
                    <input
                      type="number"
                      step="any"
                      value={values[idx]}
                      onChange={(e) => handleValueChange(idx, parseFloat(e.target.value))}
                      className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-mono bg-white"
                    />
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Live Result Banner */}
      <div
        className={`rounded-2xl p-5 text-white shadow-md flex flex-wrap items-center justify-between gap-4 ${
          finalResult.predictedClass === 1
            ? 'bg-gradient-to-r from-red-800 to-rose-600'
            : 'bg-gradient-to-r from-emerald-800 to-emerald-600'
        }`}
      >
        <div className="flex items-start gap-3">
          {finalResult.predictedClass === 1 ? (
            <AlertTriangle className="w-8 h-8 shrink-0 text-amber-200 mt-0.5" />
          ) : (
            <CheckCircle2 className="w-8 h-8 shrink-0 text-emerald-200 mt-0.5" />
          )}
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-white/80">
              Keputusan Model Final — Support Vector Machine (RBF)
            </div>
            <div className="text-2xl font-extrabold mt-0.5">
              {finalResult.predictedClass === 1 ? 'MALIGNANT (KANKER GANAS)' : 'BENIGN (TUMOR JINAK)'}
            </div>
            <div className="text-sm text-white/90 mt-1">{finalResult.riskCategory}</div>
          </div>
        </div>
        <div className="flex gap-4 text-right">
          <div className="bg-black/20 rounded-xl px-4 py-2">
            <div className="text-[11px] text-white/75">P(Malignant)</div>
            <div className="text-xl font-extrabold">{(finalResult.probMalignant * 100).toFixed(2)}%</div>
          </div>
          <div className="bg-black/20 rounded-xl px-4 py-2">
            <div className="text-[11px] text-white/75">P(Benign)</div>
            <div className="text-xl font-extrabold">{(finalResult.probBenign * 100).toFixed(2)}%</div>
          </div>
        </div>
      </div>

      {/* Gauge + 4-Model Live Arena */}
      <div className="grid lg:grid-cols-12 gap-5">
        <div className="lg:col-span-5">
          <RiskGauge probability={finalResult.probMalignant} threshold={threshold} />
        </div>
        <div className="lg:col-span-7 bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between mb-2">
            <div>
              <h3 className="font-bold text-slate-900">Multi-Model Live Arena (4 Model Ter-Tuning)</h3>
              <p className="text-xs text-slate-500">Konsensus probabilitas Malignant dari seluruh kandidat model secara simultan</p>
            </div>
            <span className="text-xs font-semibold px-2.5 py-1 rounded-full bg-slate-100 text-slate-700">
              {arenaResults.filter((r) => r.predictedClass === 1).length}/4 Prediksi Malignant
            </span>
          </div>
          <div className="h-[240px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={arenaChartData} layout="vertical" margin={{ top: 5, right: 35, left: 20, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="name" width={115} tick={{ fontSize: 11, fontWeight: 600 }} />
                <Tooltip formatter={(v) => [`${v}%`, 'P(Malignant)']} />
                <ReferenceLine x={threshold * 100} stroke="#0f172a" strokeDasharray="4 4" strokeWidth={2} />
                <Bar dataKey="probPct" radius={[0, 6, 6, 0]}>
                  {arenaChartData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.isMalignant ? '#dc2626' : '#2563eb'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Per-Patient Z-Score Explainability */}
      <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
        <h3 className="font-bold text-slate-900">
          Explainability Per Pasien: Deviasi Z-Score 8 Fitur Utama terhadap Rata-Rata Benign
        </h3>
        <p className="text-xs text-slate-500 mb-3">
          Nilai positif tinggi (&gt; +1.5&sigma;, warna merah) menandakan karakteristik morfologi inti sel pasien menyimpang jauh ke arah keganasan.
        </p>
        <div className="h-[270px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={zScoreData} layout="vertical" margin={{ top: 5, right: 30, left: 40, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis type="number" tick={{ fontSize: 11 }} unit="σ" />
              <YAxis type="category" dataKey="feature" width={135} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v) => [`${v > 0 ? '+' : ''}${v}σ`, 'Deviasi dari Mean Benign']} />
              <ReferenceLine x={0} stroke="#475569" />
              <Bar dataKey="zScore" radius={[0, 5, 5, 0]}>
                {zScoreData.map((entry, idx) => (
                  <Cell key={idx} fill={entry.highRisk ? '#dc2626' : '#2563eb'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
