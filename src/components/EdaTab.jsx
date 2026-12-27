import React, { useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  BarChart,
  Bar,
} from 'recharts';

function corrColor(val) {
  if (val >= 0.8) return 'bg-red-700 text-white';
  if (val >= 0.6) return 'bg-red-500 text-white';
  if (val >= 0.35) return 'bg-red-200 text-red-950';
  if (val >= 0.1) return 'bg-red-50 text-slate-800';
  if (val <= -0.35) return 'bg-blue-500 text-white';
  if (val <= -0.1) return 'bg-blue-100 text-blue-950';
  return 'bg-slate-50 text-slate-700';
}

export default function EdaTab({ appData }) {
  const { feature_cols, eda_summary, eda_matrix, eda_labels, pca_points, pca_var, corr_groups } = appData;
  const [subTab, setSubTab] = useState('scatter');
  const [featX, setFeatX] = useState('worst concave points');
  const [featY, setFeatY] = useState('worst perimeter');
  const [histFeat, setHistFeat] = useState('worst texture');
  const [corrGroup, setCorrGroup] = useState('mean');

  const idxX = feature_cols.indexOf(featX);
  const idxY = feature_cols.indexOf(featY);
  const idxHist = feature_cols.indexOf(histFeat);

  const { benignScatter, maligScatter } = useMemo(() => {
    const b = [];
    const m = [];
    for (let i = 0; i < eda_matrix.length; i++) {
      const pt = { x: eda_matrix[i][idxX], y: eda_matrix[i][idxY], id: i + 1 };
      if (eda_labels[i] === 0) b.push(pt);
      else m.push(pt);
    }
    return { benignScatter: b, maligScatter: m };
  }, [eda_matrix, eda_labels, idxX, idxY]);

  const histData = useMemo(() => {
    const vals = eda_matrix.map((row) => row[idxHist]);
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const nBins = 16;
    const step = (maxV - minV) / nBins || 1;
    const bins = Array.from({ length: nBins }, (_, i) => ({
      binLabel: `${(minV + i * step).toFixed(2)}`,
      Benign: 0,
      Malignant: 0,
    }));
    for (let i = 0; i < vals.length; i++) {
      let bIdx = Math.floor((vals[i] - minV) / step);
      if (bIdx >= nBins) bIdx = nBins - 1;
      if (bIdx < 0) bIdx = 0;
      if (eda_labels[i] === 0) bins[bIdx].Benign += 1;
      else bins[bIdx].Malignant += 1;
    }
    return bins;
  }, [eda_matrix, eda_labels, idxHist]);

  const { pcaBenign, pcaMalig } = useMemo(() => {
    const b = [];
    const m = [];
    for (const pt of pca_points) {
      if (pt.y === 0) b.push(pt);
      else m.push(pt);
    }
    return { pcaBenign: b, pcaMalig: m };
  }, [pca_points]);

  const activeCorr = corr_groups[corrGroup];

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-extrabold text-slate-900">
          Interactive Exploratory Data Analysis (EDA)
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          Dataset <strong>Breast Cancer Wisconsin (Diagnostic)</strong> — {eda_summary.n_rows} sampel,{' '}
          {eda_summary.n_features} fitur numerik kontinu, {eda_summary.missing_values_total} missing values,{' '}
          {eda_summary.duplicate_rows} duplikat, rasio kelas Benign:Malignant = {eda_summary.imbalance_ratio_benign_to_malignant} : 1,
          dan {eda_summary.high_collinearity_pairs_gt_090_count} pasangan multikolinearitas (|r| &ge; 0.90).
        </p>
      </div>

      {/* Sub-tabs */}
      <div className="flex flex-wrap gap-2 border-b border-slate-200 pb-3">
        {[
          { id: 'scatter', label: 'Scatter & Distribusi Fitur' },
          { id: 'pca', label: 'PCA Cluster Explorer' },
          { id: 'heatmap', label: 'Correlation Heatmap Interaktif' },
          { id: 'summary', label: 'Outlier & Korelasi Target' },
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

      {subTab === 'scatter' && (
        <div className="space-y-5">
          <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
            <div className="grid sm:grid-cols-2 gap-4 mb-4">
              <div>
                <label className="block text-xs font-semibold text-slate-600 mb-1">Fitur Sumbu X</label>
                <select
                  value={featX}
                  onChange={(e) => setFeatX(e.target.value)}
                  className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm bg-white"
                >
                  {feature_cols.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-600 mb-1">Fitur Sumbu Y</label>
                <select
                  value={featY}
                  onChange={(e) => setFeatY(e.target.value)}
                  className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm bg-white"
                >
                  {feature_cols.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
            </div>
            <div className="h-[380px]">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 10, right: 20, bottom: 20, left: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" dataKey="x" name={featX} tick={{ fontSize: 11 }} label={{ value: featX, position: 'bottom', offset: 2, fontSize: 12 }} />
                  <YAxis type="number" dataKey="y" name={featY} tick={{ fontSize: 11 }} />
                  <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                  <Legend verticalAlign="top" height={32} />
                  <Scatter name="Benign (357)" data={benignScatter} fill="#2563eb" fillOpacity={0.65} />
                  <Scatter name="Malignant (212)" data={maligScatter} fill="#dc2626" fillOpacity={0.72} />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <h3 className="font-bold text-slate-900">Histogram Distribusi Fitur: Benign vs Malignant</h3>
              <select
                value={histFeat}
                onChange={(e) => setHistFeat(e.target.value)}
                className="rounded-xl border border-slate-300 px-3 py-1.5 text-sm bg-white"
              >
                {feature_cols.map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </div>
            <div className="h-[300px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={histData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="binLabel" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="Benign" fill="#2563eb" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Malignant" fill="#dc2626" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {subTab === 'pca' && (
        <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
          <div className="mb-3">
            <h3 className="font-bold text-slate-900">
              Proyeksi 2D Principal Component Analysis (Total Varians PC1 + PC2 = {(pca_var[0] + pca_var[1]).toFixed(2)}%)
            </h3>
            <p className="text-xs text-slate-600 mt-0.5">
              Hanya 10 dari 30 komponen PCA sudah menangkap &ge; 95% varians total (bukti multikolinearitas tinggi).
              Plot di bawah memperlihatkan pemisahan alami kelas Benign dan Malignant pada 2 komponen utama.
            </p>
          </div>
          <div className="h-[440px]">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 20, bottom: 20, left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" dataKey="pc1" name="PC1" label={{ value: `PC1 (${pca_var[0]}% varians)`, position: 'bottom', offset: 2, fontSize: 12 }} />
                <YAxis type="number" dataKey="pc2" name="PC2" label={{ value: `PC2 (${pca_var[1]}%)`, angle: -90, position: 'insideLeft', fontSize: 12 }} />
                <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                <Legend verticalAlign="top" height={34} />
                <Scatter name="Benign (Jinak)" data={pcaBenign} fill="#2563eb" fillOpacity={0.68} />
                <Scatter name="Malignant (Ganas)" data={pcaMalig} fill="#dc2626" fillOpacity={0.75} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {subTab === 'heatmap' && (
        <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div>
              <h3 className="font-bold text-slate-900">Interactive Pearson Correlation Matrix</h3>
              <p className="text-xs text-slate-600">Pilih kelompok fitur untuk melihat korelasi antarfitur dan target keganasan.</p>
            </div>
            <div className="flex gap-2">
              {[
                { k: 'mean', l: '10 Fitur Mean' },
                { k: 'worst', l: '10 Fitur Worst' },
                { k: 'error', l: '10 Fitur Error' },
              ].map((g) => (
                <button
                  key={g.k}
                  onClick={() => setCorrGroup(g.k)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold ${
                    corrGroup === g.k ? 'bg-slate-900 text-white' : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  {g.l}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-[11px] border-collapse">
              <thead>
                <tr>
                  <th className="p-1.5 text-left text-slate-500">Fitur</th>
                  {activeCorr.labels.map((lbl) => (
                    <th key={lbl} className="p-1 text-center text-slate-600 font-semibold max-w-[70px] truncate" title={lbl}>
                      {lbl.replace('mean ', '').replace('worst ', '').replace(' error', '').replace('target_malignant', 'TARGET')}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {activeCorr.matrix.map((row, ri) => (
                  <tr key={ri}>
                    <td className="p-1.5 font-semibold text-slate-700 whitespace-nowrap">
                      {activeCorr.labels[ri]}
                    </td>
                    {row.map((val, ci) => (
                      <td
                        key={ci}
                        title={`${activeCorr.labels[ri]} vs ${activeCorr.labels[ci]}: r = ${val.toFixed(2)}`}
                        className={`p-1.5 text-center font-mono border border-white/60 rounded ${corrColor(val)}`}
                      >
                        {val.toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {subTab === 'summary' && (
        <div className="grid md:grid-cols-2 gap-5">
          <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
            <h3 className="font-bold text-slate-900 mb-3">Top 10 Korelasi Tertinggi terhadap Keganasan</h3>
            <div className="space-y-2.5">
              {Object.entries(eda_summary.top_10_target_correlations).map(([k, v]) => (
                <div key={k}>
                  <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                    <span>{k}</span>
                    <span className="font-bold text-rose-700">r = {v.toFixed(4)}</span>
                  </div>
                  <div className="w-full bg-slate-100 rounded-full h-2">
                    <div className="bg-rose-600 h-2 rounded-full" style={{ width: `${Math.min(v * 100, 100)}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
            <h3 className="font-bold text-slate-900 mb-1">Top 10 Fitur dengan Outlier Terbanyak (1.5 &times; IQR)</h3>
            <p className="text-xs text-slate-500 mb-3">
              Outlier <strong>tidak dihapus</strong> karena merepresentasikan tumor ganas stadium lanjut yang sah secara klinis.
            </p>
            <div className="space-y-2.5">
              {Object.entries(eda_summary.top_10_outlier_features).map(([k, v]) => (
                <div key={k}>
                  <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                    <span>{k}</span>
                    <span className="font-bold text-amber-700">{v} sampel ({((v / 569) * 100).toFixed(1)}%)</span>
                  </div>
                  <div className="w-full bg-slate-100 rounded-full h-2">
                    <div className="bg-amber-500 h-2 rounded-full" style={{ width: `${Math.min((v / 70) * 100, 100)}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
