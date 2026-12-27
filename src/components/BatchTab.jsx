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
} from 'recharts';
import { Download, FileSpreadsheet, Upload } from 'lucide-react';
import { parseCsvText, predictSVM } from '../ml/inferenceEngine';

export default function BatchTab({ appData }) {
  const { feature_cols, test_bundle } = appData;
  const [threshold, setThreshold] = useState(0.5);
  const [sourceName, setSourceName] = useState('Independent Test Set (114 Sampel Bawaan)');
  const [rows, setRows] = useState(test_bundle.X);
  const [actualLabels, setActualLabels] = useState(test_bundle.y);
  const [errorMsg, setErrorMsg] = useState(null);

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      const parsed = parseCsvText(String(ev.target.result || ''), feature_cols);
      if (parsed.error) {
        setErrorMsg(parsed.error);
      } else {
        setErrorMsg(null);
        setSourceName(`File Unggahan: ${file.name} (${parsed.rows.length} baris)`);
        setRows(parsed.rows);
        setActualLabels(null);
      }
    };
    reader.readAsText(file);
  };

  const loadDemoTestSet = () => {
    setErrorMsg(null);
    setSourceName('Independent Test Set (114 Sampel Bawaan)');
    setRows(test_bundle.X);
    setActualLabels(test_bundle.y);
  };

  // Run live client-side SVM RBF across all rows
  const predictions = useMemo(() => {
    return rows.map((vec, idx) => {
      const res = predictSVM(vec);
      const predCls = res.probabilityMalignant >= threshold ? 1 : 0;
      const act = actualLabels ? actualLabels[idx] : null;
      return {
        index: idx + 1,
        probMalignant: res.probabilityMalignant,
        predLabel: predCls === 1 ? 'Malignant' : 'Benign',
        predClass: predCls,
        actualLabel: act === null ? '-' : act === 1 ? 'Malignant' : 'Benign',
        isCorrect: act === null ? null : act === predCls,
        meanRadius: vec[0],
        worstTexture: vec[21],
        worstArea: vec[23],
      };
    });
  }, [rows, actualLabels, threshold]);

  const stats = useMemo(() => {
    const total = predictions.length || 1;
    const nMal = predictions.filter((p) => p.predClass === 1).length;
    const nBen = total - nMal;
    const nCorrect = actualLabels ? predictions.filter((p) => p.isCorrect).length : null;
    return { total, nMal, nBen, nCorrect };
  }, [predictions, actualLabels]);

  const histData = useMemo(() => {
    const bins = Array.from({ length: 10 }, (_, i) => ({
      range: `${i * 10}–${(i + 1) * 10}%`,
      Benign: 0,
      Malignant: 0,
    }));
    for (const p of predictions) {
      let bi = Math.floor(p.probMalignant * 10);
      if (bi >= 10) bi = 9;
      if (p.predClass === 1) bins[bi].Malignant += 1;
      else bins[bi].Benign += 1;
    }
    return bins;
  }, [predictions]);

  const handleDownloadCsv = () => {
    const header = ['No', ...(actualLabels ? ['Label_Aktual'] : []), 'Prediksi_SVM_RBF', 'Probabilitas_Malignant', ...(actualLabels ? ['Status_Cocok'] : []), ...feature_cols];
    const lines = [header.join(',')];
    predictions.forEach((p, idx) => {
      const row = [
        p.index,
        ...(actualLabels ? [p.actualLabel] : []),
        p.predLabel,
        p.probMalignant.toFixed(4),
        ...(actualLabels ? [p.isCorrect ? 'Benar' : 'Salah'] : []),
        ...rows[idx],
      ];
      lines.push(row.join(','));
    });
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'hasil_prediksi_batch_oncopredict.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-extrabold text-slate-900">Batch Prediction (CSV Upload &amp; Export)</h1>
        <p className="text-sm text-slate-600 mt-1">
          Prediksi ratusan sampel pasien sekaligus secara instan di browser menggunakan mesin inferensi JS <strong>SVM (RBF)</strong>.
        </p>
      </div>

      <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm grid lg:grid-cols-12 gap-4 items-center">
        <div className="lg:col-span-6 flex flex-wrap gap-2.5 items-center">
          <label className="cursor-pointer inline-flex items-center gap-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-semibold px-4 py-2.5 text-sm transition">
            <Upload className="w-4 h-4" />
            Upload CSV (30 Kolom WDBC)
            <input type="file" accept=".csv" onChange={handleFileUpload} className="hidden" />
          </label>
          <button
            onClick={loadDemoTestSet}
            className="inline-flex items-center gap-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-800 font-semibold px-4 py-2.5 text-sm transition"
          >
            <FileSpreadsheet className="w-4 h-4" />
            Muat 114 Sampel Test Set
          </button>
        </div>

        <div className="lg:col-span-4">
          <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
            <span>Threshold Batch (&tau;)</span>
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
        </div>

        <div className="lg:col-span-2 flex justify-end">
          <button
            onClick={handleDownloadCsv}
            className="w-full lg:w-auto inline-flex items-center justify-center gap-1.5 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white font-semibold px-4 py-2.5 text-sm transition"
          >
            <Download className="w-4 h-4" /> Unduh CSV
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-xl bg-rose-50 border border-rose-200 text-rose-800 p-4 text-sm font-medium">
          {errorMsg}
        </div>
      )}

      <div className="text-xs font-semibold text-slate-500">Sumber Data Aktif: {sourceName}</div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="bg-white rounded-xl p-4 border border-slate-200">
          <div className="text-xs text-slate-500">Total Sampel</div>
          <div className="text-2xl font-extrabold text-slate-900 mt-1">{stats.total}</div>
        </div>
        <div className="bg-white rounded-xl p-4 border border-slate-200">
          <div className="text-xs text-slate-500">Prediksi Malignant</div>
          <div className="text-2xl font-extrabold text-rose-700 mt-1">
            {stats.nMal} <span className="text-xs font-medium text-slate-500">({((stats.nMal / stats.total) * 100).toFixed(1)}%)</span>
          </div>
        </div>
        <div className="bg-white rounded-xl p-4 border border-slate-200">
          <div className="text-xs text-slate-500">Prediksi Benign</div>
          <div className="text-2xl font-extrabold text-blue-700 mt-1">
            {stats.nBen} <span className="text-xs font-medium text-slate-500">({((stats.nBen / stats.total) * 100).toFixed(1)}%)</span>
          </div>
        </div>
        <div className="bg-white rounded-xl p-4 border border-slate-200">
          <div className="text-xs text-slate-500">Kecocokan vs Aktual</div>
          <div className="text-2xl font-extrabold text-emerald-700 mt-1">
            {stats.nCorrect !== null ? `${((stats.nCorrect / stats.total) * 100).toFixed(2)}%` : 'Data Baru'}
          </div>
        </div>
      </div>

      <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm">
        <h3 className="font-bold text-slate-900 mb-3">Distribusi Probabilitas Keganasan Batch</h3>
        <div className="h-[250px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={histData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="range" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend />
              <Bar dataKey="Benign" fill="#2563eb" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Malignant" fill="#dc2626" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm overflow-x-auto">
        <h3 className="font-bold text-slate-900 mb-3">Pratinjau 25 Baris Pertama Hasil Prediksi</h3>
        <table className="w-full text-xs text-left border-collapse">
          <thead>
            <tr className="bg-slate-900 text-white">
              <th className="p-2.5">#</th>
              {actualLabels && <th className="p-2.5">Aktual</th>}
              <th className="p-2.5">Prediksi SVM (RBF)</th>
              <th className="p-2.5 text-center">P(Malignant)</th>
              {actualLabels && <th className="p-2.5 text-center">Status</th>}
              <th className="p-2.5 text-right">mean radius</th>
              <th className="p-2.5 text-right">worst texture</th>
              <th className="p-2.5 text-right">worst area</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200">
            {predictions.slice(0, 25).map((p) => (
              <tr key={p.index} className="hover:bg-slate-50">
                <td className="p-2.5 font-mono text-slate-500">{p.index}</td>
                {actualLabels && <td className="p-2.5 font-medium">{p.actualLabel}</td>}
                <td className="p-2.5">
                  <span
                    className={`px-2 py-0.5 rounded-full text-[11px] font-bold ${
                      p.predClass === 1 ? 'bg-rose-100 text-rose-800' : 'bg-blue-100 text-blue-800'
                    }`}
                  >
                    {p.predLabel}
                  </span>
                </td>
                <td className="p-2.5 text-center font-mono font-semibold">{(p.probMalignant * 100).toFixed(2)}%</td>
                {actualLabels && (
                  <td className="p-2.5 text-center">
                    <span className={p.isCorrect ? 'text-emerald-700 font-bold' : 'text-rose-700 font-bold'}>
                      {p.isCorrect ? 'Benar' : 'Salah'}
                    </span>
                  </td>
                )}
                <td className="p-2.5 text-right font-mono">{p.meanRadius.toFixed(3)}</td>
                <td className="p-2.5 text-right font-mono">{p.worstTexture.toFixed(2)}</td>
                <td className="p-2.5 text-right font-mono">{p.worstArea.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
