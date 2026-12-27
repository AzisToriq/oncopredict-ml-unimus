import React from 'react';
import {
  ArrowRight,
  Award,
  BarChart3,
  BookOpen,
  CheckCircle2,
  Cpu,
  FlaskConical,
  ShieldCheck,
  Sliders,
  Sparkles,
  Target,
} from 'lucide-react';

const WORKFLOW_STEPS = [
  { step: '01', title: 'Data Acquisition', desc: 'WDBC UCI ID 17 (569 × 30)', color: 'bg-blue-600' },
  { step: '02', title: 'Stratified Split', desc: '80/20 (455 Train / 114 Test)', color: 'bg-teal-600' },
  { step: '03', title: 'EDA Lengkap', desc: 'Korelasi, Outlier, Imbalance', color: 'bg-emerald-600' },
  { step: '04', title: 'Anti-Leak Pipeline', desc: 'Imputer + StandardScaler', color: 'bg-amber-600' },
  { step: '05', title: 'Ablasi FS / PCA', desc: 'Full 30 vs SelectKBest vs PCA', color: 'bg-orange-600' },
  { step: '06', title: '4 Kandidat Model', desc: 'LR, SVM RBF, RF, GB', color: 'bg-rose-600' },
  { step: '07', title: '10-Fold Stratified CV', desc: 'Validasi Konsisten (Train)', color: 'bg-purple-600' },
  { step: '08', title: 'GridSearchCV', desc: 'Optimasi F1-Score Malignant', color: 'bg-indigo-600' },
  { step: '09', title: 'Independent Test', desc: '114 Sampel Uji (1x Evaluasi)', color: 'bg-slate-700' },
  { step: '10', title: 'JS Web Deployment', desc: '4 Model Native di Browser', color: 'bg-slate-900' },
];

const LITERATURE_BENCHMARK = [
  {
    study: 'Islam et al. (2020) — SN Computer Science (SVM)',
    validation: '10-Fold CV',
    accuracy: '97.14%',
    note: 'DOI: 10.1007/s42979-020-00305-w',
    highlight: false,
  },
  {
    study: 'Naji et al. (2021) — Procedia Computer Science (SVM)',
    validation: 'Train-Test Split',
    accuracy: '97.20%',
    note: 'DOI: 10.1016/j.procs.2021.07.062',
    highlight: false,
  },
  {
    study: 'Uddin et al. (2023) — CMPB Update (ML + Web)',
    validation: 'Split + Feature Opt.',
    accuracy: '98.77%',
    note: 'DOI: 10.1016/j.cmpbup.2023.100098',
    highlight: false,
  },
  {
    study: 'Azis Toriq Maulana (2026) — SVM (RBF) + Pipeline + GridSearchCV',
    validation: '10-Fold Stratified CV + Holdout (n=114)',
    accuracy: '99.12%',
    note: 'F1 = 0.9880 | ROC-AUC = 0.9970 | FP = 0, FN = 1',
    highlight: true,
  },
];

export default function WelcomeTab({ appData, onNavigate }) {
  const tm = appData.final_test_metrics;

  return (
    <div className="space-y-6">
      {/* Hero Welcome Banner */}
      <div className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-slate-950 via-blue-950 to-blue-800 p-7 sm:p-9 text-white shadow-xl border border-white/10">
        <div className="absolute -right-16 -top-16 h-64 w-64 rounded-full bg-blue-500/20 blur-3xl pointer-events-none" />
        <div className="absolute -left-16 -bottom-16 h-64 w-64 rounded-full bg-cyan-400/15 blur-3xl pointer-events-none" />

        <div className="relative z-10">
          <div className="inline-flex items-center gap-2 rounded-full bg-white/10 border border-white/20 px-3.5 py-1 text-xs font-semibold tracking-wide text-sky-200 mb-4">
            <Sparkles className="w-3.5 h-3.5" />
            WELCOME — MACHINE LEARNING PROJECT EXHIBITION UNIMUS 2026/2027
          </div>

          <h1 className="text-2xl sm:text-4xl font-extrabold leading-tight tracking-tight mb-3">
            Selamat Datang di <span className="text-sky-300">OncoPredict</span>:
            <br />
            Klasifikasi Keganasan Tumor Payudara Berbasis Machine Learning
          </h1>

          <p className="text-slate-200 text-sm sm:text-base leading-relaxed max-w-3xl mb-6">
            Aplikasi web interaktif berbasis <strong>React + Pure JS Inference Engine</strong> yang
            menjalankan <strong>4 model terlatih asli hasil Scikit-learn GridSearchCV</strong> secara
            langsung di browser tanpa backend. Dibangun dengan disiplin ketat{' '}
            <strong>Pipeline anti data leakage</strong> pada dataset{' '}
            <em>Breast Cancer Wisconsin (Diagnostic)</em> untuk mendukung skrining awal keganasan tumor payudara.
          </p>

          <div className="flex flex-wrap gap-2.5 mb-6 text-xs sm:text-sm">
            <span className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900/60 border border-slate-500/40 px-3.5 py-2">
              <Award className="w-4 h-4 text-sky-300" />
              <strong>Azis Toriq Maulana</strong> (NIM: C2C023180)
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900/60 border border-slate-500/40 px-3.5 py-2">
              S1 Informatika — FIKOMDIGI UNIMUS
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900/60 border border-slate-500/40 px-3.5 py-2">
              Pembelajaran Mesin (IF2370013)
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900/60 border border-slate-500/40 px-3.5 py-2">
              Dosen: Muhammad Sam&apos;an, S.Si., M.Mat., Ph.D.
            </span>
          </div>

          <div className="flex flex-wrap gap-3">
            <button
              onClick={() => onNavigate('predictor')}
              className="inline-flex items-center gap-2 rounded-xl bg-sky-400 hover:bg-sky-300 text-slate-950 font-bold px-5 py-2.5 text-sm shadow-lg shadow-sky-500/20 transition"
            >
              <Target className="w-4 h-4" />
              Mulai Simulasi Prediksi Live
              <ArrowRight className="w-4 h-4" />
            </button>
            <button
              onClick={() => onNavigate('threshold')}
              className="inline-flex items-center gap-2 rounded-xl bg-white/10 hover:bg-white/20 border border-white/25 text-white font-semibold px-5 py-2.5 text-sm transition"
            >
              <Sliders className="w-4 h-4" />
              Coba Live Threshold Lab
            </button>
          </div>
        </div>
      </div>

      {/* KPI Metric Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white rounded-2xl p-5 border border-slate-200 border-t-4 border-t-blue-600 shadow-sm">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Independent Test Accuracy
          </div>
          <div className="text-3xl font-extrabold text-slate-900 mt-1">
            {(tm.test_accuracy * 100).toFixed(2)}%
          </div>
          <div className="text-xs text-slate-500 mt-1">113 dari 114 sampel uji tepat</div>
        </div>
        <div className="bg-white rounded-2xl p-5 border border-slate-200 border-t-4 border-t-emerald-600 shadow-sm">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Test F1-Score (Malignant)
          </div>
          <div className="text-3xl font-extrabold text-emerald-700 mt-1">
            {tm.test_f1_malignant.toFixed(4)}
          </div>
          <div className="text-xs text-slate-500 mt-1">CV F1: 0.9730 ± 0.0251</div>
        </div>
        <div className="bg-white rounded-2xl p-5 border border-slate-200 border-t-4 border-t-rose-600 shadow-sm">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Recall / Sensitivity
          </div>
          <div className="text-3xl font-extrabold text-rose-700 mt-1">
            {(tm.test_recall_malignant * 100).toFixed(2)}%
          </div>
          <div className="text-xs text-slate-500 mt-1">41/42 ganas terdeteksi (FP = 0)</div>
        </div>
        <div className="bg-white rounded-2xl p-5 border border-slate-200 border-t-4 border-t-violet-600 shadow-sm">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Test ROC-AUC / PR-AUC
          </div>
          <div className="text-3xl font-extrabold text-violet-700 mt-1">
            {tm.test_roc_auc.toFixed(4)}
          </div>
          <div className="text-xs text-slate-500 mt-1">PR-AUC: {tm.test_pr_auc.toFixed(4)} (SVM RBF)</div>
        </div>
      </div>

      {/* 3 Quick-Launch Interactive Modules */}
      <div>
        <h2 className="text-lg font-bold text-slate-900 mb-3 flex items-center gap-2">
          <Cpu className="w-5 h-5 text-blue-600" />
          Eksplorasi Modul Interaktif Exhibition
        </h2>
        <div className="grid md:grid-cols-3 gap-4">
          <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm flex flex-col justify-between hover:border-blue-300 transition">
            <div>
              <div className="w-10 h-10 rounded-xl bg-blue-50 text-blue-700 flex items-center justify-center mb-3">
                <BarChart3 className="w-5 h-5" />
              </div>
              <h3 className="font-bold text-slate-900 mb-1.5">Interactive EDA &amp; PCA Explorer</h3>
              <p className="text-sm text-slate-600 leading-relaxed">
                Pilih bebas fitur X &amp; Y pada Scatter Plot, bandingkan histogram Benign vs Malignant,
                inspeksi klaster PCA, dan telusuri Correlation Heatmap interaktif.
              </p>
            </div>
            <button
              onClick={() => onNavigate('eda')}
              className="mt-4 w-full inline-flex items-center justify-center gap-1.5 rounded-xl bg-slate-100 hover:bg-blue-50 hover:text-blue-700 text-slate-800 font-semibold py-2 text-sm transition"
            >
              Buka EDA Explorer <ArrowRight className="w-4 h-4" />
            </button>
          </div>

          <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm flex flex-col justify-between hover:border-blue-300 transition">
            <div>
              <div className="w-10 h-10 rounded-xl bg-amber-50 text-amber-700 flex items-center justify-center mb-3">
                <Sliders className="w-5 h-5" />
              </div>
              <h3 className="font-bold text-slate-900 mb-1.5">Decision Threshold Lab</h3>
              <p className="text-sm text-slate-600 leading-relaxed">
                Geser threshold klasifikasi (0.05–0.95) secara real-time untuk melihat perubahan
                Confusion Matrix, Recall, Precision, dan titik operasi aktif pada kurva ROC.
              </p>
            </div>
            <button
              onClick={() => onNavigate('threshold')}
              className="mt-4 w-full inline-flex items-center justify-center gap-1.5 rounded-xl bg-slate-100 hover:bg-amber-50 hover:text-amber-700 text-slate-800 font-semibold py-2 text-sm transition"
            >
              Buka Threshold Lab <ArrowRight className="w-4 h-4" />
            </button>
          </div>

          <div className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm flex flex-col justify-between hover:border-blue-300 transition">
            <div>
              <div className="w-10 h-10 rounded-xl bg-emerald-50 text-emerald-700 flex items-center justify-center mb-3">
                <FlaskConical className="w-5 h-5" />
              </div>
              <h3 className="font-bold text-slate-900 mb-1.5">What-If Simulator &amp; 4-Model Arena</h3>
              <p className="text-sm text-slate-600 leading-relaxed">
                Jalankan inferensi nyata pada 4 model Scikit-learn serentak di browser (SVM, LR, GB, RF)
                dengan Gauge Meter, slider What-If, dan profil deviasi Z-Score per pasien.
              </p>
            </div>
            <button
              onClick={() => onNavigate('predictor')}
              className="mt-4 w-full inline-flex items-center justify-center gap-1.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-semibold py-2 text-sm transition"
            >
              Buka Live Predictor <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>

      {/* 10-Step Anti-Data-Leakage Workflow Visual */}
      <div className="bg-white rounded-2xl p-6 border border-slate-200 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
            <ShieldCheck className="w-5 h-5 text-emerald-600" />
            Workflow End-to-End Anti Data Leakage (Sesuai RTM UNIMUS)
          </h2>
          <span className="text-xs font-semibold text-rose-700 bg-rose-50 border border-rose-200 px-3 py-1 rounded-full">
            Test set (114 sampel) dikunci sejak Tahap 02
          </span>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
          {WORKFLOW_STEPS.map((w) => (
            <div
              key={w.step}
              className="rounded-xl border border-slate-200 p-3 bg-slate-50/70 hover:bg-white hover:shadow-sm transition"
            >
              <span className={`inline-block text-[11px] font-bold text-white px-2 py-0.5 rounded-md ${w.color}`}>
                Tahap {w.step}
              </span>
              <div className="font-bold text-slate-900 text-sm mt-1.5">{w.title}</div>
              <div className="text-xs text-slate-600 mt-0.5">{w.desc}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Literature Comparison Table */}
      <div className="bg-white rounded-2xl p-6 border border-slate-200 shadow-sm">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
            <BookOpen className="w-5 h-5 text-blue-600" />
            Komparasi Hasil Eksperimen Terhadap Jurnal Peer-Reviewed (2020–2023)
          </h2>
          <button
            onClick={() => onNavigate('references')}
            className="text-xs font-semibold text-blue-600 hover:underline"
          >
            Lihat detail 5 DOI →
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left border-collapse">
            <thead>
              <tr className="bg-slate-900 text-white text-xs uppercase">
                <th className="py-2.5 px-3 rounded-tl-lg">Studi / Proyek</th>
                <th className="py-2.5 px-3">Protokol Validasi</th>
                <th className="py-2.5 px-3 text-center">Akurasi</th>
                <th className="py-2.5 px-3 rounded-tr-lg">Catatan / Referensi</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {LITERATURE_BENCHMARK.map((row, idx) => (
                <tr
                  key={idx}
                  className={row.highlight ? 'bg-blue-50/90 font-semibold text-blue-950' : 'hover:bg-slate-50'}
                >
                  <td className="py-2.5 px-3 flex items-center gap-1.5">
                    {row.highlight && <CheckCircle2 className="w-4 h-4 text-blue-600 shrink-0" />}
                    {row.study}
                  </td>
                  <td className="py-2.5 px-3 text-slate-600">{row.validation}</td>
                  <td className="py-2.5 px-3 text-center font-bold">{row.accuracy}</td>
                  <td className="py-2.5 px-3 text-xs text-slate-600">{row.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
