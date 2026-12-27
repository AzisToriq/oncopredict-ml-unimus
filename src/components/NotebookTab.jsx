import React, { useMemo, useState } from 'react';
import {
  ArrowRight,
  Check,
  CheckCircle2,
  Code2,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  FileCode2,
  Layers,
  Play,
  Search,
  Terminal,
} from 'lucide-react';
import notebookData from '../data/notebookData.json';

const GITHUB_ML_URL = 'https://github.com/AzisToriq/oncopredict-ml-unimus/tree/main/ml_pipeline';
const COLAB_URL =
  'https://colab.research.google.com/github/AzisToriq/oncopredict-ml-unimus/blob/main/ml_pipeline/notebooks/machine_learning_project.ipynb';

function renderMarkdownSimple(text) {
  const lines = text.split('\n');
  return lines.map((line, idx) => {
    const trimmed = line.trim();
    if (!trimmed) return <div key={idx} className="h-1.5" />;
    if (trimmed === '---') return <hr key={idx} className="my-2 border-slate-200" />;
    if (trimmed.startsWith('# ')) {
      return (
        <h3 key={idx} className="text-lg font-extrabold text-slate-900 mt-1">
          {trimmed.slice(2)}
        </h3>
      );
    }
    if (trimmed.startsWith('## ')) {
      return (
        <h4 key={idx} className="text-base font-extrabold text-blue-900 mt-1">
          {trimmed.slice(3)}
        </h4>
      );
    }
    if (trimmed.startsWith('- ') || /^\d+\.\s/.test(trimmed)) {
      const content = trimmed.replace(/^-\s+|^\d+\.\s+/, '');
      const parts = content.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
      return (
        <div key={idx} className="flex items-start gap-2 text-sm text-slate-700 leading-relaxed pl-1">
          <span className="text-blue-600 font-bold mt-0.5">•</span>
          <span>
            {parts.map((p, pi) => {
              if (p.startsWith('**') && p.endsWith('**')) {
                return <strong key={pi} className="text-slate-900">{p.slice(2, -2)}</strong>;
              }
              if (p.startsWith('`') && p.endsWith('`')) {
                return (
                  <code key={pi} className="px-1.5 py-0.5 rounded bg-slate-100 text-blue-800 font-mono text-xs">
                    {p.slice(1, -1)}
                  </code>
                );
              }
              return <React.Fragment key={pi}>{p}</React.Fragment>;
            })}
          </span>
        </div>
      );
    }
    const parts = trimmed.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
    return (
      <p key={idx} className="text-sm text-slate-700 leading-relaxed">
        {parts.map((p, pi) => {
          if (p.startsWith('**') && p.endsWith('**')) {
            return <strong key={pi} className="text-slate-900">{p.slice(2, -2)}</strong>;
          }
          if (p.startsWith('`') && p.endsWith('`')) {
            return (
              <code key={pi} className="px-1.5 py-0.5 rounded bg-slate-100 text-blue-800 font-mono text-xs">
                {p.slice(1, -1)}
              </code>
            );
          }
          return <React.Fragment key={pi}>{p}</React.Fragment>;
        })}
      </p>
    );
  });
}

export default function NotebookTab({ onNavigate }) {
  const [filterType, setFilterType] = useState('all');
  const [query, setQuery] = useState('');
  const [copiedId, setCopiedId] = useState(null);

  const filteredCells = useMemo(() => {
    const q = query.trim().toLowerCase();
    return notebookData.cells.filter((cell) => {
      if (filterType !== 'all' && cell.type !== filterType) return false;
      if (!q) return true;
      return (
        cell.source.toLowerCase().includes(q) ||
        (cell.output && cell.output.toLowerCase().includes(q))
      );
    });
  }, [filterType, query]);

  const handleCopy = (cellIdx, code) => {
    if (navigator.clipboard) {
      navigator.clipboard.writeText(code);
      setCopiedId(cellIdx);
      setTimeout(() => setCopiedId(null), 1800);
    }
  };

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <div className="rounded-3xl bg-gradient-to-br from-slate-950 via-slate-900 to-blue-950 text-white p-6 sm:p-8 shadow-xl border border-slate-800">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-sky-500/15 border border-sky-400/30 text-sky-300 text-xs font-bold tracking-wide uppercase mb-4">
          <FileCode2 className="w-3.5 h-3.5" />
          Full-Stack ML Integration — Python (.ipynb) ↔ React Pure JS Engine
        </div>
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight leading-tight">
          Implementasi Jupyter Notebook &amp; Pipeline Scikit-learn Asli
        </h1>
        <p className="text-slate-300 text-sm sm:text-base mt-2.5 max-w-3xl leading-relaxed">
          Aplikasi web ini <strong className="text-white">bukan sekadar tampilan statis</strong>. Seluruh bobot
          matematis 4 model ter-tuning (SVM RBF, Logistic Regression, Gradient Boosting, &amp; Random Forest)
          dilatih langsung pada{' '}
          <code className="px-1.5 py-0.5 rounded bg-white/10 text-sky-300 text-xs">
            ml_pipeline/notebooks/machine_learning_project.ipynb
          </code>{' '}
          lalu diekspor via{' '}
          <code className="px-1.5 py-0.5 rounded bg-white/10 text-emerald-300 text-xs">
            ml_pipeline/export_to_web.py
          </code>{' '}
          ke browser dengan paritas 114/114 kelas identik terhadap Scikit-learn.
        </p>

        {/* Action Buttons */}
        <div className="flex flex-wrap gap-3 mt-6">
          <a
            href="/downloads/machine_learning_project.ipynb"
            download="machine_learning_project_Azis_C2C023180.ipynb"
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-white text-sm font-bold shadow-lg shadow-blue-600/30 transition"
          >
            <Download className="w-4 h-4" />
            Unduh Notebook (.ipynb)
          </a>
          <a
            href={COLAB_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 text-sm font-bold transition"
          >
            <Play className="w-4 h-4" />
            Jalankan Live di Google Colab
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
          <a
            href={GITHUB_ML_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-white/10 hover:bg-white/20 text-white border border-white/15 text-sm font-semibold transition"
          >
            <Code2 className="w-4 h-4" />
            Lihat Folder ml_pipeline/ di GitHub
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>
      </div>

      {/* End-to-End Integration Architecture Bridge */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
          <div className="flex items-center gap-2">
            <Layers className="w-5 h-5 text-blue-600" />
            <h2 className="text-base font-extrabold text-slate-900">
              Alur Kolaborasi Python (.ipynb) → Browser Inference Engine
            </h2>
          </div>
          {onNavigate && (
            <button
              onClick={() => onNavigate('predictor')}
              className="inline-flex items-center gap-1.5 text-xs font-bold text-blue-600 hover:text-blue-700"
            >
              Uji Bobot Hasil Ekspor di Live Predictor
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
          {[
            {
              step: '01',
              title: 'Jupyter & Scikit-learn',
              file: 'ml_pipeline/notebooks/machine_learning_project.ipynb',
              desc: 'Stratified split 80/20, uji ablasi fitur, 10-Fold CV, & GridSearchCV 4 model.',
              badge: 'bg-blue-50 text-blue-700 border-blue-200',
            },
            {
              step: '02',
              title: 'Python → Web Bridge',
              file: 'ml_pipeline/export_to_web.py',
              desc: 'Ekstrak 60 Support Vectors SVM + Platt, 30 Koef LR, 120 Tree GB, & 150 Tree RF.',
              badge: 'bg-amber-50 text-amber-700 border-amber-200',
            },
            {
              step: '03',
              title: 'Serialized Model Weights',
              file: 'src/data/mlModels.json',
              desc: 'Bobot asli terverifikasi paritas matematis melawan Scikit-learn pada 114 test set.',
              badge: 'bg-emerald-50 text-emerald-700 border-emerald-200',
            },
            {
              step: '04',
              title: 'Pure JS Live Inference',
              file: 'src/ml/inferenceEngine.js',
              desc: 'Menghitung prediksi 4 model real-time langsung di browser Vercel tanpa backend.',
              badge: 'bg-violet-50 text-violet-700 border-violet-200',
            },
          ].map((item) => (
            <div
              key={item.step}
              className="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 flex flex-col justify-between"
            >
              <div>
                <span className={`inline-block text-[10px] font-extrabold px-2 py-0.5 rounded-full border ${item.badge}`}>
                  TAHAP {item.step}
                </span>
                <div className="font-bold text-sm text-slate-900 mt-2">{item.title}</div>
                <code className="block text-[11px] font-mono text-blue-700 mt-1 break-all">{item.file}</code>
              </div>
              <p className="text-xs text-slate-600 mt-2 leading-relaxed">{item.desc}</p>
            </div>
          ))}
        </div>

        {/* Parity Verified Strip */}
        <div className="mt-4 rounded-xl bg-emerald-50 border border-emerald-200 px-4 py-2.5 flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-emerald-900">
          <span className="inline-flex items-center gap-1.5 font-extrabold">
            <CheckCircle2 className="w-4 h-4 text-emerald-600" />
            Paritas Terverifikasi (n=114):
          </span>
          <span>SVM RBF: <strong>114/114 identik</strong> (AUC 0.9970)</span>
          <span>LR: <strong>0.00e+00 diff</strong></span>
          <span>RF (150 trees): <strong>0.00e+00 diff</strong></span>
          <span>GB (120 trees): <strong>7.49e-08 diff</strong></span>
        </div>
      </div>

      {/* Interactive Notebook Filter & Search Bar */}
      <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {[
            { id: 'all', label: `Semua Sel (${notebookData.total_cells})` },
            { id: 'code', label: `Kode Python & Output (${notebookData.code_cells})` },
            { id: 'markdown', label: `Dokumentasi (${notebookData.markdown_cells})` },
          ].map((tab) => (
            <button
              key={tab.id}
              onClick={() => setFilterType(tab.id)}
              className={`px-3.5 py-1.5 rounded-lg text-xs font-bold transition ${
                filterType === tab.id
                  ? 'bg-slate-900 text-white shadow-sm'
                  : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="relative w-full md:w-72">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Cari kode (mis. GridSearchCV, PCA)..."
            className="w-full pl-9 pr-3 py-1.5 rounded-lg border border-slate-300 text-xs text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
        </div>
      </div>

      {/* Notebook Cells Stream */}
      <div className="space-y-4">
        {filteredCells.map((cell) => {
          if (cell.type === 'markdown') {
            return (
              <div
                key={cell.index}
                className="bg-white rounded-2xl border border-slate-200 px-5 py-4 shadow-sm"
              >
                <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1.5">
                  Cell #{cell.index} • Markdown
                </div>
                <div className="space-y-1">{renderMarkdownSimple(cell.source)}</div>
              </div>
            );
          }

          return (
            <div
              key={cell.index}
              className="rounded-2xl border border-slate-800 bg-slate-950 overflow-hidden shadow-md"
            >
              {/* Code Header */}
              <div className="flex items-center justify-between px-4 py-2 bg-slate-900 border-b border-slate-800">
                <div className="flex items-center gap-2 text-xs font-mono text-sky-400">
                  <Cpu className="w-3.5 h-3.5" />
                  <span>In [{cell.execution_count ?? ' '}]:</span>
                  <span className="text-slate-500">Python 3 • Scikit-learn</span>
                </div>
                <button
                  onClick={() => handleCopy(cell.index, cell.source)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 text-[11px] font-semibold transition"
                >
                  {copiedId === cell.index ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-400" />
                      Tersalin
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      Salin Kode
                    </>
                  )}
                </button>
              </div>

              {/* Python Code */}
              <pre className="p-4 text-xs font-mono text-slate-100 overflow-x-auto leading-relaxed">
                <code>{cell.source}</code>
              </pre>

              {/* Real Execution Output */}
              {cell.output && (
                <div className="border-t border-slate-800 bg-slate-900/90 px-4 py-3">
                  <div className="flex items-center gap-1.5 text-[11px] font-mono text-emerald-400 font-bold mb-1.5">
                    <Terminal className="w-3.5 h-3.5" />
                    <span>Out [{cell.execution_count ?? ' '}] — Hasil Eksekusi Aktual:</span>
                  </div>
                  <pre className="text-[11px] font-mono text-emerald-200/90 overflow-x-auto leading-relaxed whitespace-pre">
                    {cell.output}
                  </pre>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
