import React, { useState } from 'react';
import {
  Activity,
  BarChart3,
  BookOpen,
  Code2,
  FileSpreadsheet,
  Home,
  Menu,
  Sliders,
  Target,
  X,
} from 'lucide-react';
import appData from './data/appData.json';
import WelcomeTab from './components/WelcomeTab';
import EdaTab from './components/EdaTab';
import ThresholdLabTab from './components/ThresholdLabTab';
import PredictorTab from './components/PredictorTab';
import BatchTab from './components/BatchTab';
import NotebookTab from './components/NotebookTab';
import ReferencesTab from './components/ReferencesTab';

const NAV_ITEMS = [
  { id: 'welcome', label: 'Welcome & Overview', icon: Home },
  { id: 'eda', label: 'Interactive EDA Explorer', icon: BarChart3 },
  { id: 'threshold', label: 'Model & Threshold Lab', icon: Sliders },
  { id: 'predictor', label: 'Live Predictor & Arena', icon: Target },
  { id: 'batch', label: 'Batch Prediction (CSV)', icon: FileSpreadsheet },
  { id: 'notebook', label: 'Notebook (.ipynb) & Code', icon: Code2 },
  { id: 'references', label: 'Jurnal & Disclaimer', icon: BookOpen },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('welcome');
  const [mobileOpen, setMobileOpen] = useState(false);

  const handleNav = (id) => {
    setActiveTab(id);
    setMobileOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col lg:flex-row">
      {/* Mobile Header */}
      <header className="lg:hidden bg-slate-950 text-white px-4 py-3 flex items-center justify-between sticky top-0 z-30 shadow-md">
        <div className="flex items-center gap-2 font-extrabold text-base">
          <Activity className="w-5 h-5 text-sky-400" />
          OncoPredict ML
        </div>
        <button
          onClick={() => setMobileOpen(!mobileOpen)}
          className="p-1.5 rounded-lg bg-white/10 hover:bg-white/20"
          aria-label="Toggle menu"
        >
          {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
        </button>
      </header>

      {/* Sidebar */}
      <aside
        className={`${
          mobileOpen ? 'fixed inset-y-0 left-0 z-40 block' : 'hidden'
        } lg:block lg:sticky lg:top-0 lg:h-screen w-72 shrink-0 bg-slate-950 text-slate-100 flex flex-col justify-between p-5 border-r border-slate-800 overflow-y-auto`}
      >
        <div>
          {/* Branding Card */}
          <div className="rounded-2xl bg-gradient-to-br from-slate-900 to-blue-950 border border-slate-700/80 p-4 mb-6">
            <div className="text-[10px] font-bold tracking-widest uppercase text-sky-400">
              ML Project Exhibition
            </div>
            <div className="flex items-center gap-2 text-lg font-extrabold text-white mt-1">
              <Activity className="w-5 h-5 text-sky-400" />
              OncoPredict WDBC
            </div>
            <div className="mt-3 pt-3 border-t border-slate-700/70 text-xs text-slate-300 space-y-0.5">
              <div className="font-bold text-white">Azis Toriq Maulana</div>
              <div>
                NIM: <span className="font-mono text-sky-300">C2C023180</span>
              </div>
              <div className="text-slate-400">S1 Informatika — FIKOMDIGI</div>
              <div className="text-slate-400">Universitas Muhammadiyah Semarang</div>
            </div>
          </div>

          {/* Nav Menu */}
          <nav className="space-y-1.5">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => handleNav(item.id)}
                  className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-semibold transition ${
                    isActive
                      ? 'bg-blue-600 text-white shadow-md shadow-blue-600/30'
                      : 'text-slate-300 hover:bg-slate-900 hover:text-white'
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" />
                  <span className="truncate">{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        {/* Footer Model Badge */}
        <div className="mt-6 pt-4 border-t border-slate-800 text-[11px] text-slate-400 space-y-1">
          <div>
            <strong className="text-slate-200">Model Final:</strong> SVM (RBF)
          </div>
          <div>
            <strong className="text-slate-200">Test Accuracy:</strong> 99.12% (n=114)
          </div>
          <div>
            <strong className="text-slate-200">Stack:</strong> .ipynb + Pure JS (Vercel)
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 p-4 sm:p-7 lg:p-8 max-w-7xl mx-auto w-full">
        {activeTab === 'welcome' && <WelcomeTab appData={appData} onNavigate={handleNav} />}
        {activeTab === 'eda' && <EdaTab appData={appData} />}
        {activeTab === 'threshold' && <ThresholdLabTab appData={appData} />}
        {activeTab === 'predictor' && <PredictorTab appData={appData} />}
        {activeTab === 'batch' && <BatchTab appData={appData} />}
        {activeTab === 'notebook' && <NotebookTab onNavigate={handleNav} />}
        {activeTab === 'references' && <ReferencesTab />}
      </main>
    </div>
  );
}
