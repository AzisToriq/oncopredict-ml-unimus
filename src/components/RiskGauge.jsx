import React from 'react';

export default function RiskGauge({ probability, threshold = 0.5 }) {
  const pct = Math.min(Math.max(probability * 100, 0), 100);
  const thrPct = Math.min(Math.max(threshold * 100, 0), 100);
  const isMalignant = probability >= threshold;

  const radius = 90;
  const cx = 120;
  const cy = 112;
  const circumference = Math.PI * radius;
  const strokeDashoffset = circumference * (1 - pct / 100);

  // Threshold needle angle (from 180 deg left to 0 deg right)
  const thrAngleRad = Math.PI * (1 - thrPct / 100);
  const x1 = cx + (radius - 13) * Math.cos(thrAngleRad);
  const y1 = cy - (radius - 13) * Math.sin(thrAngleRad);
  const x2 = cx + (radius + 13) * Math.cos(thrAngleRad);
  const y2 = cy - (radius + 13) * Math.sin(thrAngleRad);

  const barColor = isMalignant ? '#dc2626' : pct >= 25 ? '#d97706' : '#16a34a';

  return (
    <div className="flex flex-col items-center justify-center p-4 bg-white rounded-2xl border border-slate-200 shadow-sm h-full">
      <div className="text-sm font-semibold text-slate-700 mb-1">
        Skor Risiko Keganasan (SVM RBF)
      </div>
      <svg viewBox="0 0 240 138" className="w-full max-w-[260px]">
        {/* Background track */}
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke="#e2e8f0"
          strokeWidth="18"
          strokeLinecap="round"
        />
        {/* Active progress arc */}
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke={barColor}
          strokeWidth="18"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={strokeDashoffset}
          style={{ transition: 'stroke-dashoffset 0.35s ease, stroke 0.3s ease' }}
        />
        {/* Threshold marker */}
        <line
          x1={x1}
          y1={y1}
          x2={x2}
          y2={y2}
          stroke="#0f172a"
          strokeWidth="3.2"
          strokeLinecap="round"
        />
        {/* Labels */}
        <text x="24" y="130" className="fill-slate-400 text-[10px] font-medium">0%</text>
        <text x="198" y="130" className="fill-slate-400 text-[10px] font-medium">100%</text>
        <text
          x={cx}
          y={cy - 18}
          textAnchor="middle"
          className="text-[30px] font-extrabold"
          fill={barColor}
        >
          {pct.toFixed(1)}%
        </text>
        <text
          x={cx}
          y={cy + 4}
          textAnchor="middle"
          className="fill-slate-500 text-[11px] font-medium"
        >
          Threshold τ = {threshold.toFixed(2)} ({thrPct.toFixed(0)}%)
        </text>
      </svg>
      <div
        className={`mt-1 px-3 py-1 rounded-full text-xs font-semibold ${
          isMalignant
            ? 'bg-red-50 text-red-700 border border-red-200'
            : 'bg-emerald-50 text-emerald-700 border border-emerald-200'
        }`}
      >
        {isMalignant ? 'Prediksi: Malignant (Ganas)' : 'Prediksi: Benign (Jinak)'}
      </div>
    </div>
  );
}
