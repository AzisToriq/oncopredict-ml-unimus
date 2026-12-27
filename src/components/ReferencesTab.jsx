import React from 'react';
import { AlertTriangle, BookOpen, ExternalLink, ShieldAlert } from 'lucide-react';

const PAPERS = [
  {
    authors: 'Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993)',
    title: 'Nuclear feature extraction for breast tumor diagnosis',
    venue: 'IS&T/SPIE Electronic Imaging, 1905, 861–870',
    doi: null,
    url: 'https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic',
    finding: 'Memperkenalkan ekstraksi 30 fitur morfologi inti sel FNA yang menjadi fondasi dataset WDBC (UCI ID 17).',
  },
  {
    authors: 'Islam, M. M., Haque, M. R., Iqbal, H., Hasan, M. M., Hasan, M., & Kabir, M. N. (2020)',
    title: 'Breast cancer prediction: A comparative study using machine learning techniques',
    venue: 'SN Computer Science (Springer), 1(5), 290',
    doi: '10.1007/s42979-020-00305-w',
    url: 'https://doi.org/10.1007/s42979-020-00305-w',
    finding: 'Komparasi SVM, KNN, RF, ANN, & LR dengan 10-fold CV pada WDBC; SVM meraih akurasi 97,14% & F1 0,9777.',
  },
  {
    authors: 'Ozer, M. E., Sarica, P. O., & Arga, K. Y. (2020)',
    title: 'New machine learning applications to accelerate personalized medicine in breast cancer: Rise of the support vector machines',
    venue: 'OMICS: A Journal of Integrative Biology, 24(5), 241–246',
    doi: '10.1089/omi.2020.0001',
    url: 'https://doi.org/10.1089/omi.2020.0001',
    finding: 'Menegaskan stabilitas & keunggulan Support Vector Machine (SVM) pada kedokteran presisi kanker payudara.',
  },
  {
    authors: 'Naji, M. A., El Filali, S., Aarika, K., Benlahmar, E. H., Abdelouhahid, R. A., & Debauche, O. (2021)',
    title: 'Machine learning algorithms for breast cancer prediction and diagnosis',
    venue: 'Procedia Computer Science (Elsevier), 191, 487–492',
    doi: '10.1016/j.procs.2021.07.062',
    url: 'https://doi.org/10.1016/j.procs.2021.07.062',
    finding: 'Membandingkan 5 algoritma ML Scikit-learn pada WDBC; SVM menempati peringkat #1 (Akurasi 97,20%, Precision 97,50%).',
  },
  {
    authors: 'Uddin, K. M. M., Biswas, N., Rikta, S. T., & Dey, S. K. (2023)',
    title: 'Machine learning-based diagnosis of breast cancer utilizing feature optimization technique',
    venue: 'Computer Methods and Programs in Biomedicine Update (Elsevier), 3, 100098',
    doi: '10.1016/j.cmpbup.2023.100098',
    url: 'https://doi.org/10.1016/j.cmpbup.2023.100098',
    finding: 'Optimasi fitur + klasifikasi ML pada WDBC (98,77%) sekaligus membangun prototipe web pendukung skrining klinis.',
  },
];

export default function ReferencesTab() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold text-slate-900">
          Referensi Jurnal Ilmiah, Metodologi, &amp; Disclaimer Klinis
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          Daftar publikasi <em>peer-reviewed</em> terverifikasi ber-DOI asli dan keterbatasan ilmiah proyek.
        </p>
      </div>

      {/* Warning Disclaimer */}
      <div className="rounded-2xl bg-amber-50 border border-amber-300 p-5 flex gap-3.5 items-start">
        <AlertTriangle className="w-6 h-6 text-amber-600 shrink-0 mt-0.5" />
        <div className="text-sm text-amber-950 leading-relaxed">
          <div className="font-bold text-base mb-1">Disclaimer Klinis Penting</div>
          Aplikasi <strong>OncoPredict</strong> dikembangkan oleh <strong>Azis Toriq Maulana (NIM: C2C023180)</strong>{' '}
          semata-mata sebagai prototipe akademik untuk <em>Machine Learning Project Exhibition</em> Mata Kuliah
          Pembelajaran Mesin (S1 Informatika, FIKOMDIGI, Universitas Muhammadiyah Semarang) dan{' '}
          <strong>TIDAK boleh digunakan sebagai pengganti diagnosis dokter spesialis patologi/onkologi</strong>.
        </div>
      </div>

      {/* Papers list */}
      <div className="bg-white rounded-2xl p-6 border border-slate-200 shadow-sm space-y-4">
        <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
          <BookOpen className="w-5 h-5 text-blue-600" />
          5 Referensi Jurnal Peer-Reviewed Terkait (WDBC)
        </h2>
        <div className="space-y-3">
          {PAPERS.map((p, idx) => (
            <div key={idx} className="rounded-xl border border-slate-200 p-4 hover:border-blue-300 transition bg-slate-50/50">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="text-xs font-bold text-blue-700">{p.authors}</div>
                  <div className="font-bold text-slate-900 text-sm mt-0.5">{p.title}</div>
                  <div className="text-xs text-slate-500 mt-0.5">{p.venue}</div>
                </div>
                <a
                  href={p.url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-xs font-semibold text-blue-700 bg-blue-50 hover:bg-blue-100 border border-blue-200 px-3 py-1 rounded-lg shrink-0"
                >
                  {p.doi ? `DOI: ${p.doi}` : 'UCI Dataset'}
                  <ExternalLink className="w-3 h-3" />
                </a>
              </div>
              <p className="text-xs text-slate-700 mt-2 leading-relaxed">{p.finding}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Limitations */}
      <div className="bg-white rounded-2xl p-6 border border-slate-200 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2 mb-3">
          <ShieldAlert className="w-5 h-5 text-rose-600" />
          Keterbatasan Penelitian &amp; Rekomendasi Lanjutan
        </h2>
        <ul className="space-y-2 text-sm text-slate-700 list-disc pl-5">
          <li><strong>Ukuran &amp; Era Dataset:</strong> Dilatih pada 569 kasus historis University of Wisconsin Hospitals (1995), berpotensi mengalami <em>distribution shift</em> pada alat pencitraan modern.</li>
          <li><strong>Ketiadaan Variabel Klinis Tambahan:</strong> Belum mencakup usia pasien, faktor genetik (BRCA1/2), kepadatan payudara, maupun hasil mamografi.</li>
          <li><strong>Mitigasi 1 False Negative:</strong> Pada evaluasi test set standar (&tau; = 0.50), masih terdapat 1 kasus ganas yang terprediksi jinak; pengguna dapat mengeksplorasi penurunan threshold pada <strong>Decision Threshold Lab</strong>.</li>
          <li><strong>Pengembangan Lanjutan:</strong> Validasi eksternal multi-rumah sakit, Nested Cross-Validation, kalibrasi probabilitas Isotonic, serta explainability lokal (SHAP).</li>
        </ul>
      </div>
    </div>
  );
}
