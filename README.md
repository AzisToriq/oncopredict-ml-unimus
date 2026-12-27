# OncoPredict — Full-Stack Machine Learning Project Exhibition (UNIMUS)
## Klasifikasi Keganasan Tumor Payudara (*Breast Cancer Wisconsin Diagnostic*)

[![Live Demo Vercel](https://img.shields.io/badge/Live%20Web%20Demo-Vercel-000000?style=for-the-badge&logo=vercel)](https://oncopredict-ml-unimus.vercel.app/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AzisToriq/oncopredict-ml-unimus/blob/main/ml_pipeline/notebooks/machine_learning_project.ipynb)

- **Pengembang (Proyek Individu):** Azis Toriq Maulana (`C2C023180`, Kelas E)
- **Program Studi:** S1 Informatika, FIKOMDIGI, Universitas Muhammadiyah Semarang (TA 2026/2027)
- **Mata Kuliah:** Pembelajaran Mesin (`IF2370013`) — **Dosen:** Muhammad Sam'an, S.Si., M.Mat., Ph.D.
- **Live Web App:** https://oncopredict-ml-unimus.vercel.app/

---

## Arsitektur Full-Stack Monorepo (Python `.ipynb` ↔ React Pure JS)

Repositori ini menyatukan **pipeline pelatihan Machine Learning Python (`.ipynb` + Scikit-learn)** dan **aplikasi web interaktif React/Vercel** dalam satu kesatuan:

```text
oncopredict-ml-unimus/
├── ml_pipeline/                          # Backend Pelatihan ML Python (Runnable)
│   ├── notebooks/
│   │   └── machine_learning_project.ipynb # Jupyter Notebook 21 Bagian + Output Aktual
│   ├── src/                              # Modul modular anti data leakage (Pipeline)
│   │   ├── data_loader.py
│   │   ├── preprocessing.py
│   │   ├── eda.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── predict.py
│   ├── run_pipeline.py                   # Eksekusi penuh pelatihan -> evaluasi final
│   ├── export_to_web.py                  # Jembatan ekspor bobot 4 model -> src/data/mlModels.json
│   ├── models/                           # Artefak .joblib terlatih (SVM RBF, LR, GB, RF)
│   ├── data/                             # Raw & Stratified 80/20 Train-Test CSV
│   └── outputs/                          # Metrik JSON/CSV & Classification Report
├── src/                                  # Frontend Web Interaktif (React 18 + Vite + Tailwind)
│   ├── ml/inferenceEngine.js             # Mesin inferensi 4 model Pure JS (paritas 114/114!)
│   ├── data/mlModels.json                # Bobot matematis asli hasil export_to_web.py
│   ├── data/notebookData.json            # Isi sel .ipynb untuk Tab Notebook Viewer di Web
│   └── components/                       # 7 Tab: Welcome, EDA, Threshold Lab, Predictor, Batch, Notebook, Jurnal
├── public/downloads/                     # File .ipynb siap unduh langsung dari web Vercel
└── vercel.json                           # Konfigurasi auto-deploy Vercel
```

---

## Cara Menjalankan

### 1. Reproduksi Pelatihan Python & Sinkronisasi ke Web
```bash
pip install -r ml_pipeline/requirements.txt
cd ml_pipeline && python run_pipeline.py && cd ..
python ml_pipeline/export_to_web.py
```
Atau buka langsung **`ml_pipeline/notebooks/machine_learning_project.ipynb`** di Jupyter Notebook / VS Code / Google Colab.

### 2. Menjalankan Aplikasi Web React Lokal
```bash
npm install
npm run dev
```

### 3. Deploy ke Vercel
Cukup `git push` seluruh isi folder ini ke GitHub (`AzisToriq/oncopredict-ml-unimus`) — Vercel akan otomatis mendeteksi Vite di root dan mem-build ulang tanpa perlu konfigurasi tambahan.
