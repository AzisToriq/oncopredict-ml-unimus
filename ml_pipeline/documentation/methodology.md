# Dokumentasi Metodologi & Pencegahan Data Leakage

## 1. Alur Kerja End-to-End (Sesuai RTM UNIMUS)
`Data -> Stratified Train-Test Split (80/20) -> EDA -> Preprocessing (Pipeline) -> Uji Feature Selection/PCA -> Candidate Models -> 10-Fold Stratified CV -> GridSearchCV Tuning -> Independent Test Evaluation -> Final Model`

## 2. Mekanisme Anti Data Leakage
1. **Penguncian Test Set Sejak Awal:** Pembagian 80/20 (`455 Train` / `114 Test`) dengan `stratify=y, random_state=42` dijalankan sebelum transformasi statistik apa pun.
2. **Enkapsulasi `Pipeline` & `ColumnTransformer`:** `SimpleImputer(strategy="median")`, `StandardScaler()`, `SelectKBest`, dan `PCA` di-`fit` secara ketat hanya pada data training setiap fold validasi.
3. **Pemilihan Model & Hyperparameter Murni pada CV:** `X_test` dan `y_test` tidak pernah diakses selama uji ablasi, baseline CV, maupun `GridSearchCV`.

## 3. Justifikasi Metrik Evaluasi
- **Metrik Utama:** `F1-Score (Malignant)` — menyeimbangkan sensitivitas (*Recall*) dan presisi (*Precision*) pada kelas positif keganasan dengan *mild imbalance*.
- **Metrik Pendukung:** `Recall / Sensitivity` (memantau risiko klinis *False Negative*), `Precision`, `Specificity`, `ROC-AUC`, `PR-AUC`, dan `Accuracy`.
