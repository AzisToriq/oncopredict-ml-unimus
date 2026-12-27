# Dokumentasi Sumber Dataset & Lisensi

- **Nama Dataset:** Breast Cancer Wisconsin (Diagnostic) Dataset (WDBC)
- **Peneliti Asli:** Dr. William H. Wolberg, W. Nick Street, & Olvi L. Mangasarian (University of Wisconsin Hospitals, Madison, 1995)
- **Repositori Resmi:** UCI Machine Learning Repository (Dataset ID 17)
- **URL Resmi:** https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- **Akses Programatik Terverifikasi:** `sklearn.datasets.load_breast_cancer(as_frame=True)`
- **Lisensi:** CC BY 4.0 (UCI) / BSD-3-Clause (Scikit-learn)
- **Dimensi Aktual:** 569 baris × 30 fitur kontinu (`float64`) + 1 target biner (`target_malignant`)
- **Audit Kualitas:** 0 missing values, 0 duplikat, rasio kelas Benign:Malignant = 1.684 : 1
- **Konvensi Label Klinis:** `1 = Malignant` (212 sampel / 37,26%), `0 = Benign` (357 sampel / 62,74%)
- **Keterbatasan:** Sampel historis tahun 1990-an dari satu rumah sakit; tanpa variabel usia/genetik/histopatologi lanjutan; hanya untuk penelitian akademik.
