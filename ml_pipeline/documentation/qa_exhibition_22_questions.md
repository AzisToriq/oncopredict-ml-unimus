# Persiapan Tanya Jawab Dosen — Machine Learning Project Exhibition (22 Pertanyaan)

## A. Latar Belakang & Rumusan Masalah
1. **Mengapa klasifikasi tumor payudara cocok diselesaikan dengan Machine Learning?**
   Karena 30 fitur morfologi inti sel memiliki interaksi multivariat dan 21 pasangan multikolinearitas tinggi ($|r|\ge 0.90$), sehingga batas keputusan optimal tidak dapat ditangani oleh aturan ambang manual tunggal.
2. **Mengapa label bawaan Scikit-learn dibalik menjadi `1 = Malignant`?**
   Agar *Recall*, *Precision*, dan *F1-score* mengukur langsung kemampuan deteksi kanker ganas (*Malignant*) serta menjadikan *False Negative* bermakna kasus ganas yang terlewat.

## B. Dataset
3. **Apakah 569 sampel memadai untuk penelitian ini?**
   Memadai untuk algoritma tabular klasik dengan *10-Fold Stratified CV*, asalkan tidak memakai arsitektur *deep learning* berparameter masif yang rawan *overfitting*.
4. **Bagaimana penanganan *class imbalance*?**
   Rasio 62,74% : 37,26% (1,68 : 1) ditangani dengan *Stratified Split*, *StratifiedKFold*, metrik *F1/Recall/ROC-AUC*, serta pengujian `class_weight='balanced'` di `GridSearchCV` (terbukti terpilih pada SVM, LR, dan RF).
5. **Mengapa outlier (misal 65 outlier pada `area error`) tidak dibuang?**
   Nilai ekstrem merupakan karakteristik biologis sah dari tumor ganas stadium lanjut; membuangnya justru menghilangkan sinyal keganasan paling kuat.

## C. Preprocessing & Data Leakage
6. **Bagaimana menjamin nol *data leakage*?**
   *Split* 80/20 dilakukan pertama kali sebelum transformasi apa pun, dan seluruh `SimpleImputer`/`StandardScaler`/`SelectKBest`/`PCA` berada di dalam `Pipeline` yang di-`fit` hanya pada *training fold*.
7. **Mengapa `SimpleImputer` tetap dipasang padahal *missing values* = 0?**
   Sebagai pengaman defensif saat inferensi data produksi/input pengguna di aplikasi Streamlit.
8. **Mengapa `StandardScaler` hanya dipasang pada LR & SVM, bukan RF & GB?**
   LR dan SVM sensitif terhadap skala jarak/norma koefisien, sedangkan pohon keputusan bersifat *scale-invariant*.
9. **Mengapa PCA tidak dipakai di model final padahal 10 komponen menjelaskan 95% varians?**
   Uji ablasi menunjukkan PCA menurunkan *ROC-AUC* (0,9952 → 0,9940 pada LR; 0,9942 → 0,9929 pada SVM), menurunkan performa model pohon, dan menghilangkan interpretabilitas nama fitur klinis.
10. **Mengapa `SelectKBest (k=15)` justru menurunkan skor seluruh model?**
    Seleksi univariat (`f_classif`) cenderung memilih fitur ukuran yang saling redundan (`radius`, `perimeter`, `area`) dan membuang fitur komplementer seperti tekstur (`worst texture`, yang justru menjadi fitur terpenting pada *Permutation Importance* SVM!).

## D. Algoritma
11. **Mengapa memilih LR, SVM, Random Forest, dan Gradient Boosting?**
    Mewakili empat paradigma utama: linear parametrik, *maximum-margin kernel*, *bagging ensemble*, dan *boosting ensemble*.
12. **Mengapa SVM (RBF) mengungguli Random Forest dan Gradient Boosting?**
    Ruang fitur numerik kontinu 30 dimensi berukuran 455 sampel latih memiliki batas kelas yang mulus; kernel RBF membentuk batas non-linear halus dengan margin maksimum, sedangkan *tree ensemble* membentuk batas tangga ortogonal yang lebih rentan *overfit* (Train F1 = 1,0000).

## E. Cross-Validation
13. **Mengapa menggunakan 10-Fold StratifiedKFold?**
    Menjaga proporsi *Malignant* (~37,3%) seragam di setiap fold dan menyediakan 90% data latih per fold agar estimasi rendah bias namun tetap memberi 10 sampel varians stabilitas.
14. **Mengapa metrik utama CV adalah F1-Score?**
    F1 menyeimbangkan *Recall* (mencegah *False Negative*) dan *Precision* pada kelas *Malignant* di tengah *mild imbalance*.

## F. Hyperparameter Tuning
15. **Bagaimana dampak `GridSearchCV` terhadap keempat model?**
    Seluruh 4 model meningkat! Peningkatan terbesar terjadi pada **SVM (RBF)** (+0,0129: dari 0,9601 ke **0,9730**, sekaligus menurunkan Std dari 0,0351 ke **0,0251**), menyalip Logistic Regression (0,9672 → 0,9706).
16. **Mengapa kombinasi `C=10.0, gamma=0.01, class_weight='balanced'` optimal untuk SVM?**
    `gamma=0.01` menghasilkan batas kernel RBF yang lebih halus (mencegah *overfitting* lokal dibanding `gamma='scale'`), `C=10.0` memperketat penalti kesalahan margin, dan `class_weight='balanced'` mengompensasi rasio 1:1,68.
17. **Apakah test set pernah dipakai saat memilih hyperparameter?**
    Tidak pernah; 100% tuning dilakukan pada `X_train` (455 sampel).

## G. Evaluasi & Pemilihan Model Final
18. **Bagaimana hasil evaluasi *independent test set* (114 sampel)?**
    Accuracy **99,12%**, Precision **100%**, Recall **97,62%**, F1 **0,9880**, ROC-AUC **0,9970**, PR-AUC **0,9958** (`TN=72, FP=0, FN=1, TP=41`).
19. **Apakah model final mengalami *overfitting* atau *underfitting*?**
    Tidak keduanya. Pada *Learning Curve*, Train F1 = **0,9848** dan 10-Fold CV F1 = **0,9730** (*gap* hanya **0,0118**), sementara Test F1 = **0,9880** mengonfirmasi generalisasi sangat baik.
20. **Bagaimana *trade-off* antara SVM (RBF) dan Logistic Regression?**
    SVM (RBF) unggul pada CV F1 (**0,9730** vs 0,9706), ROC-AUC (**0,9956** vs 0,9944), dan stabilitas (**Std 0,0251** vs 0,0321), sedangkan Logistic Regression lebih mudah diinterpretasi secara langsung melalui koefisien linear. Karena keunggulan stabilitas dan metrik utama, SVM (RBF) dipilih sebagai model final dengan interpretabilitas didukung *Permutation Importance*.

## H. Keterbatasan & Pengembangan
21. **Bagaimana menyikapi 1 *False Negative* pada *test set*?**
    Secara klinis, *False Negative* paling berisiko. Pada pengembangan selanjutnya dapat diterapkan *threshold tuning* (< 0,50) berbasis kurva *Precision-Recall* untuk menaikkan Recall mendekati 100% dengan sedikit tambahan pemeriksaan konfirmasi.
22. **Mengapa prototipe ini belum siap dipakai langsung untuk diagnosis medis mandiri?**
    Karena keterbatasan sampel historis satu rumah sakit (569 pasien, tahun 1995), ketiadaan validasi klinis eksternal prospektif, serta tidak adanya data demografis/genetik pasien.
