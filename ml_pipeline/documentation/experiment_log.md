# Experiment Log — Machine Learning Project Exhibition

## 1. Konfigurasi Global
- `random_state = 42`
- `test_size = 0.20` (455 train / 114 test, stratified)
- `cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`
- Primary scoring: `f1` (kelas positif `1 = Malignant`)

## 2. Eksperimen 1 — Ablasi Representasi Fitur (Full 30 vs SelectKBest k=15 vs PCA 95%)
```text
                       Model       Representasi  CV_F1_Mean  CV_F1_Std  CV_Recall_Mean  CV_ROCAUC_Mean  CV_Accuracy_Mean  Waktu_Detik
         Logistic Regression Full Features (30)      0.9672     0.0309          0.9588          0.9952            0.9758        1.293
         Logistic Regression SelectKBest (k=15)      0.9343     0.0530          0.9235          0.9878            0.9516        0.582
         Logistic Regression      PCA (95% Var)      0.9729     0.0363          0.9588          0.9940            0.9803        1.341
Support Vector Machine (RBF) Full Features (30)      0.9601     0.0351          0.9471          0.9942            0.9714        0.465
Support Vector Machine (RBF) SelectKBest (k=15)      0.9170     0.0621          0.8941          0.9886            0.9405        0.546
Support Vector Machine (RBF)      PCA (95% Var)      0.9605     0.0324          0.9529          0.9929            0.9714        1.276
               Random Forest Full Features (30)      0.9484     0.0491          0.9353          0.9901            0.9626        3.037
               Random Forest SelectKBest (k=15)      0.9224     0.0589          0.9176          0.9832            0.9428        2.787
               Random Forest      PCA (95% Var)      0.9369     0.0496          0.9294          0.9873            0.9536        4.374
           Gradient Boosting Full Features (30)      0.9547     0.0375          0.9471          0.9914            0.9671        5.640
           Gradient Boosting SelectKBest (k=15)      0.9153     0.0593          0.9000          0.9813            0.9385        3.619
           Gradient Boosting      PCA (95% Var)      0.9338     0.0396          0.9235          0.9886            0.9517        4.504
```

## 3. Eksperimen 2 — Baseline 10-Fold Stratified CV (4 Kandidat Model)
```text
                       Model  Train_F1_Mean  CV_F1_Mean  CV_F1_Std  Overfitting_Gap_F1  CV_Recall_Mean  CV_Recall_Std  CV_Precision_Mean  CV_ROCAUC_Mean  CV_Accuracy_Mean  Waktu_CV_Detik
         Logistic Regression         0.9831      0.9672     0.0309              0.0159          0.9588         0.0459             0.9775          0.9952            0.9758          12.357
Support Vector Machine (RBF)         0.9814      0.9601     0.0351              0.0213          0.9471         0.0718             0.9784          0.9942            0.9714           0.494
           Gradient Boosting         1.0000      0.9547     0.0375              0.0453          0.9471         0.0614             0.9645          0.9914            0.9671           3.656
               Random Forest         1.0000      0.9484     0.0491              0.0516          0.9353         0.0668             0.9635          0.9901            0.9626           2.483
```

## 4. Eksperimen 3 — Hyperparameter Tuning (GridSearchCV pada X_train)
```text
                       Model  Baseline_CV_F1  Tuned_CV_F1  Tuned_CV_F1_Std  Delta_F1  Tuned_Train_F1  Tuned_Gap_F1  Tuned_CV_Recall  Tuned_CV_Precision  Tuned_CV_ROCAUC  Tuned_CV_Accuracy  Jumlah_Kombinasi  Waktu_Tuning_Detik                                                                     Best_Params
Support Vector Machine (RBF)          0.9601       0.9730           0.0251    0.0129          0.9848        0.0118           0.9647              0.9839           0.9956             0.9803                48              28.683         {"C": 10.0, "class_weight": "balanced", "gamma": 0.01, "kernel": "rbf"}
         Logistic Regression          0.9672       0.9706           0.0321    0.0034          0.9768        0.0062           0.9706              0.9716           0.9944             0.9780                28              57.858 {"C": 0.25, "class_weight": "balanced", "penalty": "l2", "solver": "liblinear"}
           Gradient Boosting          0.9547       0.9579           0.0396    0.0032          1.0000        0.0421           0.9529              0.9654           0.9900             0.9692                 8              45.149                     {"learning_rate": 0.1, "max_depth": 2, "n_estimators": 120}
               Random Forest          0.9484       0.9540           0.0443    0.0056          1.0000        0.0460           0.9353              0.9753           0.9892             0.9670                 8              31.895            {"class_weight": "balanced", "max_depth": null, "n_estimators": 150}
```

## 5. Eksperimen 4 — Evaluasi Final Independent Test Set (114 Sampel)
- Model Final: **Support Vector Machine (RBF)**
- Accuracy: **0.9912** | Precision: **1.0000** | Recall: **0.9762**
- Specificity: **1.0000** | F1-Score: **0.9880**
- ROC-AUC: **0.9970** | PR-AUC: **0.9958**
- Confusion Matrix: `TN=72, FP=0, FN=1, TP=41`
