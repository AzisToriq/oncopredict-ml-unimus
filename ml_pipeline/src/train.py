"""
Modul pelatihan, ablasi representasi fitur, 10-Fold Stratified CV, dan GridSearchCV.
SELURUH proses pelatihan dan pemilihan hyperparameter dilakukan HANYA pada X_train/y_train.
Catatan efisiensi: Pada CV & GridSearchCV untuk SVM digunakan probability=False agar tidak
menjalankan 5-fold Platt scaling internal berulang kali; jika SVM terpilih sebagai model final,
model di-refit ulang dengan probability=True agar mendukung estimasi probabilitas.
"""

import os
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from src.preprocessing import build_model_pipeline

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")


def get_candidate_models(random_state: int = 42) -> dict:
    """Mengembalikan 4 kandidat algoritma klasifikasi dengan paradigma berbeda."""
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=2000, random_state=random_state),
            "scaler": "standard",
        },
        "Support Vector Machine (RBF)": {
            "estimator": SVC(kernel="rbf", probability=False, random_state=random_state),
            "scaler": "standard",
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(n_estimators=100, random_state=random_state),
            "scaler": "none",
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingClassifier(random_state=random_state),
            "scaler": "none",
        },
    }


def get_tuning_configs(random_state: int = 42) -> dict:
    """Ruang pencarian GridSearchCV yang terfokus, ilmiah, dan cepat."""
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=2000, random_state=random_state),
            "scaler": "standard",
            "param_grid": {
                "classifier__solver": ["liblinear"],
                "classifier__penalty": ["l1", "l2"],
                "classifier__C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Support Vector Machine (RBF)": {
            "estimator": SVC(probability=False, random_state=random_state),
            "scaler": "standard",
            "param_grid": [
                {
                    "classifier__kernel": ["rbf"],
                    "classifier__C": [0.5, 1.0, 2.0, 5.0, 10.0],
                    "classifier__gamma": ["scale", 0.01, 0.03, 0.05],
                    "classifier__class_weight": [None, "balanced"],
                },
                {
                    "classifier__kernel": ["linear"],
                    "classifier__C": [0.1, 0.5, 1.0, 5.0],
                    "classifier__class_weight": [None, "balanced"],
                },
            ],
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=random_state),
            "scaler": "none",
            "param_grid": {
                "classifier__n_estimators": [100, 150],
                "classifier__max_depth": [None, 8],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingClassifier(random_state=random_state),
            "scaler": "none",
            "param_grid": {
                "classifier__n_estimators": [80, 120],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [2, 3],
            },
        },
    }


def run_feature_representation_experiment(
    X_train: pd.DataFrame, y_train: pd.Series, feature_cols: list,
    cv: StratifiedKFold, metrics_dir: str,
) -> pd.DataFrame:
    """Uji empiris: Full 30 Fitur vs SelectKBest (k=15) vs PCA (95% varians)."""
    candidates = get_candidate_models()
    methods = [
        ("Full Features (30)", "none"),
        ("SelectKBest (k=15)", "select_kbest"),
        ("PCA (95% Var)", "pca"),
    ]
    rows = []
    for model_name, cfg in candidates.items():
        for method_label, method_key in methods:
            scaler = "standard" if (method_key == "pca" or cfg["scaler"] == "standard") else "none"
            pipe = build_model_pipeline(
                feature_cols=feature_cols, estimator=cfg["estimator"],
                scaler_type=scaler, reduction_method=method_key, k_features=15, pca_variance=0.95,
            )
            t0 = time.perf_counter()
            res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["f1", "recall", "roc_auc", "accuracy"], n_jobs=1)
            elapsed = time.perf_counter() - t0
            rows.append({
                "Model": model_name,
                "Representasi": method_label,
                "CV_F1_Mean": round(float(res["test_f1"].mean()), 4),
                "CV_F1_Std": round(float(res["test_f1"].std()), 4),
                "CV_Recall_Mean": round(float(res["test_recall"].mean()), 4),
                "CV_ROCAUC_Mean": round(float(res["test_roc_auc"].mean()), 4),
                "CV_Accuracy_Mean": round(float(res["test_accuracy"].mean()), 4),
                "Waktu_Detik": round(float(elapsed), 3),
            })
    df_ablation = pd.DataFrame(rows)
    df_ablation.to_csv(os.path.join(metrics_dir, "pca_ablation_results.csv"), index=False)
    return df_ablation


def run_baseline_cv(
    X_train: pd.DataFrame, y_train: pd.Series, feature_cols: list,
    cv: StratifiedKFold, metrics_dir: str, figures_dir: str,
):
    """Menjalankan 10-Fold Stratified CV pada 4 kandidat model baseline."""
    candidates = get_candidate_models()
    scoring = {"f1": "f1", "recall": "recall", "precision": "precision", "roc_auc": "roc_auc", "accuracy": "accuracy"}
    summary_rows, fold_rows = [], []

    for model_name, cfg in candidates.items():
        pipe = build_model_pipeline(feature_cols=feature_cols, estimator=cfg["estimator"], scaler_type=cfg["scaler"])
        t0 = time.perf_counter()
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, return_train_score=True, n_jobs=1)
        elapsed = time.perf_counter() - t0
        train_f1_mean, val_f1_mean = float(cv_res["train_f1"].mean()), float(cv_res["test_f1"].mean())

        summary_rows.append({
            "Model": model_name,
            "Train_F1_Mean": round(train_f1_mean, 4),
            "CV_F1_Mean": round(val_f1_mean, 4),
            "CV_F1_Std": round(float(cv_res["test_f1"].std()), 4),
            "Overfitting_Gap_F1": round(train_f1_mean - val_f1_mean, 4),
            "CV_Recall_Mean": round(float(cv_res["test_recall"].mean()), 4),
            "CV_Recall_Std": round(float(cv_res["test_recall"].std()), 4),
            "CV_Precision_Mean": round(float(cv_res["test_precision"].mean()), 4),
            "CV_ROCAUC_Mean": round(float(cv_res["test_roc_auc"].mean()), 4),
            "CV_Accuracy_Mean": round(float(cv_res["test_accuracy"].mean()), 4),
            "Waktu_CV_Detik": round(float(elapsed), 3),
        })
        for fold_idx in range(cv.get_n_splits()):
            fold_rows.append({
                "Model": model_name, "Fold": fold_idx + 1,
                "F1": round(float(cv_res["test_f1"][fold_idx]), 4),
                "Recall": round(float(cv_res["test_recall"][fold_idx]), 4),
                "Precision": round(float(cv_res["test_precision"][fold_idx]), 4),
                "ROC_AUC": round(float(cv_res["test_roc_auc"][fold_idx]), 4),
                "Accuracy": round(float(cv_res["test_accuracy"][fold_idx]), 4),
            })

    df_summary = pd.DataFrame(summary_rows).sort_values("CV_F1_Mean", ascending=False).reset_index(drop=True)
    df_folds = pd.DataFrame(fold_rows)
    df_summary.to_csv(os.path.join(metrics_dir, "cv_results_summary.csv"), index=False)
    df_folds.to_csv(os.path.join(metrics_dir, "cv_fold_scores.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=160)
    order = df_summary["Model"].tolist()
    palette = ["#1A365D", "#2B6CB0", "#2F855A", "#DD6B20"]

    sns.boxplot(data=df_folds, x="Model", y="F1", order=order, palette=palette, width=0.5, ax=axes[0])
    sns.stripplot(data=df_folds, x="Model", y="F1", order=order, color="#1A202C", size=4.5, alpha=0.75, ax=axes[0])
    axes[0].set_title("Sebaran Skor F1 10-Fold Stratified CV (Baseline)", fontsize=11.5, fontweight="bold", color="#1A365D")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("F1-Score (Kelas Malignant)")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].set_ylim(0.84, 1.01)

    metrics_plot = df_summary.melt(id_vars="Model", value_vars=["CV_F1_Mean", "CV_Recall_Mean", "CV_ROCAUC_Mean"],
                                   var_name="Metrik", value_name="Skor")
    metrics_plot["Metrik"] = metrics_plot["Metrik"].map({"CV_F1_Mean": "F1-Score", "CV_Recall_Mean": "Recall (Malignant)", "CV_ROCAUC_Mean": "ROC-AUC"})
    sns.barplot(data=metrics_plot, x="Model", y="Skor", hue="Metrik", order=order,
                palette=["#2B6CB0", "#C53030", "#2F855A"], ax=axes[1])
    axes[1].set_title("Perbandingan Rata-Rata Metrik 10-Fold CV", fontsize=11.5, fontweight="bold", color="#1A365D")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Rata-Rata Skor CV")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].set_ylim(0.85, 1.02)
    axes[1].legend(loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "08_cv_model_comparison.png"), dpi=160, bbox_inches="tight")
    plt.close()
    return df_summary, df_folds


def run_hyperparameter_tuning(
    X_train: pd.DataFrame, y_train: pd.Series, feature_cols: list,
    cv: StratifiedKFold, df_baseline: pd.DataFrame,
    metrics_dir: str, figures_dir: str, models_dir: str, random_state: int = 42,
):
    """Menjalankan GridSearchCV pada keempat kandidat model dan menetapkan model final."""
    configs = get_tuning_configs(random_state=random_state)
    baseline_lookup = df_baseline.set_index("Model").to_dict(orient="index")
    tuning_rows, best_estimators = [], {}

    for model_name, cfg in configs.items():
        pipe = build_model_pipeline(feature_cols=feature_cols, estimator=cfg["estimator"], scaler_type=cfg["scaler"])
        grid = GridSearchCV(
            estimator=pipe, param_grid=cfg["param_grid"],
            scoring={"f1": "f1", "recall": "recall", "precision": "precision", "roc_auc": "roc_auc", "accuracy": "accuracy"},
            refit="f1", cv=cv, return_train_score=True, n_jobs=1,
        )
        t0 = time.perf_counter()
        grid.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        best_idx = grid.best_index_
        best_f1 = float(grid.cv_results_["mean_test_f1"][best_idx])
        best_train_f1 = float(grid.cv_results_["mean_train_f1"][best_idx])
        base_f1 = float(baseline_lookup[model_name]["CV_F1_Mean"])
        clean_params = {k.replace("classifier__", ""): v for k, v in grid.best_params_.items()}

        tuning_rows.append({
            "Model": model_name,
            "Baseline_CV_F1": round(base_f1, 4),
            "Tuned_CV_F1": round(best_f1, 4),
            "Tuned_CV_F1_Std": round(float(grid.cv_results_["std_test_f1"][best_idx]), 4),
            "Delta_F1": round(best_f1 - base_f1, 4),
            "Tuned_Train_F1": round(best_train_f1, 4),
            "Tuned_Gap_F1": round(best_train_f1 - best_f1, 4),
            "Tuned_CV_Recall": round(float(grid.cv_results_["mean_test_recall"][best_idx]), 4),
            "Tuned_CV_Precision": round(float(grid.cv_results_["mean_test_precision"][best_idx]), 4),
            "Tuned_CV_ROCAUC": round(float(grid.cv_results_["mean_test_roc_auc"][best_idx]), 4),
            "Tuned_CV_Accuracy": round(float(grid.cv_results_["mean_test_accuracy"][best_idx]), 4),
            "Jumlah_Kombinasi": len(grid.cv_results_["params"]),
            "Waktu_Tuning_Detik": round(float(elapsed), 3),
            "Best_Params": json.dumps(clean_params),
        })
        best_estimators[model_name] = grid.best_estimator_

    df_tuning = pd.DataFrame(tuning_rows).sort_values(
        by=["Tuned_CV_F1", "Tuned_CV_ROCAUC", "Tuned_CV_F1_Std"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    df_tuning.to_csv(os.path.join(metrics_dir, "tuning_results_summary.csv"), index=False)

    winner_name = df_tuning.loc[0, "Model"]
    winner_model = best_estimators[winner_name]

    # Jika SVM menang, aktifkan probability=True agar mendukung probabilitas risiko pada evaluasi & Streamlit
    if isinstance(winner_model.named_steps["classifier"], SVC) and not winner_model.named_steps["classifier"].probability:
        best_params = json.loads(df_tuning.loc[0, "Best_Params"])
        svm_prob = SVC(probability=True, random_state=random_state, **best_params)
        winner_model = build_model_pipeline(feature_cols=feature_cols, estimator=svm_prob, scaler_type="standard")
        winner_model.fit(X_train, y_train)

    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(
        {
            "model_name": winner_name,
            "pipeline": winner_model,
            "feature_cols": [str(c) for c in feature_cols],
            "target_mapping": {0: "Benign", 1: "Malignant"},
            "best_params": json.loads(df_tuning.loc[0, "Best_Params"]),
            "cv_f1_mean": float(df_tuning.loc[0, "Tuned_CV_F1"]),
            "cv_f1_std": float(df_tuning.loc[0, "Tuned_CV_F1_Std"]),
        },
        os.path.join(models_dir, "final_model.joblib"),
    )

    fig, ax = plt.subplots(figsize=(10.2, 4.9), dpi=160)
    x = np.arange(len(df_tuning))
    width = 0.35
    bars1 = ax.bar(x - width / 2, df_tuning["Baseline_CV_F1"], width, label="Baseline (Default)", color="#718096", edgecolor="#2D3748")
    bars2 = ax.bar(x + width / 2, df_tuning["Tuned_CV_F1"], width, label="Setelah GridSearchCV", color="#2B6CB0", edgecolor="#1A365D")
    ax.set_title("Perbandingan Skor F1 10-Fold CV: Sebelum vs Sesudah Hyperparameter Tuning", fontsize=12, fontweight="bold", color="#1A365D")
    ax.set_ylabel("Mean 10-Fold CV F1-Score")
    ax.set_xticks(x)
    ax.set_xticklabels(df_tuning["Model"], rotation=12)
    ax.set_ylim(0.88, 1.008)
    ax.legend(loc="lower right")
    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.002, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "09_tuning_before_after.png"), dpi=160, bbox_inches="tight")
    plt.close()

    return df_tuning, winner_name, winner_model, best_estimators
