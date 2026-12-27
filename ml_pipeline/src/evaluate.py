"""
Modul evaluasi final model terpilih pada independent holdout test set (114 sampel),
kurva ROC/PR, learning curve, dan interpretabilitas fitur.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve,
)
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.inspection import permutation_importance

sns.set_theme(style="whitegrid", context="notebook")


def evaluate_final_model(
    model_name: str, final_pipeline,
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
    feature_cols: list, figures_dir: str, metrics_dir: str,
) -> dict:
    """Evaluasi satu kali pada independent test set + learning curve + interpretabilitas fitur."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    y_pred = final_pipeline.predict(X_test)
    y_proba = final_pipeline.predict_proba(X_test)[:, 1]
    y_train_pred = final_pipeline.predict(X_train)

    train_f1 = float(f1_score(y_train, y_train_pred))
    train_acc = float(accuracy_score(y_train, y_train_pred))
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred))
    rec = float(recall_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))
    roc_auc = float(roc_auc_score(y_test, y_proba))
    pr_auc = float(average_precision_score(y_test, y_proba))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp))

    clf_report_str = classification_report(y_test, y_pred, target_names=["Benign (0)", "Malignant (1)"], digits=4)
    with open(os.path.join(metrics_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"Model Final: {model_name}\n" + "=" * 60 + "\n" + clf_report_str)

    # 10 Confusion Matrix
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=160)
    labels = np.array([
        [f"TN = {tn}\n({tn/len(y_test)*100:.1f}%)", f"FP = {fp}\n({fp/len(y_test)*100:.1f}%)"],
        [f"FN = {fn}\n({fn/len(y_test)*100:.1f}%)", f"TP = {tp}\n({tp/len(y_test)*100:.1f}%)"],
    ])
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False,
                xticklabels=["Prediksi: Benign (0)", "Prediksi: Malignant (1)"],
                yticklabels=["Aktual: Benign (0)", "Aktual: Malignant (1)"],
                annot_kws={"size": 11.5, "weight": "bold"}, linewidths=1.5, linecolor="white", ax=ax)
    ax.set_title(f"Confusion Matrix Test Set - {model_name}\n(n = {len(y_test)} sampel independen)",
                 fontsize=11.5, fontweight="bold", color="#1A365D", pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "10_confusion_matrix_final.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # 11 ROC & PR Curves
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=160)
    axes[0].plot(fpr, tpr, color="#2B6CB0", lw=2.5, label=f"{model_name} (AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="#A0AEC0", linestyle="--", lw=1.5, label="Random Classifier (AUC = 0.50)")
    axes[0].fill_between(fpr, tpr, alpha=0.12, color="#2B6CB0")
    axes[0].set_title("Kurva ROC (Independent Test Set)", fontsize=11.5, fontweight="bold", color="#1A365D")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Recall / Sensitivity)")
    axes[0].legend(loc="lower right")

    axes[1].plot(rec_curve, prec_curve, color="#C53030", lw=2.5, label=f"{model_name} (AP = {pr_auc:.4f})")
    baseline_pr = float(y_test.mean())
    axes[1].axhline(baseline_pr, color="#A0AEC0", linestyle="--", lw=1.5, label=f"Baseline Positif ({baseline_pr:.3f})")
    axes[1].fill_between(rec_curve, prec_curve, alpha=0.12, color="#C53030")
    axes[1].set_title("Kurva Precision-Recall (Kelas Malignant)", fontsize=11.5, fontweight="bold", color="#1A365D")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "11_roc_pr_curves.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # 12 Learning Curve
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    train_sizes, train_scores, val_scores = learning_curve(
        final_pipeline, X_train, y_train, cv=cv, scoring="f1",
        train_sizes=np.linspace(0.15, 1.0, 8), n_jobs=1,
    )
    train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    val_mean, val_std = val_scores.mean(axis=1), val_scores.std(axis=1)
    fig, ax = plt.subplots(figsize=(8.8, 4.7), dpi=160)
    ax.plot(train_sizes, train_mean, "o-", color="#2B6CB0", lw=2.2, label="Training F1-Score")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#2B6CB0")
    ax.plot(train_sizes, val_mean, "s-", color="#C53030", lw=2.2, label="10-Fold CV F1-Score")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color="#C53030")
    ax.set_title(f"Learning Curve - {model_name} (Diagnosis Underfitting / Overfitting)", fontsize=11.5, fontweight="bold", color="#1A365D")
    ax.set_xlabel("Jumlah Sampel Data Latih")
    ax.set_ylabel("F1-Score")
    ax.set_ylim(0.85, 1.01)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "12_learning_curve_final.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # 13 Feature Importance / Coefficients
    clf = final_pipeline.named_steps["classifier"]
    if hasattr(clf, "coef_"):
        coefs = clf.coef_[0]
        feat_imp = pd.Series(coefs, index=feature_cols)
        top_abs = feat_imp.abs().sort_values(ascending=False).head(12).index
        top_signed = feat_imp.loc[top_abs].sort_values()
        top_features_dict = {k: round(float(v), 4) for k, v in feat_imp.loc[top_abs].items()}

        fig, ax = plt.subplots(figsize=(9.8, 5.2), dpi=160)
        colors = ["#C53030" if v > 0 else "#2B6CB0" for v in top_signed.values]
        ax.barh(top_signed.index, top_signed.values, color=colors, edgecolor="#2D3748")
        ax.axvline(0, color="#2D3748", lw=1.0)
        ax.set_title(f"12 Fitur Paling Berpengaruh - Koefisien Terstandarisasi ({model_name})\n"
                     "(Merah: Meningkatkan Risiko Malignant | Biru: Mengarah ke Benign)",
                     fontsize=11.2, fontweight="bold", color="#1A365D")
        ax.set_xlabel("Nilai Koefisien Standar (Log-Odds)")
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, "13_feature_importance_or_coef.png"), dpi=160, bbox_inches="tight")
        plt.close()
        interp_method = "Standardized Linear Coefficients"
    else:
        perm = permutation_importance(final_pipeline, X_train, y_train, scoring="f1", n_repeats=15, random_state=42, n_jobs=1)
        imp_series = pd.Series(perm.importances_mean, index=feature_cols).sort_values(ascending=False)
        top12 = imp_series.head(12)
        top_features_dict = {k: round(float(v), 4) for k, v in top12.items()}

        fig, ax = plt.subplots(figsize=(9.8, 5.2), dpi=160)
        ax.barh(top12.index[::-1], top12.values[::-1], color="#2B6CB0", edgecolor="#1A365D")
        ax.set_title(f"12 Fitur Paling Berpengaruh - Permutation Importance ({model_name})", fontsize=11.2, fontweight="bold", color="#1A365D")
        ax.set_xlabel("Penurunan Mean F1-Score saat Fitur Diacak (Training Set)")
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, "13_feature_importance_or_coef.png"), dpi=160, bbox_inches="tight")
        plt.close()
        interp_method = "Permutation Importance (15 repeats on X_train)"

    test_metrics = {
        "final_model_name": model_name,
        "test_set_size": int(len(y_test)),
        "train_accuracy": round(train_acc, 4),
        "train_f1": round(train_f1, 4),
        "test_accuracy": round(acc, 4),
        "test_precision_malignant": round(prec, 4),
        "test_recall_malignant": round(rec, 4),
        "test_specificity_benign": round(specificity, 4),
        "test_f1_malignant": round(f1, 4),
        "test_roc_auc": round(roc_auc, 4),
        "test_pr_auc": round(pr_auc, 4),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "learning_curve_final_train_f1": round(float(train_mean[-1]), 4),
        "learning_curve_final_val_f1": round(float(val_mean[-1]), 4),
        "interpretability_method": interp_method,
        "top_12_features": top_features_dict,
    }
    with open(os.path.join(metrics_dir, "final_test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False)
    return test_metrics
