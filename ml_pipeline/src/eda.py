"""
Modul Exploratory Data Analysis (EDA) dan pembuatan 7 visualisasi kualitas publikasi.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"Benign": "#2B6CB0", "Malignant": "#C53030"}


def create_workflow_diagram(save_path: str):
    """Membuat diagram alur kerja end-to-end Machine Learning sesuai pedoman RTM."""
    fig, ax = plt.subplots(figsize=(13.5, 4.4), dpi=160)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    ax.text(7.0, 4.15, "Workflow End-to-End Machine Learning (Anti Data Leakage - Sesuai RTM UNIMUS)",
            ha="center", va="center", fontsize=13.2, fontweight="bold", color="#1A365D")

    steps_row1 = [
        ("1. Data Acquisition", "Breast Cancer\nWisconsin (569x30)", "#2B6CB0"),
        ("2. Train-Test Split", "Stratified 80/20\n(455 Train / 114 Test)", "#2C7A7B"),
        ("3. EDA", "Distribusi, Korelasi,\nOutlier & Imbalance", "#2F855A"),
        ("4. Preprocessing", "Pipeline + Imputer\n+ StandardScaler", "#B7791F"),
        ("5. Feature Sel./PCA", "Uji Empiris: Full vs\nSelectKBest vs PCA", "#C05621"),
    ]
    steps_row2 = [
        ("6. Candidate Models", "LR, SVM (RBF),\nRF, Grad. Boosting", "#9B2C2C"),
        ("7. Cross-Validation", "10-Fold Stratified CV\n(Train Set Only)", "#702459"),
        ("8. Hyperparam. Tuning", "GridSearchCV\n(Optimasi F1-Score)", "#553C9A"),
        ("9. Final Evaluation", "Independent Test Set\n(114 Sampel)", "#2A4365"),
        ("10. Deployment", "Final Model (.joblib)\n+ Aplikasi Streamlit", "#1A365D"),
    ]

    box_w, box_h = 2.35, 1.05
    xs = [0.35, 3.05, 5.75, 8.45, 11.15]

    for idx, (title, desc, color) in enumerate(steps_row1):
        x, y = xs[idx], 2.55
        rect = patches.FancyBboxPatch((x, y), box_w, box_h,
                                      boxstyle="round,pad=0.08,rounding_size=0.12",
                                      facecolor=color, edgecolor="none", alpha=0.95)
        ax.add_patch(rect)
        ax.text(x + box_w / 2, y + 0.73, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
        ax.text(x + box_w / 2, y + 0.30, desc, ha="center", va="center", fontsize=7.9, color="#F7FAFC")
        if idx < 4:
            ax.annotate("", xy=(xs[idx + 1] - 0.08, y + box_h / 2), xytext=(x + box_w + 0.08, y + box_h / 2),
                        arrowprops=dict(arrowstyle="->", color="#4A5568", lw=2.0))

    ax.plot([xs[4] + box_w / 2, xs[4] + box_w / 2, xs[0] + box_w / 2, xs[0] + box_w / 2],
            [2.45, 2.08, 2.08, 1.80], color="#4A5568", lw=2.0)
    ax.annotate("", xy=(xs[0] + box_w / 2, 1.72), xytext=(xs[0] + box_w / 2, 1.86),
                arrowprops=dict(arrowstyle="->", color="#4A5568", lw=2.0))

    for idx, (title, desc, color) in enumerate(steps_row2):
        x, y = xs[idx], 0.55
        rect = patches.FancyBboxPatch((x, y), box_w, box_h,
                                      boxstyle="round,pad=0.08,rounding_size=0.12",
                                      facecolor=color, edgecolor="none", alpha=0.95)
        ax.add_patch(rect)
        ax.text(x + box_w / 2, y + 0.73, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
        ax.text(x + box_w / 2, y + 0.30, desc, ha="center", va="center", fontsize=7.9, color="#F7FAFC")
        if idx < 4:
            ax.annotate("", xy=(xs[idx + 1] - 0.08, y + box_h / 2), xytext=(x + box_w + 0.08, y + box_h / 2),
                        arrowprops=dict(arrowstyle="->", color="#4A5568", lw=2.0))

    ax.text(7.0, 0.14,
            "Catatan Metodologis: Test set (114 sampel) dikunci sejak Tahap 2 dan HANYA digunakan satu kali pada Tahap 9.",
            ha="center", va="center", fontsize=8.8, style="italic", color="#9B2C2C", fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close()


def run_eda(df: pd.DataFrame, feature_cols: list, figures_dir: str, metrics_dir: str) -> dict:
    """Menjalankan EDA menyeluruh, menyimpan statistik ke JSON, dan membuat 7 grafik."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    create_workflow_diagram(os.path.join(figures_dir, "01_workflow_diagram.png"))

    missing_total = int(df[feature_cols].isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    class_counts = df["diagnosis_label"].value_counts().to_dict()
    class_props = (df["diagnosis_label"].value_counts(normalize=True) * 100).round(2).to_dict()

    outlier_counts = {}
    for col in feature_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        outlier_counts[col] = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())

    corr_target = df[feature_cols].corrwith(df["target_malignant"]).sort_values(ascending=False)
    top_corr_features = corr_target.head(10).round(4).to_dict()

    corr_matrix = df[feature_cols].corr().abs()
    high_corr_pairs = []
    for i in range(len(feature_cols)):
        for j in range(i + 1, len(feature_cols)):
            val = corr_matrix.iloc[i, j]
            if val >= 0.90:
                high_corr_pairs.append({"feature_1": feature_cols[i], "feature_2": feature_cols[j], "abs_corr": round(float(val), 4)})

    # 02 Target Distribution
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=160)
    order = ["Benign", "Malignant"]
    counts_ordered = [class_counts["Benign"], class_counts["Malignant"]]
    colors_ordered = [PALETTE["Benign"], PALETTE["Malignant"]]
    bars = axes[0].bar(order, counts_ordered, color=colors_ordered, width=0.55, edgecolor="#2D3748")
    axes[0].set_title("Distribusi Jumlah Kelas Target", fontsize=11.5, fontweight="bold", color="#1A365D")
    axes[0].set_ylabel("Jumlah Sampel")
    axes[0].set_ylim(0, max(counts_ordered) * 1.18)
    for bar, cnt in zip(bars, counts_ordered):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8,
                     f"{cnt} ({cnt/len(df)*100:.2f}%)", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    axes[1].pie(counts_ordered, labels=[f"Benign (0)\n{counts_ordered[0]} sampel", f"Malignant (1)\n{counts_ordered[1]} sampel"],
                autopct="%1.2f%%", startangle=140, colors=colors_ordered,
                wedgeprops={"edgecolor": "white", "linewidth": 2}, textprops={"fontsize": 9.5, "fontweight": "bold"})
    axes[1].set_title("Proporsi Kelas Diagnosis (Imbalance Ringan 1 : 1.68)", fontsize=11.2, fontweight="bold", color="#1A365D")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "02_target_distribution.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # 03 Top-6 Feature Distributions
    top6 = list(corr_target.head(6).index)
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.8), dpi=160)
    for ax, col in zip(axes.flat, top6):
        sns.histplot(data=df, x=col, hue="diagnosis_label", kde=True, palette=PALETTE,
                     alpha=0.55, stat="density", common_norm=False, ax=ax)
        ax.set_title(f"{col} (r = {corr_target[col]:.3f})", fontsize=10.2, fontweight="bold", color="#1A365D")
        ax.set_xlabel(col, fontsize=8.8)
        ax.set_ylabel("Densitas", fontsize=8.8)
    plt.suptitle("Distribusi 6 Fitur Morfologi dengan Korelasi Tertinggi terhadap Keganasan",
                 fontsize=12.5, fontweight="bold", color="#1A365D", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "03_feature_distributions.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # 04 Correlation Heatmap
    mean_cols = [c for c in feature_cols if c.startswith("mean ")] + ["target_malignant"]
    corr_mean = df[mean_cols].corr()
    fig, ax = plt.subplots(figsize=(9.8, 7.8), dpi=160)
    mask = np.triu(np.ones_like(corr_mean, dtype=bool))
    sns.heatmap(corr_mean, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                vmin=-1, vmax=1, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Matriks Korelasi Pearson: 10 Fitur 'Mean' dan Target Keganasan",
                 fontsize=12.5, fontweight="bold", color="#1A365D", pad=10)
    plt.xticks(rotation=35, ha="right", fontsize=8.8)
    plt.yticks(fontsize=8.8)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "04_correlation_heatmap.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # 05 Boxplots
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.8), dpi=160)
    for ax, col in zip(axes.flat, top6):
        sns.boxplot(data=df, x="diagnosis_label", y=col, order=["Benign", "Malignant"],
                    palette=PALETTE, width=0.5, ax=ax)
        ax.set_title(f"Sebaran {col}", fontsize=10.2, fontweight="bold", color="#1A365D")
        ax.set_xlabel("")
        ax.set_ylabel(col, fontsize=8.8)
    plt.suptitle("Perbandingan Nilai 6 Fitur Utama: Benign vs Malignant",
                 fontsize=12.5, fontweight="bold", color="#1A365D", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "05_boxplots_target_comparison.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # 06 Outlier Analysis
    outlier_series = pd.Series(outlier_counts).sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(9.8, 4.8), dpi=160)
    bars = ax.barh(outlier_series.index[::-1], outlier_series.values[::-1], color="#DD6B20", edgecolor="#2D3748")
    ax.set_title("12 Fitur dengan Jumlah Outlier Terbanyak (Metode 1.5 x IQR)", fontsize=12.0, fontweight="bold", color="#1A365D")
    ax.set_xlabel("Jumlah Observasi Outlier (dari 569 sampel)")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{int(w)} ({w/len(df)*100:.1f}%)",
                va="center", fontsize=8.8, fontweight="bold")
    ax.set_xlim(0, max(outlier_series.values) * 1.18)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "06_outlier_analysis.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # 07 PCA Variance Explained
    X_scaled_eda = StandardScaler().fit_transform(df[feature_cols])
    pca_full = PCA().fit(X_scaled_eda)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_95 = int(np.argmax(cum_var >= 0.95) + 1)
    n_99 = int(np.argmax(cum_var >= 0.99) + 1)

    fig, ax = plt.subplots(figsize=(9.2, 4.5), dpi=160)
    comps = np.arange(1, len(feature_cols) + 1)
    ax.bar(comps, pca_full.explained_variance_ratio_ * 100, alpha=0.55, color="#3182CE", label="Varians Individual (%)")
    ax.plot(comps, cum_var * 100, marker="o", color="#C53030", lw=2.2, markersize=4.5, label="Varians Kumulatif (%)")
    ax.axhline(95, color="#2F855A", linestyle="--", lw=1.5, label=f"Ambang 95% ({n_95} Komponen)")
    ax.axvline(n_95, color="#2F855A", linestyle=":", lw=1.5)
    ax.set_title("Analisis Varians PCA (Bukti Multikolinearitas 30 Fitur)", fontsize=12.0, fontweight="bold", color="#1A365D")
    ax.set_xlabel("Jumlah Principal Component")
    ax.set_ylabel("Proporsi Varians Dijelaskan (%)")
    ax.set_xticks(range(1, 31, 2))
    ax.set_ylim(0, 105)
    ax.legend(loc="center right")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "07_pca_variance_explained.png"), dpi=160, bbox_inches="tight")
    plt.close()

    df[feature_cols].describe().T[["min", "mean", "50%", "max", "std"]].round(4).to_csv(
        os.path.join(metrics_dir, "feature_descriptive_stats.csv")
    )

    eda_summary = {
        "n_rows": int(df.shape[0]),
        "n_features": len(feature_cols),
        "missing_values_total": missing_total,
        "duplicate_rows": duplicate_rows,
        "class_counts": class_counts,
        "class_proportions_pct": class_props,
        "imbalance_ratio_benign_to_malignant": round(class_counts["Benign"] / class_counts["Malignant"], 3),
        "top_10_target_correlations": top_corr_features,
        "high_collinearity_pairs_gt_090_count": len(high_corr_pairs),
        "sample_high_collinearity_pairs": high_corr_pairs[:10],
        "top_10_outlier_features": outlier_series.head(10).to_dict(),
        "pca_components_for_95pct_var": n_95,
        "pca_components_for_99pct_var": n_99,
        "pc1_pc2_variance_pct": [
            round(float(pca_full.explained_variance_ratio_[0] * 100), 2),
            round(float(pca_full.explained_variance_ratio_[1] * 100), 2),
        ],
    }
    with open(os.path.join(metrics_dir, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2, ensure_ascii=False)
    return eda_summary
