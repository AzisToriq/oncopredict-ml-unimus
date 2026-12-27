"""
Modul pemuatan dan penyimpanan dataset Breast Cancer Wisconsin (Diagnostic).
Sumber asli: UCI Machine Learning Repository (ID 17) / Scikit-learn built-in dataset.
Konvensi target:
    1 = Malignant (Ganas / Kelas Positif Klinis)
    0 = Benign (Jinak / Kelas Negatif)
"""

import os
import pandas as pd
from sklearn.datasets import load_breast_cancer


def load_raw_dataset(save_csv_path: str = None) -> pd.DataFrame:
    """Memuat dataset Breast Cancer Wisconsin (Diagnostic) dalam bentuk DataFrame."""
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()
    # Pada scikit-learn bawaan: 0 = malignant, 1 = benign.
    # Dipetakan ulang agar 1 = Malignant (kelas positif) sehingga Recall & F1 fokus mendeteksi keganasan.
    df["target_malignant"] = (df["target"] == 0).astype(int)
    df["diagnosis_label"] = df["target_malignant"].map({1: "Malignant", 0: "Benign"})
    df = df.drop(columns=["target"])

    if save_csv_path is not None:
        os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)
        df.to_csv(save_csv_path, index=False)
    return df


def get_feature_names() -> list:
    """Mengembalikan daftar 30 nama fitur numerik morfologi inti sel sebagai list Python str."""
    bunch = load_breast_cancer(as_frame=True)
    return [str(c) for c in bunch.feature_names]


if __name__ == "__main__":
    raw_path = os.path.join("data", "raw", "breast_cancer_wisconsin_raw.csv")
    df_raw = load_raw_dataset(save_csv_path=raw_path)
    print(f"Dataset berhasil disimpan ke: {raw_path} ({df_raw.shape[0]} baris x {df_raw.shape[1]} kolom)")
