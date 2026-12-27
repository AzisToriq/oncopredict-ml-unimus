"""
Modul preprocessing anti data leakage berbasis Scikit-learn Pipeline dan ColumnTransformer.
Seluruh parameter transformasi (imputasi median, standarisasi, seleksi fitur/PCA)
dipelajari HANYA dari data training pada setiap fold validasi.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA


def split_train_test(
    df: pd.DataFrame, feature_cols: list, target_col: str = "target_malignant",
    test_size: float = 0.20, random_state: int = 42, save_dir: str = None,
):
    """Membagi dataset menjadi data latih dan data uji secara stratified sebelum preprocessing."""
    X = df[list(feature_cols)].copy()
    y = df[target_col].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        X_train.to_csv(os.path.join(save_dir, "X_train.csv"), index=False)
        X_test.to_csv(os.path.join(save_dir, "X_test.csv"), index=False)
        y_train.to_csv(os.path.join(save_dir, "y_train.csv"), index=False)
        y_test.to_csv(os.path.join(save_dir, "y_test.csv"), index=False)
    return X_train, X_test, y_train, y_test


def build_preprocessor(feature_cols: list, scaler_type: str = "standard") -> ColumnTransformer:
    """Membangun ColumnTransformer dengan SimpleImputer defensif dan scaler opsional."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scaler_type == "standard":
        steps.append(("scaler", StandardScaler()))
    elif scaler_type == "robust":
        steps.append(("scaler", RobustScaler()))
    elif scaler_type != "none":
        raise ValueError(f"scaler_type tidak dikenal: {scaler_type}")
    return ColumnTransformer(
        transformers=[("num", Pipeline(steps=steps), [str(c) for c in feature_cols])],
        remainder="drop",
    )


def build_model_pipeline(
    feature_cols: list, estimator, scaler_type: str = "standard",
    reduction_method: str = "none", k_features: int = 15, pca_variance: float = 0.95,
) -> Pipeline:
    """Membangun Pipeline lengkap anti data leakage: Preprocessor -> (Opsional FS/PCA) -> Estimator."""
    steps = [("preprocessor", build_preprocessor(feature_cols, scaler_type=scaler_type))]
    if reduction_method == "select_kbest":
        steps.append(("feature_selection", SelectKBest(score_func=f_classif, k=k_features)))
    elif reduction_method == "pca":
        steps.append(("pca", PCA(n_components=pca_variance, random_state=42)))
    elif reduction_method != "none":
        raise ValueError(f"reduction_method tidak dikenal: {reduction_method}")
    steps.append(("classifier", estimator))
    return Pipeline(steps=steps)
