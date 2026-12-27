"""Script eksekusi pipeline end-to-end dari akuisisi data sampai evaluasi final."""

import os
import json
import time
from sklearn.model_selection import StratifiedKFold

from src.data_loader import load_raw_dataset, get_feature_names
from src.preprocessing import split_train_test
from src.eda import run_eda
from src.train import (
    run_feature_representation_experiment,
    run_baseline_cv,
    run_hyperparameter_tuning,
)
from src.evaluate import evaluate_final_model
from src.predict import load_saved_model, predict_sample


def main():
    t_start = time.perf_counter()
    raw_csv = os.path.join("data", "raw", "breast_cancer_wisconsin_raw.csv")
    processed_dir = os.path.join("data", "processed")
    figures_dir = os.path.join("outputs", "figures")
    metrics_dir = os.path.join("outputs", "metrics")
    exp_dir = os.path.join("outputs", "experiment_results")
    models_dir = os.path.join("models")
    os.makedirs(exp_dir, exist_ok=True)

    df = load_raw_dataset(save_csv_path=raw_csv)
    feature_cols = get_feature_names()
    X_train, X_test, y_train, y_test = split_train_test(
        df, feature_cols, test_size=0.20, random_state=42, save_dir=processed_dir
    )
    eda_summary = run_eda(df, feature_cols, figures_dir, metrics_dir)

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    df_ablation = run_feature_representation_experiment(X_train, y_train, feature_cols, cv, metrics_dir)
    df_cv_summary, _ = run_baseline_cv(X_train, y_train, feature_cols, cv, metrics_dir, figures_dir)
    df_tuning, winner_name, winner_model, _ = run_hyperparameter_tuning(
        X_train, y_train, feature_cols, cv, df_cv_summary, metrics_dir, figures_dir, models_dir
    )
    test_metrics = evaluate_final_model(
        winner_name, winner_model, X_train, y_train, X_test, y_test, feature_cols, figures_dir, metrics_dir
    )

    bundle = load_saved_model(os.path.join(models_dir, "final_model.joblib"))
    sample_preds = []
    for idx in range(5):
        out = predict_sample(X_test.iloc[idx].to_dict(), bundle)
        out["actual_label"] = bundle["target_mapping"][int(y_test.iloc[idx])]
        sample_preds.append(out)

    full_summary = {
        "total_pipeline_seconds": round(time.perf_counter() - t_start, 2),
        "eda_summary": eda_summary,
        "ablation_table": df_ablation.to_dict(orient="records"),
        "baseline_cv_summary": df_cv_summary.to_dict(orient="records"),
        "tuning_summary": df_tuning.to_dict(orient="records"),
        "final_test_metrics": test_metrics,
        "sample_inference_check": sample_preds,
    }
    with open(os.path.join(exp_dir, "full_experiment_summary.json"), "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)
    print(f"PIPELINE END-TO-END SELESAI dalam {full_summary['total_pipeline_seconds']} detik!")


if __name__ == "__main__":
    main()
