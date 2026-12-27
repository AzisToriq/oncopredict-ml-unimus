"""
Modul inferensi menggunakan model final terlatih (models/final_model.joblib)
serta bundel 4 model ter-tuning (models/all_tuned_models.joblib) untuk Multi-Model Arena.
Pengembang: Azis Toriq Maulana (NIM: C2C023180) — S1 Informatika UNIMUS
"""

import os
import joblib
import pandas as pd


def load_saved_model(model_path: str = os.path.join("models", "final_model.joblib")) -> dict:
    """Memuat artefak model final beserta metadata fitur dan pemetaan kelas."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model tidak ditemukan pada: {model_path}")
    return joblib.load(model_path)


def load_all_tuned_models(model_path: str = os.path.join("models", "all_tuned_models.joblib")) -> dict:
    """Memuat bundel seluruh 4 kandidat model hasil GridSearchCV."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Bundel model tidak ditemukan pada: {model_path}")
    return joblib.load(model_path)


def predict_sample(input_dict: dict, model_bundle: dict, threshold: float = 0.50) -> dict:
    """Melakukan prediksi satu sampel pasien dari dictionary 30 fitur numerik dengan threshold fleksibel."""
    feature_cols = model_bundle["feature_cols"]
    pipeline = model_bundle["pipeline"]
    target_mapping = model_bundle["target_mapping"]

    row_df = pd.DataFrame([{col: float(input_dict[col]) for col in feature_cols}])
    proba = pipeline.predict_proba(row_df)[0]
    prob_benign, prob_malignant = float(proba[0]), float(proba[1])
    pred_class = 1 if prob_malignant >= float(threshold) else 0

    if prob_malignant >= 0.75:
        risk_category = "Risiko Tinggi Keganasan"
    elif prob_malignant >= threshold:
        risk_category = "Risiko Menengah / Indikasi Malignant — Perlu Konfirmasi Patologi"
    elif prob_malignant >= 0.25:
        risk_category = "Zona Perbatasan (Borderline) — Disarankan Evaluasi Lanjutan"
    else:
        risk_category = "Risiko Rendah (Cenderung Jinak / Benign)"

    return {
        "predicted_class": pred_class,
        "predicted_label": target_mapping[pred_class],
        "probability_malignant": round(prob_malignant, 4),
        "probability_benign": round(prob_benign, 4),
        "threshold_used": round(float(threshold), 2),
        "risk_category": risk_category,
    }


def predict_all_models(input_dict: dict, all_models_bundle: dict, threshold: float = 0.50) -> list:
    """Menjalankan inferensi serentak pada keempat kandidat model ter-tuning."""
    feature_cols = all_models_bundle["feature_cols"]
    target_mapping = all_models_bundle["target_mapping"]
    row_df = pd.DataFrame([{col: float(input_dict[col]) for col in feature_cols}])

    results = []
    for name, info in all_models_bundle["models"].items():
        pipe = info["pipeline"]
        proba = pipe.predict_proba(row_df)[0]
        p_mal = float(proba[1])
        pred_cls = 1 if p_mal >= float(threshold) else 0
        results.append({
            "Model": name,
            "Prediksi": target_mapping[pred_cls],
            "Probabilitas_Malignant": round(p_mal, 4),
            "Probabilitas_Benign": round(float(proba[0]), 4),
            "CV_F1": info["cv_f1_mean"],
            "Status": "Model Final" if name == all_models_bundle["final_model_name"] else "Kandidat",
        })
    return results


if __name__ == "__main__":
    bundle = load_saved_model()
    X_test = pd.read_csv(os.path.join("data", "processed", "X_test.csv"))
    y_test = pd.read_csv(os.path.join("data", "processed", "y_test.csv"))["target_malignant"]
    print(f"Model dimuat: {bundle['model_name']} | Best Params: {bundle['best_params']}")
    for idx in range(5):
        actual = bundle["target_mapping"][int(y_test.iloc[idx])]
        out = predict_sample(X_test.iloc[idx].to_dict(), bundle)
        print(f"Sampel Test #{idx}: Aktual={actual:9s} | Prediksi={out['predicted_label']:9s} "
              f"(P[Malignant]={out['probability_malignant']:.4f}) -> {out['risk_category']}")
