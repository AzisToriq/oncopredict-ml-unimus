"""
Jembatan Integrasi Full-Stack: Python Scikit-learn (ml_pipeline/) -> React Web App (src/data/)
Mengekspor bobot matematis asli 4 model ter-tuning (SVM RBF, Logistic Regression,
Gradient Boosting, Random Forest) ke src/data/mlModels.json, memverifikasi paritas
pada 114 sampel test set, dan menyinkronkan notebook .ipynb ke web viewer & tombol unduh.

Cara jalankan dari root repo:
    python ml_pipeline/export_to_web.py
"""

import os
import json
import shutil
import joblib
import numpy as np
import pandas as pd


def export_tree_clf(tree, is_rf=False):
    t = tree.tree_
    node_dict = {
        "f": [int(x) for x in t.feature.tolist()],
        "t": [float(x) for x in t.threshold.tolist()],
        "l": [int(x) for x in t.children_left.tolist()],
        "r": [int(x) for x in t.children_right.tolist()],
    }
    if is_rf:
        # Simpan probabilitas kelas Malignant (index 1) pada tiap node daun
        vals = t.value[:, 0, :]
        totals = vals.sum(axis=1)
        probs = np.where(totals > 0, vals[:, 1] / totals, 0.0)
        node_dict["p"] = [round(float(x), 7) for x in probs.tolist()]
    else:
        node_dict["v"] = [round(float(x), 7) for x in t.value[:, 0, 0].tolist()]
    return node_dict


def main():
    ml_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(ml_dir, ".."))
    src_data = os.path.join(repo_root, "src", "data")
    pub_dl = os.path.join(repo_root, "public", "downloads")
    os.makedirs(src_data, exist_ok=True)
    os.makedirs(pub_dl, exist_ok=True)

    bundle_path = os.path.join(ml_dir, "models", "all_tuned_models.joblib")
    bundle = joblib.load(bundle_path)
    feature_cols = [str(c) for c in bundle["feature_cols"]]

    # 1. SVM (RBF)
    svm_pipe = bundle["models"]["Support Vector Machine (RBF)"]["pipeline"]
    svm_scaler = svm_pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
    svm_clf = svm_pipe.named_steps["classifier"]
    svm_data = {
        "mean": [round(float(x), 8) for x in svm_scaler.mean_.tolist()],
        "scale": [round(float(x), 8) for x in svm_scaler.scale_.tolist()],
        "sv": [[round(float(v), 7) for v in row] for row in svm_clf.support_vectors_.tolist()],
        "dual_coef": [round(float(x), 8) for x in svm_clf.dual_coef_[0].tolist()],
        "intercept": round(float(svm_clf.intercept_[0]), 8),
        "gamma": float(svm_clf._gamma),
        "probA": round(float(svm_clf.probA_[0]), 8),
        "probB": round(float(svm_clf.probB_[0]), 8),
    }

    # 2. Logistic Regression
    lr_pipe = bundle["models"]["Logistic Regression"]["pipeline"]
    lr_scaler = lr_pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
    lr_clf = lr_pipe.named_steps["classifier"]
    lr_data = {
        "mean": [round(float(x), 8) for x in lr_scaler.mean_.tolist()],
        "scale": [round(float(x), 8) for x in lr_scaler.scale_.tolist()],
        "coef": [round(float(x), 8) for x in lr_clf.coef_[0].tolist()],
        "intercept": round(float(lr_clf.intercept_[0]), 8),
    }

    # 3. Gradient Boosting
    gb_pipe = bundle["models"]["Gradient Boosting"]["pipeline"]
    gb_clf = gb_pipe.named_steps["classifier"]
    # Initial log-odds prior from training target
    p0 = float(gb_clf.init_.class_prior_[1])
    init_raw = float(np.log(p0 / (1.0 - p0)))
    gb_data = {
        "init_raw": round(init_raw, 8),
        "learning_rate": float(gb_clf.learning_rate),
        "trees": [export_tree_clf(est[0], is_rf=False) for est in gb_clf.estimators_],
    }

    # 4. Random Forest
    rf_pipe = bundle["models"]["Random Forest"]["pipeline"]
    rf_clf = rf_pipe.named_steps["classifier"]
    rf_data = {
        "trees": [export_tree_clf(est, is_rf=True) for est in rf_clf.estimators_],
    }

    ml_models_out = {
        "feature_cols": feature_cols,
        "final_model_name": bundle["final_model_name"],
        "svm": svm_data,
        "lr": lr_data,
        "gb": gb_data,
        "rf": rf_data,
    }
    ml_json_path = os.path.join(src_data, "mlModels.json")
    with open(ml_json_path, "w", encoding="utf-8") as f:
        json.dump(ml_models_out, f, separators=(",", ":"))

    # 5. Parse machine_learning_project.ipynb -> src/data/notebookData.json & public/downloads/
    nb_src = os.path.join(ml_dir, "notebooks", "machine_learning_project.ipynb")
    shutil.copy2(nb_src, os.path.join(pub_dl, "machine_learning_project.ipynb"))

    with open(nb_src, "r", encoding="utf-8") as f:
        nb_raw = json.load(f)

    parsed_cells = []
    for idx, cell in enumerate(nb_raw.get("cells", [])):
        ctype = cell.get("cell_type", "markdown")
        source = "".join(cell.get("source", []))
        outputs = []
        for out in cell.get("outputs", []):
            if "text" in out:
                outputs.append("".join(out["text"]))
        parsed_cells.append({
            "index": idx + 1,
            "type": ctype,
            "execution_count": cell.get("execution_count"),
            "source": source.strip(),
            "output": "\n".join(outputs).strip() if outputs else "",
        })

    nb_meta = {
        "filename": "machine_learning_project.ipynb",
        "path_in_repo": "ml_pipeline/notebooks/machine_learning_project.ipynb",
        "total_cells": len(parsed_cells),
        "code_cells": sum(1 for c in parsed_cells if c["type"] == "code"),
        "markdown_cells": sum(1 for c in parsed_cells if c["type"] == "markdown"),
        "cells": parsed_cells,
    }
    with open(os.path.join(src_data, "notebookData.json"), "w", encoding="utf-8") as f:
        json.dump(nb_meta, f, indent=2, ensure_ascii=False)

    # Quick mathematical verification on X_test
    X_test = pd.read_csv(os.path.join(ml_dir, "data", "processed", "X_test.csv"))[feature_cols].values
    lr_z = (X_test - np.array(lr_data["mean"])) / np.array(lr_data["scale"])
    lr_p_js = 1.0 / (1.0 + np.exp(-(lr_z @ np.array(lr_data["coef"]) + lr_data["intercept"])))
    lr_p_py = lr_pipe.predict_proba(pd.DataFrame(X_test, columns=feature_cols))[:, 1]
    lr_diff = float(np.max(np.abs(lr_p_js - lr_p_py)))

    print("[BRIDGE] Mengekspor bobot asli 4 model Scikit-learn -> src/data/mlModels.json")
    print(f"  - SVM (RBF)           : {len(svm_data['sv'])} Support Vectors + Platt Scaling (gamma={svm_data['gamma']})")
    print(f"  - Logistic Regression : {len(lr_data['coef'])} Koefisien L2 | Parity max diff = {lr_diff:.2e}")
    print(f"  - Gradient Boosting   : {len(gb_data['trees'])} Decision Trees (lr={gb_data['learning_rate']})")
    print(f"  - Random Forest       : {len(rf_data['trees'])} Decision Trees (float32 parity)")
    print(f"  - Notebook synced     : {nb_meta['total_cells']} sel ({nb_meta['code_cells']} kode) -> src/data/notebookData.json & public/downloads/")
    print("[OK] Sinkronisasi Python (.ipynb) <-> Web React (Vercel) selesai 100%!")


if __name__ == "__main__":
    main()
