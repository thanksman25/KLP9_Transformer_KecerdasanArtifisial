"""
Modul Pelatihan & Evaluasi Model Baseline TF-IDF + Logistic Regression
Deteksi Berita Hoaks Berbahasa Indonesia Menggunakan Transformer
Kelompok 9 - Universitas Syiah Kuala (2026)
Sesuai Bab 3.6.1 dan Bab 3.7 Laporan Penelitian.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


def load_split_data(data_dir: str = "data"):
    """Memuat data train, val, dan test dari folder data."""
    train_path = os.path.join(data_dir, "train.csv")
    val_path = os.path.join(data_dir, "val.csv")
    test_path = os.path.join(data_dir, "test.csv")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    # Pastikan tidak ada NaN pada kolom text
    train_df["text"] = train_df["text"].fillna("")
    val_df["text"] = val_df["text"].fillna("")
    test_df["text"] = test_df["text"].fillna("")

    return train_df, val_df, test_df


def build_tfidf_features(train_texts, val_texts, test_texts, max_features: int = 50000):
    """
    Ekstraksi fitur TF-IDF berbasis unigram dan bigram (Bab 3.6.1).
    PENTING: Vectorizer HANYA di-fit pada data latih untuk mencegah kebocoran informasi.
    """
    print(f"Ekstraksi fitur TF-IDF (unigram & bigram, max_features={max_features})...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=max_features,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)
    X_test = vectorizer.transform(test_texts)

    print(f"Bentuk matriks fitur - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    return vectorizer, X_train, X_val, X_test


def tune_logistic_regression(X_train, y_train, X_val, y_val):
    """
    Tuning parameter regularisasi C dan class_weight pada data validasi (Bab 3.6.1).
    Pemilihan konfigurasi terbaik didasarkan pada Macro-F1.
    """
    c_candidates = [0.01, 0.1, 1.0, 5.0, 10.0]
    weight_candidates = ["balanced", None]

    results = []
    best_model = None
    best_macro_f1 = -1.0
    best_params = {}

    print("\nMelakukan tuning hyperparameter Logistic Regression pada data validasi...")
    for cw in weight_candidates:
        for c in c_candidates:
            clf = LogisticRegression(
                C=c,
                class_weight=cw,
                max_iter=1000,
                random_state=42,
                solver="lbfgs",
            )
            clf.fit(X_train, y_train)
            y_val_pred = clf.predict(X_val)

            acc = accuracy_score(y_val, y_val_pred)
            macro_f1 = f1_score(y_val, y_val_pred, average="macro")
            hoax_f1 = f1_score(y_val, y_val_pred, pos_label=1)
            valid_f1 = f1_score(y_val, y_val_pred, pos_label=0)

            results.append({
                "C": c,
                "class_weight": str(cw),
                "accuracy": acc,
                "macro_f1": macro_f1,
                "hoax_f1": hoax_f1,
                "valid_f1": valid_f1,
            })

            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_model = clf
                best_params = {"C": c, "class_weight": cw}

    tuning_df = pd.DataFrame(results)
    print("\nTabel Hasil Tuning pada Data Validasi:")
    print(tuning_df.to_string(index=False))
    print(f"\nKonfigurasi Terbaik: {best_params} dengan Val Macro-F1 = {best_macro_f1:.4f}")

    return best_model, best_params, tuning_df


def evaluate_model(model, X_test, y_test, class_names=["Valid (0)", "Hoaks (1)"]):
    """
    Evaluasi akhir pada data uji (Test Set) sesuai Bab 2.5 & Bab 3.7.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    prec_macro = precision_score(y_test, y_pred, average="macro")
    rec_macro = recall_score(y_test, y_pred, average="macro")

    # Metrik per kelas
    prec_0 = precision_score(y_test, y_pred, pos_label=0)
    rec_0 = recall_score(y_test, y_pred, pos_label=0)
    f1_0 = f1_score(y_test, y_pred, pos_label=0)

    prec_1 = precision_score(y_test, y_pred, pos_label=1)
    rec_1 = recall_score(y_test, y_pred, pos_label=1)
    f1_1 = f1_score(y_test, y_pred, pos_label=1)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "macro_precision": float(prec_macro),
        "macro_recall": float(rec_macro),
        "class_valid": {
            "precision": float(prec_0),
            "recall": float(rec_0),
            "f1": float(f1_0),
            "support": int((y_test == 0).sum()),
        },
        "class_hoax": {
            "precision": float(prec_1),
            "recall": float(rec_1),
            "f1": float(f1_1),
            "support": int((y_test == 1).sum()),
        },
        "confusion_matrix": {
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
        },
    }

    print("\n" + "=" * 50)
    print("HASIL EVALUASI BASELINE PADA DATA UJI (TEST SET):")
    print("=" * 50)
    print(f"Akurasi          : {acc:.4f} ({acc*100:.2f}%)")
    print(f"Macro Precision  : {prec_macro:.4f}")
    print(f"Macro Recall     : {rec_macro:.4f}")
    print(f"Macro-F1         : {macro_f1:.4f}")
    print("\nLaporan Klasifikasi per Kelas:")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4))
    print("Confusion Matrix:")
    print(f"TN (Valid benar): {tn} | FP (Valid salah ditebak hoaks): {fp}")
    print(f"FN (Hoaks lolos): {fn} | TP (Hoaks benar terdeteksi): {tp}")

    return metrics, cm, y_pred, y_prob


def plot_confusion_matrix(cm, save_path: str = "reports/figures/02_cm_baseline.png"):
    """Visualisasi Confusion Matrix."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Prediksi Valid (0)", "Prediksi Hoaks (1)"],
        yticklabels=["Aktual Valid (0)", "Aktual Hoaks (1)"],
    )
    plt.title("Confusion Matrix - Baseline (TF-IDF + Logistic Regression)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Grafik Confusion Matrix disimpan di: {save_path}")


def run_baseline_pipeline(data_dir: str = "data", models_dir: str = "models", reports_dir: str = "reports"):
    """Pipeline penuh model baseline."""
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    train_df, val_df, test_df = load_split_data(data_dir)
    vectorizer, X_train, X_val, X_test = build_tfidf_features(
        train_df["text"], val_df["text"], test_df["text"]
    )

    best_model, best_params, tuning_df = tune_logistic_regression(
        X_train, train_df["label"], X_val, val_df["label"]
    )

    metrics, cm, y_pred, y_prob = evaluate_model(
        best_model, X_test, test_df["label"]
    )

    # Simpan visualisasi CM
    cm_path = os.path.join(reports_dir, "figures", "02_cm_baseline.png")
    plot_confusion_matrix(cm, cm_path)

    # Simpan model & vectorizer
    model_artifact = {
        "vectorizer": vectorizer,
        "model": best_model,
        "best_params": best_params,
    }
    model_save_path = os.path.join(models_dir, "baseline_tfidf_lr.joblib")
    joblib.dump(model_artifact, model_save_path)
    print(f"Model baseline berhasil disimpan di: {model_save_path}")

    # Simpan metrik ke JSON
    metrics_path = os.path.join(reports_dir, "metrics_baseline.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrik evaluasi disimpan di: {metrics_path}")

    return model_artifact, metrics


if __name__ == "__main__":
    run_baseline_pipeline()
