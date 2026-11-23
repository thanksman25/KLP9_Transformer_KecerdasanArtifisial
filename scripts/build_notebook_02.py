import nbformat as nbf
import os

os.makedirs('notebooks', exist_ok=True)

nb = nbf.v4.new_notebook()
cells = []

# Cell 1: Markdown Title
cells.append(nbf.v4.new_markdown_cell("""# TAHAP 2: PEMBANGUNAN MODEL BASELINE (TF-IDF + LOGISTIC REGRESSION)
### Proyek: Deteksi Berita Hoaks Berbahasa Indonesia Menggunakan Transformer
**Kelompok 9 - Kecerdasan Artifisial, Universitas Syiah Kuala (2026)**

Notebook ini mengimplementasikan metodologi eksperimen model baseline sesuai dengan:
- **Bab 2.3 (TF-IDF dan Logistic Regression)**
- **Bab 3.6.1 (Baseline TF-IDF–Logistic Regression)**
- **Bab 3.7 (Evaluasi dan Analisis Hasil)**

---
### Tujuan Model Baseline:
Model konvensional berbasis frekuensi kata (TF-IDF) yang dipadukan dengan Logistic Regression digunakan sebagai **tolok ukur pembanding (*baseline*)** untuk mengukur apakah representasi kontekstual mendalam dari model Transformer (IndoBERT) pada tahap selanjutnya benar-benar memberikan peningkatan performa yang signifikan."""))

# Cell 2: Code Imports
cells.append(nbf.v4.new_code_cell("""# 1. Mengimpor pustaka yang dibutuhkan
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

# Konfigurasi visualisasi
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 6)
print("Pustaka berhasil diimpor!")"""))

# Cell 3: Markdown Load Data
cells.append(nbf.v4.new_markdown_cell("""## 2. Pemuatan Dataset Hasil Tahap 1
Memuat data dari folder `data/` yang telah dipartisi secara terstratifikasi:
- `train.csv` (80% / 25.048 baris)
- `val.csv` (10% / 3.131 baris)
- `test.csv` (10% / 3.132 baris)"""))

# Cell 4: Code Load Data
cells.append(nbf.v4.new_code_cell("""# Menentukan root proyek secara dinamis
BASE_DIR = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
data_dir = os.path.join(BASE_DIR, "data")

train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
val_df = pd.read_csv(os.path.join(data_dir, "val.csv"))
test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))

# Penanganan nilai kosong jika ada
train_df["text"] = train_df["text"].fillna("")
val_df["text"] = val_df["text"].fillna("")
test_df["text"] = test_df["text"].fillna("")

print(f"Data Latih (Train)    : {len(train_df):,} baris")
print(f"Data Validasi (Val)   : {len(val_df):,} baris")
print(f"Data Uji (Test)       : {len(test_df):,} baris")"""))

# Cell 5: Markdown TF-IDF
cells.append(nbf.v4.new_markdown_cell("""## 3. Ekstraksi Fitur TF-IDF (Unigram & Bigram)
Sesuai **Bab 3.6.1**:
- Representasi teks menggunakan kombinasi **unigram dan bigram** (`ngram_range=(1, 2)`).
- Batas frekuensi minimal dokumen `min_df=3` untuk menyaring kesalahan ketik atau kata yang terlalu langka.
- `sublinear_tf=True` diterapkan untuk meredam dominasi kata yang frekuensinya sangat tinggi ($1 + \log(\text{tf})$).
- **Aturan Metodologis Kritis**: Kosakata (*vocabulary*) TF-IDF **hanya dipelajari (*fit*) pada data latih**, kemudian digunakan untuk mentransformasikan data validasi dan data uji. Hal ini wajib dilakukan untuk mencegah kebocoran informasi (*data leakage*)."""))

# Cell 6: Code TF-IDF
cells.append(nbf.v4.new_code_cell("""vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=3,
    max_features=50000,
    sublinear_tf=True,
)

print("Melakukan fitting TF-IDF pada Data Latih...")
X_train = vectorizer.fit_transform(train_df["text"])
X_val = vectorizer.transform(val_df["text"])
X_test = vectorizer.transform(test_df["text"])

y_train = train_df["label"].values
y_val = val_df["label"].values
y_test = test_df["label"].values

print(f"Dimensi Matriks Fitur:")
print(f" - X_train : {X_train.shape}")
print(f" - X_val   : {X_val.shape}")
print(f" - X_test  : {X_test.shape}")"""))

# Cell 7: Markdown Tuning
cells.append(nbf.v4.new_markdown_cell("""## 4. Hyperparameter Tuning pada Data Validasi
Sesuai **Bab 3.6.1**, parameter regularisasi $C$ dan pembobotan kelas `class_weight` dipilih berdasarkan performa pada **data validasi**.
Ukuran pembanding utama yang digunakan adalah **Macro-F1**, karena metrik ini memberi bobot setara pada kelas valid maupun hoaks terlepas dari ketimpangan jumlah sampel."""))

# Cell 8: Code Tuning
cells.append(nbf.v4.new_code_cell("""c_candidates = [0.01, 0.1, 1.0, 5.0, 10.0]
weight_candidates = ["balanced", None]

tuning_records = []
best_macro_f1 = -1.0
best_model = None
best_params = {}

for cw in weight_candidates:
    for c in c_candidates:
        clf = LogisticRegression(
            C=c,
            class_weight=cw,
            max_iter=1000,
            random_state=42,
            solver="lbfgs"
        )
        clf.fit(X_train, y_train)
        preds_val = clf.predict(X_val)
        
        acc = accuracy_score(y_val, preds_val)
        macro_f1 = f1_score(y_val, preds_val, average="macro")
        hoax_f1 = f1_score(y_val, preds_val, pos_label=1)
        valid_f1 = f1_score(y_val, preds_val, pos_label=0)
        
        tuning_records.append({
            "C": c,
            "class_weight": str(cw),
            "Akurasi": acc,
            "Macro-F1": macro_f1,
            "F1 Hoaks": hoax_f1,
            "F1 Valid": valid_f1
        })
        
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_model = clf
            best_params = {"C": c, "class_weight": cw}

tuning_df = pd.DataFrame(tuning_records)
print("=== TABEL HASIL TUNING HYPERPARAMETER (DATA VALIDASI) ===")
display(tuning_df.sort_values(by="Macro-F1", ascending=False))
print(f"\\nKonfigurasi Terbaik: {best_params} dengan Macro-F1 Validasi: {best_macro_f1:.4f}")"""))

# Cell 9: Markdown Test Evaluation
cells.append(nbf.v4.new_markdown_cell("""## 5. Evaluasi Akhir Model Baseline pada Data Uji (Test Set)
Sesuai **Bab 3.4 & 3.7**, model dengan konfigurasi terbaik dievaluasi **satu kali** pada data uji yang belum pernah digunakan selama proses pelatihan dan tuning.
Kelas hoaks (1) ditetapkan sebagai kelas positif."""))

# Cell 10: Code Test Evaluation
cells.append(nbf.v4.new_code_cell("""y_test_pred = best_model.predict(X_test)
y_test_prob = best_model.predict_proba(X_test)[:, 1]

test_acc = accuracy_score(y_test, y_test_pred)
test_macro_f1 = f1_score(y_test, y_test_pred, average="macro")
test_macro_prec = precision_score(y_test, y_test_pred, average="macro")
test_macro_rec = recall_score(y_test, y_test_pred, average="macro")

print("=" * 60)
print("HASIL EVALUASI BASELINE PADA DATA UJI (TEST SET)")
print("=" * 60)
print(f"Akurasi          : {test_acc:.4f} ({test_acc * 100:.2f}%)")
print(f"Macro Precision  : {test_macro_prec:.4f}")
print(f"Macro Recall     : {test_macro_rec:.4f}")
print(f"Macro-F1         : {test_macro_f1:.4f}")
print("\\nLaporan Klasifikasi Rinci:")
print(classification_report(y_test, y_test_pred, target_names=["Valid (0)", "Hoaks (1)"], digits=4))"""))

# Cell 11: Markdown Confusion Matrix
cells.append(nbf.v4.new_markdown_cell("""## 6. Confusion Matrix & Analisis Kesalahan
Berdasarkan **Bab 2.5**:
- **True Positive (TP)**: Berita hoaks yang berhasil ditebak hoaks.
- **True Negative (TN)**: Berita valid yang berhasil ditebak valid.
- **False Positive (FP)**: Berita valid yang keliru diprediksi sebagai hoaks.
- **False Negative (FN)**: Berita hoaks yang lolos / keliru ditebak valid."""))

# Cell 12: Code Confusion Matrix
cells.append(nbf.v4.new_code_cell("""cm = confusion_matrix(y_test, y_test_pred)
tn, fp, fn, tp = cm.ravel()

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    xticklabels=["Prediksi Valid", "Prediksi Hoaks"],
    yticklabels=["Aktual Valid", "Aktual Hoaks"],
    ax=ax,
    annot_kws={"size": 14, "weight": "bold"}
)
ax.set_title("Confusion Matrix - Baseline TF-IDF + Logistic Regression", fontsize=12, pad=12)
plt.tight_layout()

fig_path = os.path.join(BASE_DIR, "reports", "figures", "02_cm_baseline.png")
os.makedirs(os.path.dirname(fig_path), exist_ok=True)
plt.savefig(fig_path, dpi=300)
plt.show()

print(f"TN: {tn:,} | FP: {fp:,}")
print(f"FN: {fn:,} | TP: {tp:,}")"""))

# Cell 13: Markdown Feature Importance
cells.append(nbf.v4.new_markdown_cell("""## 7. Analisis Kata Kunci Terpenting (*Top Informative N-grams*)
Untuk memastikan model belajar pola bahasa yang logis dan bukan sekadar *overfitting*, kita memeriksa koefisien regresi tertinggi:
- Koefisien positif tertinggi $\\to$ Kata/frasa yang paling kuat mengindikasikan berita **Hoaks**.
- Koefisien negatif terendah $\\to$ Kata/frasa yang paling kuat mengindikasikan berita **Valid**."""))

# Cell 14: Code Feature Importance
cells.append(nbf.v4.new_code_cell("""feature_names = np.array(vectorizer.get_feature_names_out())
coefs = best_model.coef_[0]

top_hoax_idx = np.argsort(coefs)[-15:][::-1]
top_valid_idx = np.argsort(coefs)[:15]

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Top Hoaks
sns.barplot(x=coefs[top_hoax_idx], y=feature_names[top_hoax_idx], palette="Reds_r", ax=axes[0])
axes[0].set_title("Top 15 N-gram Indikator Hoaks (Koefisien Positif)")
axes[0].set_xlabel("Bobot Koefisien")

# Top Valid
sns.barplot(x=np.abs(coefs[top_valid_idx]), y=feature_names[top_valid_idx], palette="Greens_r", ax=axes[1])
axes[1].set_title("Top 15 N-gram Indikator Valid (Koefisien Negatif)")
axes[1].set_xlabel("Magnitudo Bobot Koefisien")

plt.tight_layout()
feat_fig_path = os.path.join(BASE_DIR, "reports", "figures", "02_top_ngrams_baseline.png")
plt.savefig(feat_fig_path, dpi=300)
plt.show()"""))

# Cell 15: Markdown Save Artifacts
cells.append(nbf.v4.new_markdown_cell("""## 8. Penyimpanan Model & Rekapitulasi Metrik
Model dan metrik disimpan untuk perbandingan komprehensif pada Tahap 4 dan integrasi ke antarmuka web pada Tahap 5."""))

# Cell 16: Code Save Artifacts
cells.append(nbf.v4.new_code_cell("""models_dir = os.path.join(BASE_DIR, "models")
reports_dir = os.path.join(BASE_DIR, "reports")
os.makedirs(models_dir, exist_ok=True)
os.makedirs(reports_dir, exist_ok=True)

# Simpan model & vectorizer
model_artifact = {
    "vectorizer": vectorizer,
    "model": best_model,
    "best_params": best_params,
}
model_path = os.path.join(models_dir, "baseline_tfidf_lr.joblib")
joblib.dump(model_artifact, model_path)
print(f"Model baseline disimpan di: {model_path}")

# Simpan metrik ke JSON
metrics = {
    "model_name": "TF-IDF + Logistic Regression",
    "best_params": best_params,
    "accuracy": float(test_acc),
    "macro_f1": float(test_macro_f1),
    "macro_precision": float(test_macro_prec),
    "macro_recall": float(test_macro_rec),
    "class_valid": {
        "precision": float(precision_score(y_test, y_test_pred, pos_label=0)),
        "recall": float(recall_score(y_test, y_test_pred, pos_label=0)),
        "f1": float(f1_score(y_test, y_test_pred, pos_label=0)),
        "support": int((y_test == 0).sum()),
    },
    "class_hoax": {
        "precision": float(precision_score(y_test, y_test_pred, pos_label=1)),
        "recall": float(recall_score(y_test, y_test_pred, pos_label=1)),
        "f1": float(f1_score(y_test, y_test_pred, pos_label=1)),
        "support": int((y_test == 1).sum()),
    },
    "confusion_matrix": {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
}

metrics_path = os.path.join(reports_dir, "metrics_baseline.json")
with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)
print(f"Metrik evaluasi disimpan di: {metrics_path}")"""))

nb['cells'] = cells

with open('notebooks/02_baseline_tfidf_lr.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Berhasil membuat notebooks/02_baseline_tfidf_lr.ipynb")
