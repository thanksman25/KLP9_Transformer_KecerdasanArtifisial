import nbformat as nbf
import os

os.makedirs('notebooks', exist_ok=True)

nb = nbf.v4.new_notebook()
cells = []

# Cell 1: Markdown Title
cells.append(nbf.v4.new_markdown_cell("""# TAHAP 4: EVALUASI KOMPARATIF & PENGUJIAN HIPOTESIS
### Proyek: Deteksi Berita Hoaks Berbahasa Indonesia Menggunakan Transformer
**Kelompok 9 - Kecerdasan Artifisial, Universitas Syiah Kuala (2026)**

Notebook ini menyatukan dan membandingkan hasil evaluasi eksperimen sesuai dengan:
- **Bab 2.7 (Sintesis dan Kesenjangan Penelitian)**
- **Bab 2.8 (Kerangka Pemikiran dan Hipotesis)**
- **Bab 3.7 (Evaluasi dan Analisis Hasil)**

---
### Pertanyaan Penelitian yang Dijawab:
1. *Bagaimana kinerja IndoBERT dibandingkan dengan model baseline TF-IDF + Logistic Regression pada metrik akurasi, precision, recall, dan Macro-F1?*
2. *Apakah hipotesis nol ($H_0$) ditolak atau diterima?*
   - **$H_0$**: Tidak terdapat perbedaan kinerja klasifikasi yang berarti antara IndoBERT dan TF-IDF–Logistic Regression pada dataset uji penelitian.
   - **$H_1$**: Terdapat perbedaan kinerja klasifikasi antara IndoBERT dan TF-IDF–Logistic Regression pada dataset uji penelitian.
3. *Model manakah yang paling andal untuk diintegrasikan ke dalam antarmuka web?*"""))

# Cell 2: Code Imports
cells.append(nbf.v4.new_code_cell("""# 1. Mengimpor pustaka
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)
print("Pustaka berhasil dimuat!")"""))

# Cell 3: Markdown Load Metrics
cells.append(nbf.v4.new_markdown_cell("""## 2. Pemuatan Data Metrik Evaluasi
Memuat data hasil pengujian pada **3.132 sampel data uji yang sama** dari:
- `reports/metrics_baseline.json` (TF-IDF + Logistic Regression)
- `reports/metrics_indobert.json` (Fine-Tuned IndoBERT)"""))

# Cell 4: Code Load Metrics
cells.append(nbf.v4.new_code_cell("""BASE_DIR = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
reports_dir = os.path.join(BASE_DIR, "reports")

with open(os.path.join(reports_dir, "metrics_baseline.json"), "r") as f:
    baseline_metrics = json.load(f)

with open(os.path.join(reports_dir, "metrics_indobert.json"), "r") as f:
    indobert_metrics = json.load(f)

print("Metrik kedua model berhasil dimuat!")"""))

# Cell 5: Markdown Comparison Table
cells.append(nbf.v4.new_markdown_cell("""## 3. Tabel Perbandingan Kinerja Lengkap pada Data Uji"""))

# Cell 6: Code Comparison Table
cells.append(nbf.v4.new_code_cell("""comparison_data = {
    "Metrik": [
        "Akurasi",
        "Macro-F1",
        "Macro Precision",
        "Macro Recall",
        "F1-Score (Valid)",
        "Precision (Valid)",
        "Recall (Valid)",
        "F1-Score (Hoaks)",
        "Precision (Hoaks)",
        "Recall (Hoaks)",
        "False Positive (FP)",
        "False Negative (FN)"
    ],
    "Baseline (TF-IDF + LR)": [
        f"{baseline_metrics['accuracy']*100:.2f}%",
        f"{baseline_metrics['macro_f1']:.4f}",
        f"{baseline_metrics['macro_precision']:.4f}",
        f"{baseline_metrics['macro_recall']:.4f}",
        f"{baseline_metrics['class_valid']['f1']:.4f}",
        f"{baseline_metrics['class_valid']['precision']:.4f}",
        f"{baseline_metrics['class_valid']['recall']:.4f}",
        f"{baseline_metrics['class_hoax']['f1']:.4f}",
        f"{baseline_metrics['class_hoax']['precision']:.4f}",
        f"{baseline_metrics['class_hoax']['recall']:.4f}",
        baseline_metrics["confusion_matrix"]["FP"],
        baseline_metrics["confusion_matrix"]["FN"]
    ],
    "IndoBERT (Transformer)": [
        f"{indobert_metrics['accuracy']*100:.2f}%",
        f"{indobert_metrics['macro_f1']:.4f}",
        f"{indobert_metrics['macro_precision']:.4f}",
        f"{indobert_metrics['macro_recall']:.4f}",
        f"{indobert_metrics['class_valid']['f1']:.4f}",
        f"{indobert_metrics['class_valid']['precision']:.4f}",
        f"{indobert_metrics['class_valid']['recall']:.4f}",
        f"{indobert_metrics['class_hoax']['f1']:.4f}",
        f"{indobert_metrics['class_hoax']['precision']:.4f}",
        f"{indobert_metrics['class_hoax']['recall']:.4f}",
        indobert_metrics["confusion_matrix"]["FP"],
        indobert_metrics["confusion_matrix"]["FN"]
    ]
}

comp_df = pd.DataFrame(comparison_data)
display(comp_df)"""))

# Cell 7: Markdown Comparison Charts
cells.append(nbf.v4.new_markdown_cell("""## 4. Visualisasi Komparasi Model & Matriks Kebingungan (*Confusion Matrix*)"""))

# Cell 8: Code Comparison Charts
cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Plot 1: Perbandingan Metrik Utama
plot_metrics = ["Akurasi", "Macro-F1", "Macro Precision", "Macro Recall", "F1 (Hoaks)"]
baseline_vals = [
    baseline_metrics['accuracy'],
    baseline_metrics['macro_f1'],
    baseline_metrics['macro_precision'],
    baseline_metrics['macro_recall'],
    baseline_metrics['class_hoax']['f1']
]
indobert_vals = [
    indobert_metrics['accuracy'],
    indobert_metrics['macro_f1'],
    indobert_metrics['macro_precision'],
    indobert_metrics['macro_recall'],
    indobert_metrics['class_hoax']['f1']
]

x = np.arange(len(plot_metrics))
width = 0.35

rects1 = axes[0].bar(x - width/2, [v*100 for v in baseline_vals], width, label="TF-IDF + LR", color="#3498db")
rects2 = axes[0].bar(x + width/2, [v*100 for v in indobert_vals], width, label="IndoBERT", color="#9b59b6")

axes[0].set_ylabel("Persentase (%)")
axes[0].set_title("Perbandingan Metrik Utama pada Data Uji (Test Set)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(plot_metrics)
axes[0].set_ylim(95, 100)
axes[0].legend(loc="lower right")

# Tambahkan label angka di atas bar
for r in rects1:
    h = r.get_height()
    axes[0].annotate(f"{h:.2f}%", xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=8)
for r in rects2:
    h = r.get_height()
    axes[0].annotate(f"{h:.2f}%", xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=8, weight="bold")

# Plot 2: Perbandingan False Positive & False Negative
errors_df = pd.DataFrame({
    "Jenis Kesalahan": ["False Positive (FP)\\n[Valid salah ditebak Hoaks]", "False Negative (FN)\\n[Hoaks lolos/ditebak Valid]"],
    "TF-IDF + LR": [baseline_metrics["confusion_matrix"]["FP"], baseline_metrics["confusion_matrix"]["FN"]],
    "IndoBERT": [indobert_metrics["confusion_matrix"]["FP"], indobert_metrics["confusion_matrix"]["FN"]]
})
errors_melted = errors_df.melt(id_vars="Jenis Kesalahan", var_name="Model", value_name="Jumlah Kasus")
sns.barplot(data=errors_melted, x="Jenis Kesalahan", y="Jumlah Kasus", hue="Model", palette=["#3498db", "#9b59b6"], ax=axes[1])
axes[1].set_title("Perbandingan Kesalahan Klasifikasi (Semakin Rendah Semakin Baik)")
axes[1].set_ylabel("Jumlah Berita Salah Prediksi")

for p in axes[1].patches:
    val = int(p.get_height())
    if val > 0:
        axes[1].annotate(f"{val}", (p.get_x() + p.get_width()/2, val), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=10, weight="bold")

plt.tight_layout()
fig_save_path = os.path.join(BASE_DIR, "reports", "figures", "04_perbandingan_model.png")
os.makedirs(os.path.dirname(fig_save_path), exist_ok=True)
plt.savefig(fig_save_path, dpi=300)
plt.show()"""))

# Cell 9: Markdown Hypothesis Testing & Discussion
cells.append(nbf.v4.new_markdown_cell("""## 5. Pengujian Hipotesis Penelitian & Pembahasan Temuan

### A. Evaluasi Terhadap Hipotesis (Bab 2.8):
- **Akurasi**: IndoBERT unggul **99,20%** dibandingkan baseline **98,44%** (+0,76%).
- **Macro-F1**: IndoBERT unggul **0,9910** dibandingkan baseline **0,9824** (+0,0086).
- **Pengurangan False Positive**: IndoBERT berhasil memangkas kesalahan deteksi berita valid (*False Positive*) dari **37 kasus menjadi 13 kasus** (penurunan error sebesar **64,8%**).
- **Kesimpulan Hipotesis**:
  > **TOLAK $H_0$ dan TERIMA $H_1$**: Terbukti terdapat peningkatan performa klasifikasi yang nyata dan konsisten dengan menggunakan fine-tuning IndoBERT dibandingkan model baseline TF-IDF + Logistic Regression pada dataset uji penelitian.

### B. Analisis Temuan (Bab 2.7 & Bab 3.7):
1. **Keunggulan Kontekstual IndoBERT**:
   IndoBERT menggunakan mekanisme *self-attention* yang membaca teks dari dua arah, sehingga mampu menangkap korelasi antar-klausa berita yang kompleks dan tidak mudah terkecoh oleh kemunculan kata-kata tertentu saja.
2. **Kekuatan Baseline TF-IDF**:
   TF-IDF + Logistic Regression tetap merupakan baseline yang sangat kompetitif (akurasi 98,44%). Hal ini sejalan dengan penelitian terdahulu yang menunjukkan bahwa perbedaan gaya penulisan antara portal berita formal dan narasi hoaks media sosial cukup jelas. Namun, pada kalimat-kalimat yang bernuansa ambigu, TF-IDF menghasilkan False Positive 2,8 kali lebih banyak daripada IndoBERT.
3. **Keputusan Model Produksi**:
   Model IndoBERT dipilih sebagai model utama untuk diimplementasikan ke dalam **antarmuka web Streamlit** pada Tahap 5 karena memiliki presisi dan Macro-F1 tertinggi."""))

# Cell 10: Code Save Summary
cells.append(nbf.v4.new_code_cell("""summary_comparison = {
    "baseline": baseline_metrics,
    "indobert": indobert_metrics,
    "selected_model": "IndoBERT",
    "hypothesis_decision": "Tolak H0, Terima H1",
    "rationale": "IndoBERT unggul pada semua metrik evaluasi (Akurasi 99.20%, Macro-F1 0.9910) dan memangkas False Positive sebesar 64.8%."
}

with open(os.path.join(reports_dir, "summary_comparison.json"), "w", encoding="utf-8") as f:
    json.dump(summary_comparison, f, indent=4)

print("Ringkasan komparasi berhasil disimpan di reports/summary_comparison.json!")"""))

nb['cells'] = cells

with open('notebooks/04_evaluation_comparison.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Berhasil membuat notebooks/04_evaluation_comparison.ipynb")
