import nbformat as nbf
import os

os.makedirs('notebooks', exist_ok=True)

nb = nbf.v4.new_notebook()
cells = []

# Cell 1: Markdown Title
cells.append(nbf.v4.new_markdown_cell("""# TAHAP 1: PRAPEMROSESAN DATA DAN PEMBAGIAN DATASET
### Proyek: Deteksi Berita Hoaks Berbahasa Indonesia Menggunakan Transformer
**Kelompok 9 - Kecerdasan Artifisial, Universitas Syiah Kuala (2026)**

Notebook ini mengimplementasikan metodologi eksperimen sesuai ketentuan pada:
- **Bab 3.2 (Data dan Unit Analisis)**
- **Bab 3.4 (Tahapan Penelitian)**
- **Bab 3.5 (Prapemrosesan Data)**

---
### Ringkasan Tahapan:
1. **Pemuatan Dataset Terkurasi**: TurnBackHoax (Hoaks/1) dan CNN, Kompas, Tempo (Valid/0).
2. **Pencegahan Data Leakage**: Membersihkan tag verifikasi fakta seperti `[SALAH]`, `[DISINFORMASI]`, `[KLARIFIKASI]` pada judul agar model tidak sekadar menghafal label.
3. **Pembersihan Konten & Normalisasi**: Penggabungan judul dan narasi berita, normalisasi spasi dan karakter kontrol, tanpa menghapus negasi penting (*bukan*, *tidak*, *belum*).
4. **Penyaringan Kualitas**: Membuang artikel yang terlalu pendek (< 10 karakter) dan menghapus entri duplikat.
5. **Stratified Splitting**: Membagi dataset secara proporsional menjadi 80% Data Latih, 10% Data Validasi, dan 10% Data Uji dengan `random_state=42`.
6. **Eksplorasi Statistik & Visualisasi**: Analisis distribusi kelas dan panjang teks.
7. **Penyimpanan Data Bersih**: Menyimpan hasil partisi ke folder `data/`."""))

# Cell 2: Code Imports
cells.append(nbf.v4.new_code_cell("""# 1. Mengimpor pustaka yang diperlukan
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Konfigurasi visualisasi
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)
print("Pustaka berhasil diimpor!")"""))

# Cell 3: Markdown Load Data
cells.append(nbf.v4.new_markdown_cell("""## 2. Eksplorasi & Pemuatan Dataset dari `archive/Cleaned`
Dataset yang digunakan mencakup 4 sumber berita berbahasa Indonesia:
- **TurnBackHoax (MAFINDO)**: Dataset fakta yang mengumpulkan klaim hoaks (Label 1 = Hoaks).
- **CNN Indonesia**: Portal berita arus utama (Label 0 = Valid).
- **Kompas**: Portal berita arus utama (Label 0 = Valid).
- **Tempo**: Portal berita arus utama (Label 0 = Valid)."""))

# Cell 4: Code Load Data
cells.append(nbf.v4.new_code_cell("""# Menentukan root direktori proyek secara dinamis
BASE_DIR = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()

path_tbh = os.path.join(BASE_DIR, "archive", "Cleaned", "dataset_turnbackhoax_10_cleaned.xlsx")
path_cnn = os.path.join(BASE_DIR, "archive", "Cleaned", "dataset_cnn_10k_cleaned.xlsx")
path_kompas = os.path.join(BASE_DIR, "archive", "Cleaned", "dataset_kompas_4k_cleaned.xlsx")
path_tempo = os.path.join(BASE_DIR, "archive", "Cleaned", "dataset_tempo_6k_cleaned.xlsx")

raw_tbh = pd.read_excel(path_tbh)
raw_cnn = pd.read_excel(path_cnn)
raw_kompas = pd.read_excel(path_kompas)
raw_tempo = pd.read_excel(path_tempo)

print(f"TurnBackHoax : {len(raw_tbh):,} baris, kolom: {list(raw_tbh.columns)}")
print(f"CNN Indonesia: {len(raw_cnn):,} baris, kolom: {list(raw_cnn.columns)}")
print(f"Kompas       : {len(raw_kompas):,} baris, kolom: {list(raw_kompas.columns)}")
print(f"Tempo        : {len(raw_tempo):,} baris, kolom: {list(raw_tempo.columns)}")"""))

# Cell 5: Markdown Data Leakage
cells.append(nbf.v4.new_markdown_cell("""## 3. Pencegahan *Data Leakage* pada Judul Berita
Pada dataset TurnBackHoax, sebagian besar judul berita diawali dengan label kurung seperti `[SALAH]`, `[DISINFORMASI]`, `(SALAH)`, dll. 
Sesuai **Bab 3.5**, kita harus menghapus tag tersebut agar model Transformer maupun Logistic Regression mempelajari makna semantik kalimat, bukan sekadar melihat kata penanda tersebut."""))

# Cell 6: Code Sample Leakage
cells.append(nbf.v4.new_code_cell("""# Contoh judul TurnBackHoax sebelum dibersihkan
print("Contoh 5 judul awal TurnBackHoax:")
for i, title in enumerate(raw_tbh["Title"].head(5), 1):
    print(f"{i}. {title}")"""))

# Cell 7: Markdown Cleaning Functions
cells.append(nbf.v4.new_markdown_cell("""## 4. Fungsi Pembersihan Teks
Aturan pembersihan:
1. `clean_hoax_title`: Menghapus tag kurung pembuka verifikasi fakta dengan Regular Expression.
2. `normalize_whitespace`: Merapikan karakter spasi, enter, dan tab yang berulang.
3. Penggabungan judul dan isi teks secara konsisten."""))

# Cell 8: Code Cleaning Functions
cells.append(nbf.v4.new_code_cell("""def clean_hoax_title(title: str) -> str:
    \"\"\"Menghapus tag verifikasi fakta dari judul berita hoaks.\"\"\"
    if not isinstance(title, str):
        return ""
    pattern_bracket = r"^\[(?:SALAH|DISINFORMASI|KLARIFIKASI|HOAKS|HOAX|BENAR|MISINFORMASI|SATIR|PARODI|MANIPULASI)[^\]]*\]\s*"
    pattern_paren = r"^\((?:SALAH|DISINFORMASI|KLARIFIKASI|HOAKS|HOAX|BENAR|MISINFORMASI|SATIR|PARODI|MANIPULASI)[^\)]*\)\s*"
    cleaned = re.sub(pattern_bracket, "", title, flags=re.IGNORECASE)
    cleaned = re.sub(pattern_paren, "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()

def normalize_whitespace(text: str) -> str:
    \"\"\"Merapikan spasi berlebih.\"\"\"
    if not isinstance(text, str):
        return ""
    return re.sub(r"\\s+", " ", text).strip()

# Uji coba fungsi pembersihan pada judul pertama
sample_raw = raw_tbh["Title"].iloc[0]
sample_clean = clean_hoax_title(sample_raw)
print(f"Sebelum : {sample_raw}")
print(f"Sesudah : {sample_clean}")"""))

# Cell 9: Markdown Merge & Harmonize
cells.append(nbf.v4.new_markdown_cell("""## 5. Standardisasi dan Penggabungan Data
Membentuk struktur data terpadu:
- `text`: Representasi teks lengkap (gabungan judul dan isi berita).
- `label`: Biner (`1` untuk Hoaks, `0` untuk Valid).
- `source`: Nama media asal."""))

# Cell 10: Code Merge & Harmonize
cells.append(nbf.v4.new_code_cell("""# 1. TurnBackHoax (Label 1 = Hoaks)
tbh_records = []
for _, row in raw_tbh.iterrows():
    c_title = clean_hoax_title(str(row["Title"]))
    c_narasi = (
        str(row["Clean Narasi"])
        if pd.notna(row["Clean Narasi"]) and str(row["Clean Narasi"]).strip() != ""
        else ""
    )
    combined = (c_title + " " + c_narasi).strip()
    tbh_records.append({"text": normalize_whitespace(combined), "label": 1, "source": "turnbackhoax"})
df_tbh = pd.DataFrame(tbh_records)

# 2. CNN Indonesia (Label 0 = Valid)
cnn_records = []
for _, row in raw_cnn.iterrows():
    text_content = str(row["text_new"]) if pd.notna(row["text_new"]) else str(row.get("Title", ""))
    cnn_records.append({"text": normalize_whitespace(text_content), "label": 0, "source": "cnn"})
df_cnn = pd.DataFrame(cnn_records)

# 3. Kompas (Label 0 = Valid)
kompas_records = []
for _, row in raw_kompas.iterrows():
    text_content = str(row["text_new"]) if pd.notna(row["text_new"]) else str(row.get("Title", ""))
    kompas_records.append({"text": normalize_whitespace(text_content), "label": 0, "source": "kompas"})
df_kompas = pd.DataFrame(kompas_records)

# 4. Tempo (Label 0 = Valid)
tempo_records = []
for _, row in raw_tempo.iterrows():
    text_content = str(row["text_new"]) if pd.notna(row["text_new"]) else str(row.get("Title", ""))
    tempo_records.append({"text": normalize_whitespace(text_content), "label": 0, "source": "tempo"})
df_tempo = pd.DataFrame(tempo_records)

# Menggabungkan seluruh data
df_combined = pd.concat([df_tbh, df_cnn, df_kompas, df_tempo], ignore_index=True)
print(f"Total baris gabungan: {len(df_combined):,}")"""))

# Cell 11: Markdown Quality Filtering
cells.append(nbf.v4.new_markdown_cell("""## 6. Penyaringan Teks Kosong & Penghapusan Duplikat
Sesuai kriteria eksklusi di **Bab 3.2**, teks yang terlalu pendek (<10 karakter) atau merupakan duplikasi teks berita yang identik dihapus dari dataset."""))

# Cell 12: Code Quality Filtering
cells.append(nbf.v4.new_code_cell("""# 1. Hapus teks sangat pendek
df_filtered = df_combined[df_combined["text"].str.len() >= 10].copy()
dropped_short = len(df_combined) - len(df_filtered)

# 2. Hapus duplikasi teks
dup_count = df_filtered.duplicated(subset=["text"]).sum()
df_clean = df_filtered.drop_duplicates(subset=["text"]).reset_index(drop=True)

print(f"Teks dibuang karena terlalu pendek (<10 char): {dropped_short}")
print(f"Data duplikat yang dihapus: {dup_count}")
print(f"Total data bersih final: {len(df_clean):,} baris")
print("\\nRincian per sumber:")
print(df_clean.groupby(["source", "label"]).size())"""))

# Cell 13: Markdown Stratified Splitting
cells.append(nbf.v4.new_markdown_cell("""## 7. Pembagian Dataset Terstratifikasi (*Stratified Split*)
Sesuai rancangan di **Bab 3.4**:
- **80% Data Latih (Train)**: Untuk fitting model baseline & fine-tuning IndoBERT.
- **10% Data Validasi (Validation)**: Untuk tuning hyperparameter dan pemilihan checkpoint terbaik berdasarkan Macro-F1.
- **10% Data Uji (Test)**: Untuk evaluasi akhir yang tidak pernah dilihat model saat pelatihan.
- `random_state=42` untuk memastikan seluruh hasil dapat direproduksi (*reproducible*)."""))

# Cell 14: Code Stratified Splitting
cells.append(nbf.v4.new_code_cell("""# Split 80% train dan 20% temp
train_df, temp_df = train_test_split(
    df_clean, test_size=0.20, random_state=42, stratify=df_clean["label"]
)

# Split 20% temp menjadi 50% val (10% total) dan 50% test (10% total)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=42, stratify=temp_df["label"]
)

print(f"Train set : {len(train_df):,} baris ({len(train_df)/len(df_clean)*100:.1f}%)")
print(f"Val set   : {len(val_df):,} baris ({len(val_df)/len(df_clean)*100:.1f}%)")
print(f"Test set  : {len(test_df):,} baris ({len(test_df)/len(df_clean)*100:.1f}%)")

# Tabel rekapitulasi distribusi kelas
dist_summary = pd.DataFrame({
    "Train (80%)": train_df["label"].value_counts(),
    "Val (10%)": val_df["label"].value_counts(),
    "Test (10%)": test_df["label"].value_counts(),
    "Total (100%)": df_clean["label"].value_counts()
}, index=[0, 1])
dist_summary.index = ["Valid (0)", "Hoaks (1)"]
print("\\nRekapitulasi Distribusi Kelas:")
print(dist_summary)"""))

# Cell 15: Markdown Visualizations
cells.append(nbf.v4.new_markdown_cell("""## 8. Visualisasi Distribusi Kelas & Karakteristik Teks
Visualisasi ini memvalidasi bahwa rasio kelas terjaga konsisten di ketiga subset data, dan menyajikan gambaran sebaran panjang teks dalam dataset."""))

# Cell 16: Code Visualizations
cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Barplot Distribusi Kelas antar Split
split_plot_data = pd.DataFrame({
    "Subset": ["Train"] * 2 + ["Val"] * 2 + ["Test"] * 2,
    "Kelas": ["Valid (0)", "Hoaks (1)"] * 3,
    "Jumlah": [
        (train_df["label"] == 0).sum(), (train_df["label"] == 1).sum(),
        (val_df["label"] == 0).sum(), (val_df["label"] == 1).sum(),
        (test_df["label"] == 0).sum(), (test_df["label"] == 1).sum()
    ]
})
sns.barplot(data=split_plot_data, x="Subset", y="Jumlah", hue="Kelas", palette=["#2ecc71", "#e74c3c"], ax=axes[0])
axes[0].set_title("Distribusi Kelas pada Train, Val, dan Test Set")
axes[0].set_ylabel("Jumlah Berita")

# Plot 2: Histogram Distribusi Jumlah Kata per Berita
df_clean["word_count"] = df_clean["text"].apply(lambda x: len(x.split()))
sns.histplot(data=df_clean, x="word_count", hue="label", bins=40, kde=True,
             palette=["#2ecc71", "#e74c3c"], ax=axes[1], common_norm=False)
axes[1].set_xlim(0, 500)
axes[1].set_title("Distribusi Jumlah Kata per Berita (0-500 kata)")
axes[1].set_xlabel("Jumlah Kata")
axes[1].set_ylabel("Frekuensi")
axes[1].legend(title="Kelas", labels=["Hoaks (1)", "Valid (0)"])

plt.tight_layout()
fig_dir = os.path.join(BASE_DIR, "reports", "figures")
os.makedirs(fig_dir, exist_ok=True)
plt.savefig(os.path.join(fig_dir, "01_distribusi_dataset.png"), dpi=300)
plt.show()"""))

# Cell 17: Markdown Save
cells.append(nbf.v4.new_markdown_cell("""## 9. Penyimpanan Dataset Bersih ke Folder `data/`
File yang diekspor siap digunakan untuk pelatihan model di tahap selanjutnya:
- `data/dataset_cleaned.csv`
- `data/train.csv`
- `data/val.csv`
- `data/test.csv`"""))

# Cell 18: Code Save
cells.append(nbf.v4.new_code_cell("""data_dir = os.path.join(BASE_DIR, "data")
os.makedirs(data_dir, exist_ok=True)

df_clean[["text", "label", "source"]].to_csv(os.path.join(data_dir, "dataset_cleaned.csv"), index=False, encoding="utf-8")
train_df[["text", "label", "source"]].to_csv(os.path.join(data_dir, "train.csv"), index=False, encoding="utf-8")
val_df[["text", "label", "source"]].to_csv(os.path.join(data_dir, "val.csv"), index=False, encoding="utf-8")
test_df[["text", "label", "source"]].to_csv(os.path.join(data_dir, "test.csv"), index=False, encoding="utf-8")

print(f"Seluruh dataset bersih berhasil disimpan di: {data_dir}")"""))

nb['cells'] = cells

with open('notebooks/01_data_preprocessing.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Berhasil membuat notebooks/01_data_preprocessing.ipynb")
