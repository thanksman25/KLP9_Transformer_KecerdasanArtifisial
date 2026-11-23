# DETEKSI BERITA HOAKS BERBAHASA INDONESIA MENGGUNAKAN TRANSFORMER (INDOBERT)

**Tugas Besar Mata Kuliah Kecerdasan Artifisial (2026)**  
**Jurusan Informatika, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Syiah Kuala**

### 👥 Anggota Kelompok 9:
1. **Raisa Salsa Nabila** (NIM: 2408107010007)
2. **Thary Nabila Jannatul Rizki** (NIM: 2408107010009)
3. **Abdan Syakura Bin Yasir** (NIM: 2408107010014)
4. **Aulia Luthfi** (NIM: 2408107010033)
5. **Yogi Wanda Putra** (NIM: 2408107010056)

---

## 📖 Ringkasan Proyek
Proyek ini bertujuan untuk membangun, mengevaluasi, dan membandingkan sistem deteksi berita hoaks berbahasa Indonesia secara otomatis menggunakan arsitektur mutakhir **Transformer (Fine-Tuning IndoBERT)** terhadap model **Baseline (TF-IDF + Logistic Regression)**. 

Seluruh alur eksperimen dirancang secara terstruktur dan transparan mengikuti kaidah metodologi penelitian pada **Bab I hingga Bab V**, bebas dari kebocoran data (*data leakage*), serta diimplementasikan ke dalam **antarmuka web interaktif berbasis Streamlit**.

---

## 🏆 Hasil Performa Utama (Evaluasi Test Set: 3.132 Berita)

Pengujian dilakukan secara ketat (*apple-to-apple*) pada data uji independen yang belum pernah dilihat oleh kedua model saat proses pelatihan:

| Metrik Evaluasi | Baseline (TF-IDF + Logistic Regression) | Model Deep Learning (IndoBERT Base) | Selisih Keunggulan IndoBERT |
| :--- | :---: | :---: | :---: |
| **Akurasi Global** | 98,44% | **99,20%** | **+0,76%** |
| **Macro-F1 (Metrik Utama)** | 0,9824 | **0,9910** | **+0,0086** |
| **Macro Precision** | 0,9797 | **0,9909** | **+0,0112** |
| **Macro Recall** | 0,9854 | **0,9911** | **+0,0057** |
| **F1-Score (Kelas Valid)** | 0,9882 | **0,9940** | **+0,0058** |
| **F1-Score (Kelas Hoaks)** | 0,9766 | **0,9879** | **+0,0113** |
| **False Positive (FP)** | 37 berita | **13 berita** | **Turun 64,8% (Jauh Lebih Andal)** |
| **False Negative (FN)** | 12 berita | **12 berita** | Setara |

> **Keputusan Uji Hipotesis (Bab 2.8):**  
> **TOLAK $H_0$ dan TERIMA $H_1$**. Terbukti secara empiris bahwa pemodelan representasi kontekstual dua arah (*bidirectional self-attention*) pada IndoBERT menghasilkan performa klasifikasi yang lebih tinggi dan secara drastis mengurangi kekeliruan memvonis berita valid sebagai hoaks (*False Positive*).

---

## 🛠️ Rincian Lengkap Apa Saja yang Telah Dikerjakan (Tahap demi Tahap)

### Tahap 1: Prapemrosesan Data & Stratified Splitting
*Dokumentasi: [notebooks/01_data_preprocessing.ipynb](notebooks/01_data_preprocessing.ipynb) dan [src/preprocess.py](src/preprocess.py)*
1. **Penggabungan 4 Sumber Dataset Terkurasi**:
   - Berita Hoaks: **TurnBackHoax (MAFINDO)** sebanyak 10.381 baris (Label 1).
   - Berita Valid: **CNN Indonesia** (9.630 baris), **Kompas** (4.750 baris), dan **Tempo** (6.592 baris) (Label 0).
   - Total awal: **31.353 baris**.
2. **Pencegahan Kebocoran Data (*Data Leakage Prevention*)**:
   - Judul berita pada TurnBackHoax dibersihkan dari tag penanda verifikasi fakta seperti `[SALAH]`, `[DISINFORMASI]`, `[KLARIFIKASI]`, `(HOAKS)` menggunakan *Regular Expression*. Hal ini memastikan model tidak sekadar menghafal kata kunci pembuka untuk menebak hoaks.
3. **Pembersihan Semantik Konten**:
   - Menggabungkan judul berita dan isi narasi secara konsisten.
   - Normalisasi spasi, *whitespace*, dan karakter kontrol non-teks.
   - Mempertahankan kata negasi bermakna (*bukan, tidak, belum*) dan tanda baca penting.
   - Membuang data kosong / terlalu pendek (< 10 karakter): 27 baris dibuang.
   - Menghapus data duplikat teks: 15 baris dibuang.
   - **Total data bersih final: 31.311 baris** (20.945 Valid dan 10.366 Hoaks).
4. **Pembagian Dataset Terstratifikasi (*Stratified Split*)**:
   - Membagi data dengan rasio **80% Latih : 10% Validasi : 10% Uji** menggunakan `random_state = 42`:
     - **Data Latih (Train)**: 25.048 baris (16.755 Valid, 8.293 Hoaks) $\to$ `data/train.csv`
     - **Data Validasi (Val)**: 3.131 baris (2.095 Valid, 1.036 Hoaks) $\to$ `data/val.csv`
     - **Data Uji (Test)**: 3.132 baris (2.096 Valid, 1.036 Hoaks) $\to$ `data/test.csv`
   - Visualisasi distribusi kelas dan panjang kata disimpan di `reports/figures/01_distribusi_dataset.png`.

---

### Tahap 2: Model Baseline (TF-IDF + Logistic Regression)
*Dokumentasi: [notebooks/02_baseline_tfidf_lr.ipynb](notebooks/02_baseline_tfidf_lr.ipynb) dan [src/baseline.py](src/baseline.py)*
1. **Ekstraksi Fitur TF-IDF**:
   - Menggunakan kombinasi unigram dan bigram (`ngram_range=(1, 2)`) dengan `min_df=3` dan batas maksimum 50.000 fitur.
   - `sublinear_tf=True` diterapkan untuk meredam frekuensi term yang sangat dominan.
   - Kosakata TF-IDF **hanya dipelajari (*fit*) pada Data Latih**, lalu digunakan untuk mentransformasikan data validasi dan data uji tanpa *leakage*.
2. **Hyperparameter Tuning pada Data Validasi**:
   - Menguji kombinasi parameter regularisasi $C \in [0.01, 0.1, 1.0, 5.0, 10.0]$ dan pembobotan kelas `class_weight` (`'balanced'` vs `None`).
   - Berdasarkan kriteria Macro-F1 tertinggi, konfigurasi optimal terpilih adalah:  
     $$\mathbf{C = 10.0}, \quad \mathbf{class\_weight = \text{'balanced'}}$$
3. **Evaluasi Akhir pada Test Set**:
   - Akurasi: **98,44%** | Macro-F1: **0,9824**
   - Confusion Matrix: True Negative (2.059), False Positive (37), False Negative (12), True Positive (1.024).
4. **Analisis N-Gram Informatif (*Feature Importance*)**:
   - Mengidentifikasi 15 bobot koefisien positif tertinggi (indikator hoaks) dan 15 bobot negatif terendah (indikator valid jurnalistik).
   - Visualisasi disimpan di `reports/figures/02_cm_baseline.png` dan `reports/figures/02_top_ngrams_baseline.png`.
   - Artefak model disimpan di `models/baseline_tfidf_lr.joblib`.

---

### Tahap 3: Fine-Tuning Transformer (IndoBERT)
*Dokumentasi: [notebooks/03_indobert_finetuning.ipynb](notebooks/03_indobert_finetuning.ipynb) dan [src/train_indobert.py](src/train_indobert.py)*
1. **Arsitektur Model**:
   - *Pretrained Checkpoint*: `indobenchmark/indobert-base-p1` (124M parameter) yang telah dilatih pada korpus Indo4B.
   - *Classification Head*: Lapisan klasifikasi biner linier di atas representasi vektor token `[CLS]`.
2. **Konfigurasi Pelatihan & Optimalisasi Komputasi (GPU RTX 2050 4GB)**:
   - *Sequence Length*: Maksimum 128 token dengan *padding* dan *truncation*.
   - *Effective Batch Size*: 16 (Batch size 8 dengan *Gradient Accumulation Steps* = 2).
   - *Optimizer*: AdamW dengan *Weight Decay* 0,01 dan *Linear Warmup* (10% langkah awal).
   - *Learning Rate*: $2 \times 10^{-5}$.
   - *Mixed Precision*: **FP16 Autocast** (mempercepat komputasi GPU 2x lipat).
   - *Memory Optimization*: **Gradient Checkpointing** diaktifkan, memangkas memori aktivasi hingga 70% sehingga stabil di 2,7 GB VRAM tanpa *Out of Memory*.
3. **Penyimpanan Checkpoint Terbaik Berdasarkan Validasi**:
   - Evaluasi dilakukan per epoch pada data validasi.
   - Epoch 1: Val Loss 0,0480 | Val Macro-F1 0,9866
   - Epoch 2: Val Loss 0,0284 | **Val Macro-F1 0,9921** (Puncak performa, checkpoint disimpan).
4. **Evaluasi Akhir Test Set Menggunakan Checkpoint Terbaik**:
   - Akurasi: **99,20%** | Macro-F1: **0,9910**
   - Confusion Matrix: True Negative (2.083), False Positive (13), False Negative (12), True Positive (1.024).
   - Visualisasi kurva pelatihan dan matriks kebingungan disimpan di `reports/figures/03_training_curves_indobert.png` dan `reports/figures/03_cm_indobert.png`.
   - Bobot model tersimpan di direktori `models/best_indobert/`.

---

### Tahap 4: Analisis Komparatif & Pengujian Hipotesis
*Dokumentasi: [notebooks/04_evaluation_comparison.ipynb](notebooks/04_evaluation_comparison.ipynb)*
1. **Perbandingan Metrik Lengkap**:
   - Membandingkan metrik global, metrik per-kelas, dan confusion matrix kedua model secara berdampingan (*side-by-side*).
2. **Error Analysis (Analisis Kesalahan)**:
   - **Kelemahan Model Baseline**: Menghasilkan 37 *False Positive* karena model berbasis frekuensi kata mudah terkecoh saat artikel valid mengutip kata-kata provokatif dalam konteks sanggahan resmi.
   - **Keunggulan IndoBERT**: Berhasil menurunkan *False Positive* menjadi 13 kasus (penurunan 64,8%) karena mekanisme *self-attention* membaca keseluruhan klausa kalimat dan memahami konteks kutipan jurnalistik.
   - **Analisis Kasus False Negative (12 kasus)**: Merupakan artikel hoaks yang meniru gaya bahasa formal media massa (*sophisticated hoax*).
3. **Visualisasi**:
   - Grafik batang perbandingan metrik dan kesalahan klasifikasi disimpan di `reports/figures/04_perbandingan_model.png`.

---

### Tahap 5: Implementasi Antarmuka Web (Streamlit)
*Dokumentasi: [app.py](app.py)*
1. **Fitur Antarmuka Pengguna**:
   - **Model Selector**: Pengguna dapat memilih model inferensi antara IndoBERT (Transformer) atau Baseline (TF-IDF + LR).
   - **Quick Sample Buttons (Presets)**: Tombol sekali klik untuk mencoba sampel hoaks WhatsApp, berita valid proyek tol, dan berita valid imunisasi Kemenkes.
   - **Output Dinamis**:
     - Badge status deteksi berwarna: 🔴 **HOAKS / BERITA PALSU** atau 🟢 **VALID / FAKTUAL**.
     - Skor tingkat keyakinan (*confidence score*) dan progress bar probabilitas kedua kelas.
   - **Peringatan Metodologis (Bab 3.8)**: Menampilkan kotak *disclaimer* bahwa sistem bekerja berbasis pola bahasa teks dari data latih dan bukan merupakan mesin verifikasi fakta eksternal mandiri.

---

### Tahap 6: Penyusunan Dokumen Laporan Lengkap (Bab I - V)
*Dokumentasi: [reports/LAPORAN_LENGKAP_KELOMPOK_9.docx](reports/LAPORAN_LENGKAP_KELOMPOK_9.docx) dan [reports/LAPORAN_LENGKAP_KELOMPOK_9.md](reports/LAPORAN_LENGKAP_KELOMPOK_9.md)*
1. **Bab I (Pendahuluan)**: Latar belakang, 4 rumusan masalah, 4 tujuan penelitian, manfaat, dan 5 batasan masalah.
2. **Bab II (Tinjauan Pustaka)**: Konsep berita hoaks, klasifikasi teks, TF-IDF & LR, Transformer BERT & IndoBERT, metrik evaluasi, sintesis literatur, dan perumusan hipotesis statistika ($H_0$ dan $H_1$).
3. **Bab III (Metode Penelitian)**: Dilengkapi dengan statistik data aktual (31.353 awal $\to$ 31.311 final), rincian fitur input, prosedur *data leakage prevention*, dan arsitektur model.
4. **Bab IV (Hasil dan Pembahasan)**: Menguraikan hasil prapemrosesan, hasil tuning baseline, kurva konvergensi fine-tuning IndoBERT, tabel perbandingan komparatif, pengujian hipotesis, dan analisis kesalahan (*error analysis*).
5. **Bab V (Kesimpulan dan Saran)**: Menjawab tuntas keempat rumusan masalah serta memberikan rekomendasi pengembangan masa depan (Multimodal, RAG, Explainable AI).
6. **Daftar Pustaka**: Format APA/IEEE terstandarisasi.

---

## 📁 Struktur Direktori Proyek

```plaintext
KLP9_Transformer_KecerdasanArtifisial/
│
├── archive/                                # Dataset terkurasi (Cleaned, RAW, Summarized)
│   ├── Cleaned/                            # Dataset Excel bersih per sumber
│   ├── RAW/                                # Dataset Excel mentah
│   └── Summarized/                         # Dataset ringkasan
│
├── data/                                   # Dataset partisi eksperimen (Stratified 80:10:10)
│   ├── dataset_cleaned.csv                 # 31.311 baris total data bersih
│   ├── train.csv                           # 25.048 baris data latih (80%)
│   ├── val.csv                             # 3.131 baris data validasi (10%)
│   └── test.csv                            # 3.132 baris data uji (10%)
│
├── notebooks/                              # Jupyter Notebooks interaktif per tahap
│   ├── 01_data_preprocessing.ipynb         # Eksplorasi, pembersihan data & split
│   ├── 02_baseline_tfidf_lr.ipynb          # Fitting, tuning & evaluasi baseline
│   ├── 03_indobert_finetuning.ipynb        # Fine-tuning IndoBERT pada GPU
│   └── 04_evaluation_comparison.ipynb      # Perbandingan performa & uji hipotesis
│
├── src/                                    # Modul script Python mandiri
│   ├── preprocess.py                       # Pipeline prapemrosesan data
│   ├── baseline.py                         # Pipeline model baseline
│   └── train_indobert.py                   # Pipeline pelatihan IndoBERT
│
├── models/                                 # Model tersimpan siap pakai
│   ├── baseline_tfidf_lr.joblib            # Artefak Vectorizer + Logistic Regression
│   └── best_indobert/                      # Checkpoint bobot Transformer IndoBERT
│       ├── model.safetensors
│       ├── config.json
│       ├── tokenizer.json
│       └── vocab.txt
│
├── reports/                                # Dokumen laporan, metrik, & visualisasi
│   ├── LAPORAN_LENGKAP_KELOMPOK_9.docx     # Laporan lengkap format Microsoft Word
│   ├── LAPORAN_LENGKAP_KELOMPOK_9.md       # Laporan lengkap format Markdown
│   ├── metrics_baseline.json               # Rekap metrik JSON Baseline
│   ├── metrics_indobert.json               # Rekap metrik JSON IndoBERT
│   ├── summary_comparison.json             # Rekap komparasi JSON
│   └── figures/                            # Gambar grafik resolusi tinggi (300 DPI)
│       ├── 01_distribusi_dataset.png
│       ├── 02_cm_baseline.png
│       ├── 02_top_ngrams_baseline.png
│       ├── 03_cm_indobert.png
│       ├── 03_training_curves_indobert.png
│       └── 04_perbandingan_model.png
│
├── app.py                                  # Aplikasi antarmuka web Streamlit
├── README.md                               # Panduan lengkap proyek
└── scripts/                                # Script pembangun notebook
```

---

## 🚀 Panduan Menjalankan Proyek

### 1. Menjalankan Aplikasi Web (Streamlit)
Untuk mencoba langsung sistem deteksi berita melalui antarmuka web:
```powershell
streamlit run app.py
```
Aplikasi akan otomatis terbuka di peramban web (*browser*) Anda pada alamat: `http://localhost:8501`.

### 2. Membuka dan Menjalankan Jupyter Notebook
Seluruh notebook di dalam folder `notebooks/` sudah memiliki output tabel dan gambar. Jika ingin menjalankannya ulang sel per sel di VS Code atau Jupyter Lab:
1. Buka folder proyek di VS Code.
2. Buka notebook yang diinginkan (misal `notebooks/01_data_preprocessing.ipynb`).
3. Pilih Python Kernel yang aktif (`Python 3.13.7` dengan GPU CUDA).
4. Klik **Run All**.

### 3. Menjalankan Melalui Terminal (CLI)
Jika ingin menjalankan pipeline langsung lewat skrip Python:
- Prapemrosesan Data: `python src/preprocess.py`
- Pelatihan Baseline: `python src/baseline.py`
- Pelatihan IndoBERT: `python src/train_indobert.py`
