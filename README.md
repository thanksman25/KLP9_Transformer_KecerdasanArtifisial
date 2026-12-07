# Deteksi Berita Hoaks Berbahasa Indonesia Menggunakan Transformer IndoBERT

**Laporan Project UAS — Mata Kuliah Kecerdasan Artifisial (2026)**  
**Jurusan Informatika, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Syiah Kuala**

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue.svg)](#41-lingkungan-pengembangan)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B.svg)](#panduan-instalasi-dan-penggunaan)
[![IndoBERT](https://img.shields.io/badge/Model-indobenchmark%2Findobert--base--p1-0F2942.svg)](#37-perancangan-model-kecerdasan-artifisial)

### Anggota Kelompok 9
| No | Nama Lengkap | NIM |
| :---: | :--- | :---: |
| 1 | **Raisa Salsa Nabila** | `2408107010007` |
| 2 | **Thary Nabila Jannatul Rizki** | `2408107010009` |
| 3 | **Abdan Syakura Bin Yasir** | `2408107010014` |
| 4 | **Aulia Luthfi** | `2408107010033` |
| 5 | **Yogi Wanda Putra** | `2408107010056` |

---

## Daftar Isi
- [BAB I. Pendahuluan](#bab-i-pendahuluan)
- [BAB II. Landasan Teori](#bab-ii-landasan-teori)
- [BAB III. Metodologi dan Perancangan Sistem](#bab-iii-metodologi-dan-perancangan-sistem)
- [BAB IV. Implementasi dan Pengujian](#bab-iv-implementasi-dan-pengujian)
- [BAB V. Penutup](#bab-v-penutup)
- [Bagian Akhir: Daftar Pustaka, Struktur Repo, Panduan Penggunaan & Video Demo](#bagian-akhir)

---

## BAB I. PENDAHULUAN

### 1.1 Latar Belakang
Ketika pembaca menerima potongan berita melalui pesan berantai, informasi yang tersedia sering kali hanya berupa judul atau narasi singkat tanpa konteks media penerbit. Pemeriksa fakta perlu menelusuri sumber serta konteks klaim tersebut secara manual. Klasifikasi teks otomatis dapat membantu menentukan pesan mana yang perlu diprioritaskan untuk ditelaah lebih dahulu. Penelitian terkait misinformasi pada teks berbahasa Indonesia menunjukkan bahwa karakteristik dan komposisi korpus sangat memengaruhi hasil klasifikasi [1].

Kelompok 9 mengembangkan aplikasi deteksi berita berbahasa Indonesia yang memberikan skor probabilitas untuk dua kelas, yaitu **Hoaks (1)** dan **Valid (0)**. Proyek ini membandingkan model konvensional berbasis frekuensi kata (**TF-IDF + Regresi Logistik**) dengan model Transformer kontekstual (**Fine-Tuning IndoBERT**) pada partisi data uji yang identik agar perbedaan akurasi dan pola kesalahannya dapat dievaluasi secara objektif.

### 1.2 Identifikasi Masalah
1. **Perbedaan gaya penulisan**: gaya bahasa pesan berantai yang singkat atau provokatif berbeda dengan gaya berita redaksi portal media.
2. **Keterikatan sumber dan label pada korpus**: penggabungan korpus dari sumber hoaks dan portal berita arus utama berpotensi membuat model memanfaatkan ciri gaya penerbit atau penanda verifikasi jika tidak dibersihkan.
3. **Risiko salah tafsir skor prediksi**: skor keyakinan model yang tinggi dapat disalahartikan oleh pengguna sebagai bukti kebenaran faktual, padahal model bekerja berdasarkan pola bahasa pada korpus latih.

### 1.3 Rumusan Masalah
1. Bagaimana menyiapkan korpus berita berbahasa Indonesia untuk klasifikasi biner secara bersih dan bebas kebocoran penanda label?
2. Seberapa besar perbedaan akurasi, Macro-F1, serta jumlah dan jenis kesalahan antara **IndoBERT** dan model **Baseline (TF-IDF + Regresi Logistik)**?
3. Bagaimana merancang dan mengimplementasikan antarmuka aplikasi yang menyampaikan hasil prediksi beserta batasan metodologisnya ketika pengguna memasukkan teks baru?

### 1.4 Tujuan Pengembangan Project
- Menghasilkan korpus berita berbahasa Indonesia terstruktur dan terpartisi secara terstratifikasi.
- Melatih dan membandingkan model Baseline (TF-IDF + Regresi Logistik) dan Transformer (IndoBERT) pada data uji yang sama, termasuk menelusuri kesalahan **False Positive** (berita valid ditandai hoaks) dan **False Negative** (berita hoaks lolos sebagai valid).
- Menyediakan antarmuka web interaktif berbasis **Streamlit** untuk menguji teks berita dengan kedua model secara individual maupun berdampingan (*side-by-side*).

### 1.5 Manfaat Project
- **Bagi Mahasiswa**: menyediakan bahan praktikum dan eksperimen lengkap yang menghubungkan tahapan pembersihan data dengan perubahan metrik klasifikasi.
- **Bagi Pengguna**: menyediakan indikator penyaringan awal untuk membantu memilih klaim atau pesan yang perlu diperiksa lebih lanjut.
- **Bagi Pengembang**: menyediakan model pembanding, metrik evaluasi JSON, dan matriks kebingungan sebagai acuan ketika sumber data, konfigurasi, atau antarmuka dikembangkan ulang.

### 1.6 Batasan Masalah
- Memproses teks berbahasa Indonesia dari empat sumber dataset lokal (tanpa pemrosesan gambar, video, atau tautan eksternal).
- Klasifikasi biner dua kelas (**Valid = 0** dan **Hoaks = 1**) tanpa kelas khusus untuk opini, satir, atau klaim sebagian benar.
- Panjang masukan **IndoBERT** dibatasi maksimal **128 token** per teks.
- Aplikasi tidak melakukan penelusuran fakta (*fact-checking*) langsung ke web eksternal secara *real-time*.

---

## BAB II. LANDASAN TEORI

### 2.1 Konsep Dasar Kecerdasan Artifisial (Artificial Intelligence)
Kecerdasan artifisial mencakup sistem yang menerima masukan untuk menghasilkan prediksi atau keputusan. Dalam proyek ini, pendekatan pembelajaran mesin (*machine learning*) terawasi memetakan teks artikel berita ke label biner berdasarkan contoh berlabel selama pelatihan, lalu menggunakan parameter yang telah dipelajari untuk menilai teks baru pada fase inferensi.

### 2.2 Konsep atau Metode AI yang Digunakan
Proyek menggunakan **Natural Language Processing (NLP)** dan **Supervised Learning** melalui dua paradigma representasi teks:
1. **Pendekatan Statistik Berbasis Frekuensi (TF-IDF)**: memberi bobot kata dan pasangan kata (unigram & bigram) berdasarkan kemunculannya dalam dokumen serta kelangkaannya di korpus latih.
2. **Pendekatan Deep Learning Kontekstual (Transformer / IndoBERT)**: membentuk representasi token dua arah (*bidirectional*) berdasarkan konteks kata sebelum dan sesudahnya menggunakan *pre-trained language model* bahasa Indonesia [2], [3].

### 2.3 Algoritma atau Model Kecerdasan Artifisial
- **TF-IDF + Logistic Regression**: mengalikan bobot fitur TF-IDF dengan koefisien yang dipelajari, menambahkan intersep, dan mengubah skor linier menjadi probabilitas kelas.
- **IndoBERT (`indobenchmark/indobert-base-p1`)**: menerapkan mekanisme *multi-head self-attention* (12 lapisan encoder, 12 attention heads, dimensi tersembunyi 768) diikuti lapisan klasifikasi linier serta fungsi *softmax* untuk menghasilkan distribusi probabilitas dua kelas [2], [3].

### 2.4 Dataset dan Karakteristik Data
Korpus berasal dari empat berkas sumber pada direktori [`archive/Cleaned/`](archive/Cleaned/), dengan label **1 (Hoaks)** untuk TurnBackHoax dan **0 (Valid)** untuk tiga portal berita arus utama.

**Tabel 2.1 Komposisi korpus bersih berdasarkan sumber**

| Sumber | Label Korpus | Jumlah Teks |
| :--- | :---: | :---: |
| TurnBackHoax (MAFINDO) | Hoaks (1) | 10.366 |
| CNN Indonesia | Valid (0) | 9.630 |
| Kompas | Valid (0) | 4.729 |
| Tempo | Valid (0) | 6.592 |
| **Total Korpus Bersih** | **Dua Kelas (20.951 Valid, 10.366 Hoaks)** | **31.317** |

### 2.5 Teknologi dan Tools yang Digunakan
- **Jupyter Notebook** (`notebooks/01`–`04`) untuk dokumentasi eksperimen interaktif.
- **Git & Git LFS** untuk pengelolaan kode sumber dan penyimpanan bobot model `model.safetensors` (`497.795.072` bita).
- **JSON & Joblib** (`reports/*.json`, `models/baseline_tfidf_lr.joblib`) untuk menyimpan artefak model dan hasil evaluasi.

### 2.6 Bahasa Pemrograman dan Framework
- **Python** sebagai bahasa pemrograman utama.
- **pandas & numpy** untuk pemrosesan data dan penyusunan partisi CSV.
- **scikit-learn** untuk ekstraksi fitur TF-IDF, Regresi Logistik, dan perhitungan metrik.
- **PyTorch & Hugging Face Transformers** untuk tokenisasi, *fine-tuning*, dan inferensi IndoBERT.
- **Streamlit** sebagai framework antarmuka aplikasi web interaktif.

### 2.7 Penelitian atau Project Terdahulu
- Nugraha & Fudholi (2023) meneliti deteksi misinformasi COVID-19 pada cuitan berbahasa Indonesia menggunakan BERT, memberi konteks penting saat masukan berupa teks atau judul singkat [1].
- Jocelynne dkk. (2025) menerapkan *fine-tuning* IndoBERT untuk mendeteksi hoaks politik dengan akurasi 94,1% [4].
- Azis dkk. (2025) merancang klasifikasi hoaks dengan IndoBERT pada 25.296 teks seimbang [5]. Pada proyek Kelompok 9, komposisi alami korpus bersih dipertahankan dan ditinjau dampak pembobotan kelas serta metrik per kelas (*precision*, *recall*, *Macro-F1*, dan *confusion matrix*).

---

## BAB III. METODOLOGI DAN PERANCANGAN SISTEM

### 3.1 Metode Pengembangan Project
Pengembangan dilaksanakan secara bertahap melalui empat notebook dan modul Python modular:
1. **Tahap 1 — Pembersihan & Pembagian Data**: [`notebooks/01_data_preprocessing.ipynb`](notebooks/01_data_preprocessing.ipynb) / [`src/preprocess.py`](src/preprocess.py)
2. **Tahap 2 — Model Baseline (TF-IDF + LR)**: [`notebooks/02_baseline_tfidf_lr.ipynb`](notebooks/02_baseline_tfidf_lr.ipynb) / [`src/baseline.py`](src/baseline.py)
3. **Tahap 3 — Fine-Tuning IndoBERT**: [`notebooks/03_indobert_finetuning.ipynb`](notebooks/03_indobert_finetuning.ipynb) / [`src/train_indobert.py`](src/train_indobert.py)
4. **Tahap 4 — Evaluasi Komparatif & Aplikasi Web**: [`notebooks/04_evaluation_comparison.ipynb`](notebooks/04_evaluation_comparison.ipynb) / [`app.py`](app.py)

### 3.2 Metode atau Pendekatan Kecerdasan Artifisial
Seluruh eksperimen mempertahankan teks, definisi label, dan partisi uji yang sama persis. Pemilihan konfigurasi terbaik mengutamakan metrik **Macro-F1** pada data validasi untuk menyeimbangkan kelas Valid dan Hoaks.

### 3.3 & 3.4 Analisis Kebutuhan Fungsional dan Nonfungsional
- **Fungsional**: masukan teks manual & 3 contoh cepat (*preset*), validasi masukan kosong/spasi, pemilihan jalur model (`IndoBERT`, `Baseline`, atau `Bandingkan Kedua Model`), tampilan label prediksi, probabilitas dua kelas, waktu inferensi, detail teknis tokenisasi/n-gram, serta peringatan metodologis.
- **Nonfungsional**: pemuatan model menggunakan `@st.cache_resource` agar inferensi cepat, validasi keberadaan berkas bobot & penunjuk Git LFS yang informatif, serta keterlacakan penuh antara berkas CSV, konfigurasi, dan metrik JSON.

### 3.5 & 3.6 Pengumpulan, Persiapan, dan Preprocessing Data
1. Membaca 4 berkas Excel dari [`archive/Cleaned/`](archive/Cleaned/) (total awal **31.353 baris**).
2. **Pencegahan Data Leakage**: fungsi `clean_hoax_title` di [`src/preprocess.py`](src/preprocess.py) menghapus awalan tag pemeriksa fakta seperti `[SALAH]`, `[DISINFORMASI]`, `[KLARIFIKASI]`, `(HOAKS)` dengan *regular expression*, lalu menggabungkan judul dengan `Clean Narasi`.
3. Untuk CNN Indonesia, Kompas, dan Tempo, mengambil `text_new` (atau `Title` jika kosong) serta menormalisasi spasi.
4. Menyaring teks `< 10` karakter (21 teks) dan duplikat persis (15 teks), menghasilkan **31.317 teks bersih** di [`data/dataset_cleaned.csv`](data/dataset_cleaned.csv).
5. Pembagian terstratifikasi dua tahap (`random_state=42`) dengan rasio **80% Latih : 10% Validasi : 10% Uji**.

### 3.7 Perancangan Model Kecerdasan Artifisial
- **Baseline (TF-IDF + Logistic Regression)**: `ngram_range=(1, 2)`, `min_df=3`, `max_features=50000`, `sublinear_tf=True` (hanya di-*fit* pada data latih). Tuning menguji `C` dalam `[0.01, 0.1, 1.0, 5.0, 10.0]` dan `class_weight` (`'balanced'` vs `None`). Konfigurasi optimal: **`C = 10.0`**, **`class_weight = 'balanced'`**.
- **IndoBERT (`indobenchmark/indobert-base-p1`)**: panjang maksimum `128` token, optimizer `AdamW` (`lr = 2e-5`, `weight_decay = 0.01`), *linear warmup* `10%`, *batch size* `8` dengan *gradient accumulation* `2` (*effective batch size* `16`), `2` epoch, *mixed precision* **FP16**, dan *gradient checkpointing*.

### 3.8 – 3.11 Perancangan Sistem, Penyimpanan Data, Antarmuka, dan Arsitektur
Proyek menggunakan penyimpanan berkas lokal (`data/*.csv`, `models/`, `reports/*.json`) tanpa basis data relasional. Antarmuka Streamlit (`app.py`) terdiri atas panel samping (identitas, pilihan mode inferensi, ringkasan metrik uji) dan 3 tab utama (**Deteksi & Uji Teks**, **Permasalahan & Metode AI**, **Hasil Pengujian & Evaluasi**).

```mermaid
flowchart TD
    A["4 Sumber Berita (TurnBackHoax, CNN, Kompas, Tempo)"] --> B["Pembersihan Teks & Stratified Split (80:10:10)"]
    B --> C["TF-IDF (Unigram+Bigram) + Regresi Logistik"]
    B --> D["Fine-Tuning IndoBERT (indobert-base-p1, 128 token)"]
    C --> E["Artefak Baseline (.joblib)"]
    D --> F["Checkpoint IndoBERT (.safetensors)"]
    G["Input Teks Pengguna (Streamlit UI)"] --> H{"Pilihan Jalur Inferensi"}
    E --> H
    F --> H
    H --> I["Label, Probabilitas 2 Kelas, Detail Teknis & Peringatan Bab 3.8"]
```

---

## BAB IV. IMPLEMENTASI DAN PENGUJIAN

### 4.1 Lingkungan Pengembangan
- Eksperimen & pelatihan IndoBERT dijalankan pada **Python 3.13.7** dengan GPU **NVIDIA GeForce RTX 2050 (VRAM 4 GB)** menggunakan **FP16** dan *gradient checkpointing*.
- Verifikasi artefak dan aplikasi web juga teruji pada **Python 3.11** dengan `scikit-learn 1.9.1`, `torch 2.15.0`, `transformers 5.25.1`, dan `streamlit 1.68.0`.

### 4.2 Implementasi Dataset dan Partisi
**Tabel 4.1 Distribusi label pada setiap partisi (`data/`)**

| Partisi | Valid (0) | Hoaks (1) | Total | Berkas |
| :--- | :---: | :---: | :---: | :--- |
| Latih (80%) | 16.760 | 8.293 | 25.053 | [`data/train.csv`](data/train.csv) |
| Validasi (10%) | 2.095 | 1.037 | 3.132 | [`data/val.csv`](data/val.csv) |
| Uji (10%) | 2.096 | 1.036 | 3.132 | [`data/test.csv`](data/test.csv) |
| **Total** | **20.951** | **10.366** | **31.317** | [`data/dataset_cleaned.csv`](data/dataset_cleaned.csv) |

### 4.3 & 4.4 Implementasi Model dan Proses Pelatihan
**Tabel 4.2 Riwayat pelatihan IndoBERT (`reports/metrics_indobert.json`)**

| Epoch | Loss Latih | Loss Validasi | Macro-F1 Validasi | Akurasi Validasi |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0,1224 | 0,0480 | 0,9866 | 98,82% |
| 2 | 0,0164 | 0,0284 | **0,9921** | **99,30%** |

### 4.5 Hasil Evaluasi Model pada 3.132 Teks Uji
**Tabel 4.3 Perbandingan kinerja utama pada `data/test.csv`**

| Model | Akurasi | Macro-F1 | Macro Precision | Macro Recall | Jumlah Salah |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Regresi Logistik (Baseline) | 98,44% | 0,9824 | 0,9797 | 0,9854 | 49 |
| **IndoBERT (`indobert-base-p1`)** | **99,20%** | **0,9910** | **0,9909** | **0,9911** | **25** |

**Tabel 4.4 Metrik uji per kelas dan Matriks Kebingungan**

| Model | Kelas | Precision | Recall | F1-Score | TN | FP | FN | TP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | Valid (0) | 0,9942 | 0,9823 | 0,9882 | 2.059 | 37 | 12 | 1.024 |
| Baseline | Hoaks (1) | 0,9651 | 0,9884 | 0,9766 | | | | |
| **IndoBERT** | **Valid (0)** | **0,9943** | **0,9938** | **0,9940** | **2.083** | **13** | **12** | **1.024** |
| **IndoBERT** | **Hoaks (1)** | **0,9875** | **0,9884** | **0,9879** | | | | |

### 4.6 – 4.10 Implementasi Aplikasi, Fitur, dan Evaluasi Keseluruhan
- IndoBERT memangkas kesalahan **False Positive** dari **37 menjadi 13 kasus** (turun **64,9%**) pada teks uji, meningkatkan *precision* kelas hoaks dari `0,9651` menjadi `0,9875`.
- Fitur aplikasi web [`app.py`](app.py):
  - **Pilihan Mode Inferensi**: `IndoBERT (Transformer - Unggul)`, `TF-IDF + Logistic Regression (Baseline)`, atau `Bandingkan Kedua Model (Side-by-Side)`.
  - **3 Contoh Cepat (*Presets*) + Tombol Bersihkan**: mencakup contoh hoaks pesan berantai, berita politik valid redaksi Kompas, dan uji konteks infrastruktur (di mana Baseline memprediksi hoaks 79,71%, sedangkan IndoBERT memprediksi valid 99,90%).
  - **Analisis Teknis Input**: menampilkan jumlah token IndoBERT (`maks 128`) dan kontribusi fitur n-gram aktif untuk Baseline.
  - **Tab Edukasi & Evaluasi**: menampilkan ringkasan permasalahan, metode AI, metrik JSON aktual, dan seluruh grafik pada [`reports/figures/`](reports/figures/).
  - **Validasi Operasional**: penanganan input kosong sebelum memuat model serta pengecekan direktori dan berkas bobot Git LFS (`model.safetensors`).

---

## BAB V. PENUTUP

### 5.1 Kesimpulan
1. Kelompok 9 membangun sistem klasifikasi berita berbahasa Indonesia dari 31.317 teks bersih empat sumber dengan dua model (Baseline TF-IDF + Regresi Logistik dan Fine-Tuning IndoBERT) serta antarmuka Streamlit.
2. Pada 3.132 teks uji, **IndoBERT** meraih akurasi **99,20%** dan Macro-F1 **0,9910**, mengungguli **Baseline** (akurasi **98,44%**, Macro-F1 **0,9824**) dan menurunkan False Positive sebanyak 24 kasus (dari 37 menjadi 13 kasus), sementara False Negative tetap 12 kasus pada masing-masing model.
3. Antarmuka web menyajikan skor probabilitas kedua kelas, mode perbandingan langsung, dan peringatan metodologis agar skor model tidak disalahartikan sebagai bukti verifikasi fakta mandiri.

### 5.2 Saran dan Pengembangan Selanjutnya
- Menguji generalisasi model dengan menambahkan contoh hoaks dan valid dari sumber yang sama serta melakukan pengujian pada periode atau korpus eksternal baru.
- Menyimpan pasangan prediksi per artikel uji untuk uji statistik berpasangan (misalnya uji McNemar) dan kalibrasi probabilitas untuk ambang ketidakpastian (*uncertain threshold*).
- Mengintegrasikan *Retrieval-Augmented Generation* (RAG) atau pengecekan sumber daring dan analisis multimodal.

---

## BAGIAN AKHIR

### Daftar Pustaka (Format IEEE)
- `[1]` F. A. Nugraha dan D. H. Fudholi, “COVID-19 misinformation detection in Indonesian Tweets using BERT,” *Jurnal Media Informatika Budidarma*, vol. 7, no. 2, hlm. 600–608, 2023, doi: `10.30865/mib.v7i2.5668`.
- `[2]` J. Devlin, M.-W. Chang, K. Lee, dan K. Toutanova, “BERT: Pre-training of deep bidirectional transformers for language understanding,” dalam *Proc. NAACL-HLT*, 2019, hlm. 4171–4186, doi: `10.18653/v1/N19-1423`.
- `[3]` B. Wilie dkk., “IndoNLU: Benchmark and resources for evaluating Indonesian natural language understanding,” dalam *Proc. AACL-IJCNLP*, 2020, hlm. 843–857, doi: `10.18653/v1/2020.aacl-main.85`.
- `[4]` C. Jocelynne, I. L. Wijayakusuma, dan L. P. I. Harini, “Detection of political hoax news using fine-tuning IndoBERT,” *Journal of Applied Informatics and Computing*, vol. 9, no. 2, hlm. 354–360, 2025, doi: `10.30871/jaic.v9i2.8989`.
- `[5]` M. A. Azis, A. A. Respati, dan E. Daniati, “Rancangan sistem deteksi berita hoaks dengan IndoBERT berbasis dataset scraping seimbang (2020–2025),” dalam *Prosiding SEMNAS INOTEK*, vol. 9, 2025, doi: `10.29407/k4y5pw15`.

### Struktur Direktori Proyek
```plaintext
KLP9_Transformer_KecerdasanArtifisial/
├── .streamlit/config.toml            # Konfigurasi tema aplikasi Streamlit
├── archive/                          # Dataset mentah, ringkasan, dan cleaned (.xlsx)
├── data/                             # dataset_cleaned.csv (31.317), train/val/test.csv
├── models/
│   ├── baseline_tfidf_lr.joblib      # Artefak Vectorizer + Logistic Regression
│   └── best_indobert/                # Bobot & tokenizer IndoBERT (Git LFS)
├── notebooks/                        # 01 s.d. 04 Jupyter Notebook eksperimen
├── reports/
│   ├── figures/                      # Grafik evaluasi & kurva pelatihan (DPI tinggi)
│   ├── metrics_baseline.json         # Rekap metrik uji Baseline
│   ├── metrics_indobert.json         # Rekap metrik & riwayat epoch IndoBERT
│   └── summary_comparison.json       # Ringkasan perbandingan kedua model
├── scripts/                          # Skrip pembangun notebook
├── src/                              # Modul preprocess.py, baseline.py, train_indobert.py
├── app.py                            # Aplikasi web interaktif Streamlit
├── requirements.txt                  # Daftar dependensi Python
└── README.md                         # Dokumentasi proyek sesuai sistematika laporan
```

### Panduan Instalasi dan Penggunaan

#### 1. Persiapan Repositori, Dependensi, dan Bobot Git LFS
```bash
git clone https://github.com/thanksman25/KLP9_Transformer_KecerdasanArtifisial.git
cd KLP9_Transformer_KecerdasanArtifisial

# Unduh bobot penuh IndoBERT (model.safetensors = 497.795.072 bita)
git lfs install
git lfs pull

# Buat virtual environment (opsional, disarankan) dan pasang dependensi
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows PowerShell

pip install -r requirements.txt
```

#### 2. Menjalankan Aplikasi Web (Streamlit)
```bash
streamlit run app.py
```
Buka peramban pada `http://localhost:8501`.

#### 3. Reproduksi Pipeline Eksperimen (Opsional)
> Catatan: Jalankan hanya jika ingin melatih ulang dari awal (cadangkan isi `data/`, `models/`, dan `reports/` terlebih dahulu).
```bash
python src/preprocess.py
python src/baseline.py
python src/train_indobert.py
```
Atau buka dan jalankan berurutan notebook `01` hingga `04` di folder [`notebooks/`](notebooks/).

### Lampiran & Video Demonstrasi Aplikasi
- **Tautan Video Demonstrasi (YouTube)**: `https://youtu.be/...` *(tautan akan diperbarui setelah video demonstrasi diunggah)*
