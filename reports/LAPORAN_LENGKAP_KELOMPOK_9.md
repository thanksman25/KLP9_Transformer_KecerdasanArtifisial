# LAPORAN TUGAS BESAR MATA KULIAH KECERDASAN ARTIFISIAL

# DETEKSI BERITA HOAKS ATAU BERITA PALSU BERBAHASA INDONESIA MENGGUNAKAN TRANSFORMER

---

**Disusun Oleh:**  
**Kelompok 9**  
1. **Raisa Salsa Nabila** (NIM: 2408107010007)  
2. **Thary Nabila Jannatul Rizki** (NIM: 2408107010009)  
3. **Abdan Syakura Bin Yasir** (NIM: 2408107010014)  
4. **Aulia Luthfi** (NIM: 2408107010033)  
5. **Yogi Wanda Putra** (NIM: 2408107010056)  

**JURUSAN INFORMATIKA**  
**FAKULTAS MATEMATIKA DAN ILMU PENGETAHUAN ALAM**  
**UNIVERSITAS SYIAH KUALA**  
**2026**

---

## BAB I: PENDAHULUAN

### 1.1 Latar Belakang
Perkembangan internet dan media sosial membuat informasi dapat tersebar dengan cepat. Namun, informasi yang beredar tidak selalu benar. Salah satu permasalahan yang sering muncul adalah berita hoaks, yaitu informasi palsu yang disajikan seolah-olah merupakan fakta. Penyebaran berita hoaks dapat memengaruhi opini masyarakat, menimbulkan kepanikan, sehingga merugikan pihak tertentu. Di Indonesia, permasalahan ini menjadi perhatian pemerintah dan berbagai komunitas, salah satunya MAFINDO (Masyarakat Anti Fitnah Indonesia) yang secara rutin melakukan pemeriksaan fakta terhadap informasi yang beredar melalui platform TurnBackHoax.

Proses pemeriksaan fakta secara manual membutuhkan waktu dan tenaga yang besar, sementara jumlah informasi yang terus beredar setiap harinya semakin meningkat tajam. Oleh karena itu, diperlukan metode otomatis yang dapat membantu mendeteksi dan mengelompokkan berita ke dalam kategori hoaks atau valid. Salah satu pendekatan mutakhir yang dapat digunakan adalah Natural Language Processing (NLP) dan deep learning.

Metode konvensional seperti TF-IDF yang dikombinasikan dengan Logistic Regression atau Support Vector Machine masih memiliki keterbatasan dalam memahami konteks dan hubungan semantik antarkata dalam sebuah kalimat. Berbeda dengan metode tersebut, arsitektur Transformer, khususnya Bidirectional Encoder Representations from Transformers (BERT), mampu memahami konteks kata secara dua arah (bidirectional) berdasarkan kata-kata sebelum dan sesudahnya. Untuk teks berbahasa Indonesia, tersedia model IndoBERT yang telah melalui proses pretraining pada korpus skala besar (Indo4B), sehingga dapat disesuaikan dengan tugas khusus klasifikasi hoaks melalui fine-tuning menggunakan dataset beranotasi.

Berdasarkan hal tersebut, penelitian ini bertujuan membangun model deteksi berita hoaks berbahasa Indonesia menggunakan fine-tuning IndoBERT. Model yang dikembangkan juga dibandingkan secara ketat dengan model baseline (TF-IDF + Logistic Regression) untuk mengetahui seberapa besar kontribusi representasi kontekstual Transformer. Selain itu, disediakan antarmuka web interaktif berbasis Streamlit agar pengguna dapat menguji sistem deteksi berita hoaks secara praktis.

### 1.2 Rumusan Masalah
1. Bagaimana membangun model klasifikasi berita hoaks dan valid berbahasa Indonesia menggunakan fine-tuning IndoBERT?
2. Seberapa baik kinerja model tersebut berdasarkan metrik akurasi, precision, recall, dan F1-score?
3. Bagaimana perbandingan kinerja IndoBERT terhadap model baseline TF-IDF dan Logistic Regression pada dataset pengujian yang sama?
4. Bagaimana mengimplementasikan model terpilih ke dalam antarmuka pengguna berbasis web yang mudah digunakan?

### 1.3 Tujuan Penelitian
1. Membangun model deteksi berita hoaks berbahasa Indonesia berbasis fine-tuning IndoBERT (indobenchmark/indobert-base-p1).
2. Mengevaluasi kinerja model secara komprehensif menggunakan metrik akurasi, precision, recall, F1-score per kelas, Macro-F1, serta Confusion Matrix.
3. Membandingkan kinerja model IndoBERT dengan model baseline TF-IDF dan Logistic Regression secara adil (apple-to-apple) pada data uji yang tidak pernah dilihat saat pelatihan.
4. Mengimplementasikan model klasifikasi terbaik ke dalam antarmuka web interaktif berbasis Streamlit.

### 1.4 Manfaat Penelitian
- Bagi Peneliti dan Mahasiswa: Menambah pemahaman empiris tentang penerapan arsitektur Transformer dan komparasi model berbasis n-gram pada klasifikasi teks berbahasa Indonesia.
- Bagi Masyarakat: Menghasilkan purwarupa (prototype) alat bantu awal untuk memfilter dan menyaring kredibilitas informasi berita sebelum disebarluaskan.
- Bagi Akademik/Penelitian Lanjutan: Menyediakan data tolok ukur, pipeline prapemrosesan yang terbebas dari data leakage, serta kode eksperimen yang 100% reproducible.

### 1.5 Batasan Masalah
1. Data yang digunakan hanya berupa teks berbahasa Indonesia tanpa menyertakan multimodal gambar atau video.
2. Klasifikasi dibatasi pada dua kelas biner, yaitu hoaks (Label 1) dan valid (Label 0).
3. Model tidak melakukan penelusuran fakta daring (real-time fact verification) ke web eksternal, melainkan mengenali pola semantik bahasa dari data latih.
4. Model Transformer yang dievaluasi difokuskan pada IndoBERT (indobenchmark/indobert-base-p1).

---

## BAB II: TINJAUAN PUSTAKA

### 2.1 Berita Hoaks dan Deteksi Otomatis
Berita hoaks dipahami secara operasional sebagai teks informasi berita yang dinyatakan palsu, menyesatkan, atau dimanipulasi oleh institusi pemeriksa fakta resmi (MAFINDO). Label “valid” merujuk pada artikel berita yang dipublikasikan oleh media pers arus utama terakreditasi dewan pers (CNN Indonesia, Kompas, dan Tempo). Deteksi otomatis bertujuan memetakan fitur linguistik teks ke label yang tersedia tanpa klaim pembuktian faktual mandiri (Oshikawa et al., 2020).

### 2.2 Klasifikasi Teks
Klasifikasi teks biner menetapkan kategori y dalam {0, 1} untuk setiap artikel berita masukan berdasarkan representasi fitur x. Penggabungan judul dan narasi berita digunakan sebagai representasi teks lengkap untuk menangkap esensi klaim secara menyeluruh.

### 2.3 TF-IDF dan Logistic Regression
TF-IDF (Term Frequency–Inverse Document Frequency) memetakan teks ke dalam ruang vektor berbobot berdasarkan frekuensi kemunculan term dalam dokumen lokal yang dinormalisasi dengan kelangkaannya di seluruh korpus. Logistic Regression memodelkan probabilitas keanggotaan kelas melalui fungsi sigmoid. Model ini sangat cepat, transparan, dan menjadi standar baseline klasifikasi teks yang kokoh.

### 2.4 Transformer, BERT, dan IndoBERT
Transformer (Vaswani et al., 2017) memanfaatkan mekanisme multi-head self-attention untuk memproses seluruh urutan token secara simultan. BERT (Devlin et al., 2019) memperkenalkan masked language modeling yang memungkinkan representasi kontekstual dua arah. IndoBERT (Wilie et al., 2020; Koto et al., 2020) mengadaptasi arsitektur ini untuk bahasa Indonesia melalui prapelatihan pada korpus Indo4B yang mencakup miliaran token dari berita, media sosial, dan blog.

### 2.5 Metrik Evaluasi
Kinerja klasifikasi diukur pada data uji independen. Dengan menetapkan kelas hoaks sebagai kelas positif:
- Akurasi: Proporsi seluruh prediksi yang tepat terhadap total data.
- Precision: Proporsi prediksi positif yang benar-benar berlabel hoaks.
- Recall: Proporsi berita hoaks aktual yang berhasil dijaring sistem.
- F1-Score: Rata-rata harmonik antara precision dan recall.
- Macro-F1: Rata-rata unweighted dari nilai F1 kedua kelas, digunakan sebagai metrik acuan utama untuk mengevaluasi model secara berimbang.

### 2.6 Kerangka Pemikiran dan Hipotesis
Eksperimen dirancang untuk menguji hipotesis statistika berikut:
- H0: Tidak terdapat perbedaan kinerja klasifikasi yang berarti antara IndoBERT dan TF-IDF–Logistic Regression pada dataset uji penelitian.
- H1: Terdapat perbedaan kinerja klasifikasi antara IndoBERT dan TF-IDF–Logistic Regression pada dataset uji penelitian.

---

## BAB III: METODE PENELITIAN

### 3.1 Jenis dan Rancangan Penelitian
Penelitian ini menggunakan pendekatan kuantitatif eksperimental klasifikasi teks terawasi (supervised text classification) dengan membandingkan dua pendekatan:
1. Model Konvensional: TF-IDF (Unigram + Bigram) + Logistic Regression.
2. Model Deep Learning: Fine-Tuning IndoBERT Base.

### 3.2 Data dan Karakteristik Dataset Aktual
Dataset penelitian disusun dari empat sumber berita terkurasi:
1. TurnBackHoax (MAFINDO): Kumpulan klarifikasi berita hoaks media sosial di Indonesia (Label 1).
2. CNN Indonesia: Artikel berita arus utama (Label 0).
3. Kompas: Artikel berita arus utama (Label 0).
4. Tempo: Artikel berita arus utama (Label 0).

Tabel Rekapitulasi Data Aktual:
- TurnBackHoax: Awal 10.381, Final Bersih 10.366 (Label 1 - Hoaks)
- CNN Indonesia: Awal 9.630, Final Bersih 9.630 (Label 0 - Valid)
- Kompas: Awal 4.750, Final Bersih 4.723 (Label 0 - Valid)
- Tempo: Awal 6.592, Final Bersih 6.592 (Label 0 - Valid)
- TOTAL: Awal 31.353, Final Bersih 31.311 artikel berita

### 3.3 Pencegahan Data Leakage dan Prapemrosesan Data
1. Penghapusan Penanda Verifikasi (Data Leakage Prevention): Pada dataset TurnBackHoax, tag kurung awal seperti [SALAH], [DISINFORMASI], [KLARIFIKASI], (HOAKS) dihapus menggunakan Regular Expression agar model tidak sekadar menghafal kata kunci tersebut.
2. Harmonisasi Konten: Judul dan isi berita digabungkan menjadi satu kesatuan teks analisis.
3. Penyaringan Kualitas: Menghapus teks yang memiliki panjang kurang dari 10 karakter (27 baris) dan menghapus entri teks duplikat (15 baris).
4. Pelestarian Semantik: Karakter negasi (tidak, bukan, belum) dan tanda baca esensial dipertahankan karena sangat krusial dalam membedakan klaim berita.

### 3.4 Pembagian Dataset Terstratifikasi (Stratified Split)
Dataset bersih final sebanyak 31.311 baris dipartisi dengan rasio 80 : 10 : 10 menggunakan random_state = 42:
- Data Latih (Train 80%): 25.048 sampel (16.755 Valid, 8.293 Hoaks).
- Data Validasi (Validation 10%): 3.131 sampel (2.095 Valid, 1.036 Hoaks).
- Data Uji (Test 10%): 3.132 sampel (2.096 Valid, 1.036 Hoaks).

### 3.5 Pembangunan Model
- Baseline: TF-IDF dengan n-gram (1, 2), batas fitur 50.000, sublinear_tf=True. Parameter regularisasi C = 10.0 dan class_weight='balanced' dipilih berdasarkan Macro-F1 data validasi.
- IndoBERT: Pretrained indobenchmark/indobert-base-p1, panjang token 128, FP16 Autocast, Gradient Checkpointing (optimalisasi VRAM 4GB), Optimizer AdamW dengan Learning Rate 2e-5, Effective Batch Size 16, dan penyimpanan checkpoint terbaik berdasarkan Macro-F1 validasi.

---

## BAB IV: HASIL DAN PEMBAHASAN

### 4.1 Hasil Prapemrosesan dan Karakteristik Dataset
Distribusi panjang dokumen memperlihatkan bahwa berita valid dari CNN, Kompas, dan Tempo cenderung memiliki struktur penulisan jurnalistik yang lebih panjang (rata-rata 150–350 kata), sementara narasi hoaks dari TurnBackHoax memiliki variasi panjang yang sangat lebar (mulai dari pesan singkat WhatsApp berukuran 20–50 kata hingga narasi panjang konspirasi).

### 4.2 Hasil Evaluasi Model Baseline (TF-IDF + Logistic Regression)
Dari hasil pencarian hiperparameter pada data validasi, konfigurasi terbaik diperoleh pada C = 10.0 dengan pembobotan kelas class_weight = 'balanced'.

Hasil evaluasi pada Data Uji (Test Set 3.132 sampel):
- Akurasi: 98,44%
- Macro Precision: 0,9797
- Macro Recall: 0,9854
- Macro-F1: 0,9824
- Kelas Valid (0): Precision = 0,9942, Recall = 0,9823, F1 = 0,9882
- Kelas Hoaks (1): Precision = 0,9651, Recall = 0,9884, F1 = 0,9766
- Confusion Matrix: True Negative (TN) = 2.059, False Positive (FP) = 37, False Negative (FN) = 12, True Positive (TP) = 1.024.

### 4.3 Hasil Fine-Tuning Transformer IndoBERT
Pelatihan model IndoBERT berjalan stabil dengan konvergensi yang sangat cepat. Pada Epoch 1, loss latih turun ke 0,1224 dengan Macro-F1 validasi mencapai 0,9866. Pada Epoch 2, model mencapai performa puncak dengan loss latih 0,0164, loss validasi 0,0284, dan Macro-F1 validasi mencapai 0,9921.

Hasil evaluasi checkpoint terbaik pada Data Uji (Test Set 3.132 sampel):
- Akurasi: 99,20%
- Macro Precision: 0,9909
- Macro Recall: 0,9911
- Macro-F1: 0,9910
- Kelas Valid (0): Precision = 0,9943, Recall = 0,9938, F1 = 0,9940
- Kelas Hoaks (1): Precision = 0,9875, Recall = 0,9884, F1 = 0,9879
- Confusion Matrix: True Negative (TN) = 2.083, False Positive (FP) = 13, False Negative (FN) = 12, True Positive (TP) = 1.024.

### 4.4 Perbandingan Komparatif Baseline vs IndoBERT
Perbandingan metrik utama membuktikan keunggulan IndoBERT:
- Akurasi: 99,20% vs 98,44% (+0,76%)
- Macro-F1: 0,9910 vs 0,9824 (+0,0086)
- Macro Precision: 0,9909 vs 0,9797 (+0,0112)
- Macro Recall: 0,9911 vs 0,9854 (+0,0057)
- False Positive (FP): Turun dari 37 menjadi 13 kasus (penurunan kesalahan sebesar 64,8%)

### 4.5 Pengujian Hipotesis Penelitian
Berdasarkan hasil pengujian empiris pada data uji:
1. Model IndoBERT secara konsisten mengungguli baseline pada seluruh metrik klasifikasi.
2. Peningkatan paling signifikan terlihat pada penurunan kesalahan False Positive, di mana IndoBERT berhasil menurunkan berita valid yang keliru divonis hoaks sebesar 64,8%.
3. Keputusan Uji Hipotesis: TOLAK H0 dan TERIMA H1.

### 4.6 Pembahasan dan Analisis Kesalahan (Error Analysis)
- Mengapa TF-IDF rentan False Positive? Model berbasis n-gram hanya melihat frekuensi kata. Ketika berita valid mengutip klaim atau klarifikasi hoaks pemerintah, model TF-IDF mudah terkecoh.
- Mengapa IndoBERT lebih unggul? Mekanisme self-attention IndoBERT mampu mengenali bahwa kata-kata provokatif tersebut berada di dalam konteks kalimat sanggahan jurnalistik formal.
- Analisis Kasus False Negative (FN = 12 kasus): Berita hoaks yang lolos memiliki gaya bahasa formal media massa (sophisticated fake news).

### 4.7 Hasil Implementasi Antarmuka Web (Streamlit)
Model IndoBERT dan Baseline berhasil dikemas ke dalam aplikasi web app.py yang memiliki fitur:
1. Pilihan model dinamis (IndoBERT vs Baseline).
2. Input judul dan teks narasi fleksibel dengan tombol contoh uji cepat (presets).
3. Penampil status deteksi interaktif dengan badge warna dan persentase probabilitas keyakinan (confidence score).
4. Banner peringatan metodologis sesuai ketentuan Bab 3.8.

---

## BAB V: KESIMPULAN DAN SARAN

### 5.1 Kesimpulan
1. Model klasifikasi berita hoaks berbahasa Indonesia berbasis fine-tuning IndoBERT (indobenchmark/indobert-base-p1) berhasil dibangun dengan mengombinasikan optimasi memori Gradient Checkpointing dan FP16 Autocast, sehingga mampu dilatih secara efisien pada GPU 4 GB VRAM.
2. Kinerja model IndoBERT mencapai performa luar biasa pada data uji independen dengan Akurasi 99,20%, Macro-Precision 0,9909, Macro-Recall 0,9911, dan Macro-F1 0,9910.
3. Perbandingan model menunjukkan bahwa IndoBERT mengungguli model baseline TF-IDF + Logistic Regression pada seluruh metrik, dengan keunggulan krusial berupa penurunan kesalahan False Positive sebesar 64,8% (dari 37 menjadi 13 kasus). Dengan demikian, hipotesis penelitian H1 diterima.
4. Model klasifikasi telah berhasil diimplementasikan ke dalam antarmuka web interaktif berbasis Streamlit yang ramah pengguna, transparan, dan dilengkapi penjelasan probabilitas serta disclaimer verifikasi fakta.

### 5.2 Saran
1. Multimodal Detection: Mengintegrasikan data gambar dan video untuk mendeteksi rekayasa visual.
2. Retrieval-Augmented Generation (RAG): Mengintegrasikan sistem deteksi dengan mesin pencari API eksternal untuk verifikasi klaim faktual secara real-time.
3. Model Explainability (XAI): Menambahkan visualisasi bobot perhatian (attention weights) atau SHAP pada antarmuka web.

---

## DAFTAR PUSTAKA

- Cahyono, Y., Nardiono, N., Ardiansyah, H., & Septiani, C. (2026). Comparative study of TF-IDF-SVM and IndoBERT for imbalanced Indonesian hoax detection. International Journal of Informatics and Data Science, 3(2), 115–126. https://doi.org/10.64366/ijids.v3i2.575
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (pp. 4171–4186). Association for Computational Linguistics. https://doi.org/10.18653/v1/N19-1423
- Hasnan, M. H., Bakti, R. Y., Faisal, M., Rahman, T. K. A., Nurnawaty, N., Kuba, M. S. S., & Wahyuni, T. (2026). Deteksi berita hoaks berbahasa Indonesia yang dapat dijelaskan menggunakan IndoBERT dan SHAP. Buletin Sistem Informasi dan Teknologi Islam, 7(2), 160–170. https://doi.org/10.33096/busiti.v7i2.3466
- Koto, F., Rahimi, A., Lau, J. H., & Baldwin, T. (2020). IndoLEM and IndoBERT: A benchmark dataset and pre-trained language model for Indonesian NLP. In Proceedings of the 28th International Conference on Computational Linguistics (pp. 757–770). International Committee on Computational Linguistics. https://doi.org/10.18653/v1/2020.coling-main.66
- Nugraha, F. A., & Fudholi, D. H. (2023). COVID-19 misinformation detection in Indonesian Tweets using BERT. Jurnal Media Informatika Budidarma, 7(2), 600–608. https://doi.org/10.30865/mib.v7i2.5668
- Oshikawa, R., Qian, J., & Wang, W. Y. (2020). A survey on natural language processing for fake news detection. In Proceedings of the Twelfth Language Resources and Evaluation Conference (pp. 6086–6093). European Language Resources Association. https://aclanthology.org/2020.lrec-1.747/
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In Advances in Neural Information Processing Systems, 30.
- Wilie, B., Vincentio, K., Winata, G. I., Cahyawijaya, S., Li, X., Lim, Z. Y., Soleman, S., Mahendra, R., Fung, P., Bahar, S., & Purwarianti, A. (2020). IndoNLU: Benchmark and resources for evaluating Indonesian natural language understanding. In Proceedings of the 1st Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 10th International Joint Conference on Natural Language Processing (pp. 843–857). Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.aacl-main.85
