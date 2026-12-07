"""
Aplikasi Web Deteksi Berita Hoaks Berbahasa Indonesia
Menggunakan Fine-Tuning IndoBERT & Baseline TF-IDF + Logistic Regression.
Kelompok 9 - Jurusan Informatika, FMIPA, Universitas Syiah Kuala (2026).
"""

import json
import os
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

st.set_page_config(
    page_title="Deteksi Berita Hoaks Indonesia | IndoBERT - Kelompok 9 USK",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .app-header {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #0F2942;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .app-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.25;
        margin: 0 0 0.35rem 0;
    }
    .app-subtitle {
        font-size: 0.96rem;
        color: #475569;
        line-height: 1.5;
        margin: 0;
    }
    .section-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
    }
    .verdict-card {
        border-radius: 10px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.85rem;
    }
    .verdict-hoax {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 5px solid #DC2626;
        color: #991B1B;
    }
    .verdict-valid {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 5px solid #16A34A;
        color: #14532D;
    }
    .verdict-label {
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .verdict-meta {
        font-size: 0.92rem;
        opacity: 0.92;
    }
    .disclaimer-box {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 5px solid #D97706;
        padding: 0.95rem 1.1rem;
        border-radius: 8px;
        font-size: 0.9rem;
        color: #78350F;
        line-height: 1.5;
        margin-top: 1rem;
    }
    .meta-strip {
        font-size: 0.85rem;
        color: #475569;
        margin-top: 0.25rem;
        margin-bottom: 0.65rem;
    }
    .sidebar-brand {
        background-color: #0F2942;
        color: #FFFFFF;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.9rem;
    }
    .sidebar-brand-title {
        font-size: 1rem;
        font-weight: 700;
        margin-bottom: 0.15rem;
    }
    .sidebar-brand-sub {
        font-size: 0.82rem;
        color: #CBD5E1;
        margin: 0;
    }
    .metric-tile {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.85rem 1rem;
    }
    .metric-tile-label {
        font-size: 0.8rem;
        color: #475569;
        margin-bottom: 0.2rem;
    }
    .metric-tile-val {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-tile-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.15rem;
    }
    .app-footer {
        text-align: center;
        color: #64748B;
        font-size: 0.84rem;
        padding-top: 0.5rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PRESET_SAMPLES = {
    "hoax_wa": (
        "Contoh 1: Isu Pesan Berantai (Hoaks)",
        "Beredar pesan di grup WhatsApp bahwa pemerintah akan mematikan jaringan internet nasional secara serentak selama tiga hari mulai malam ini. Harap segera amankan saldo rekening dan tarik tunai.",
    ),
    "valid_kompas": (
        "Contoh 2: Berita Politik Redaksi (Valid)",
        "Presiden keenam RI Susilo Bambang Yudhoyono enggan berkomentar terkait Pemilu Presiden 2024. Mantan menteri koordinator politik hukum dan keamanan itu memilih fokus melukis ketimbang berkomentar soal Pilpres yang digelar Februari 2024. Menurut SBY, ia tidak percaya soal pemimpin itu harus disiapkan secara khusus oleh pihak tertentu. Sebab, menurutnya di negara demokrasi, pemimpin akan lahir dan negara tidak boleh masuk terlalu jauh.",
    ),
    "valid_tol": (
        "Contoh 3: Uji Konteks Infrastruktur (Valid)",
        "Presiden Joko Widodo didampingi Menteri PUPR meresmikan proyek jalan tol ruas baru sepanjang 45 kilometer. Pembangunan infrastruktur ini diharapkan dapat memangkas waktu tempuh antarkota dan menekan biaya logistik daerah.",
    ),
}

MODEL_OPTIONS = [
    "IndoBERT (Transformer - Unggul)",
    "TF-IDF + Logistic Regression (Baseline)",
    "Bandingkan Kedua Model (Side-by-Side)",
]


@st.cache_resource
def load_indobert_model():
    """Memuat tokenizer dan model IndoBERT dengan validasi direktori dan Git LFS."""
    model_dir = os.path.join("models", "best_indobert")
    if not os.path.exists(model_dir):
        return None, None, None, f"Direktori `{model_dir}` tidak ditemukan."

    weights_path = os.path.join(model_dir, "model.safetensors")
    if not os.path.exists(weights_path):
        return None, None, None, f"Berkas bobot `{weights_path}` tidak ditemukan."

    if os.path.getsize(weights_path) < 1_000_000:
        return (
            None,
            None,
            None,
            "Berkas `model.safetensors` hanya berisi penunjuk Git LFS. Jalankan `git lfs pull` terlebih dahulu untuk mengunduh bobot penuh (497,8 MB).",
        )

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        model.to(device)
        model.eval()
        return tokenizer, model, device, None
    except Exception as exc:
        return None, None, None, f"Gagal memuat model IndoBERT: {exc}"


@st.cache_resource
def load_baseline_model():
    """Memuat artefak baseline TF-IDF + Logistic Regression."""
    model_path = os.path.join("models", "baseline_tfidf_lr.joblib")
    if not os.path.exists(model_path):
        return None, f"Berkas `{model_path}` tidak ditemukan."
    try:
        artifact = joblib.load(model_path)
        return artifact, None
    except Exception as exc:
        return None, f"Gagal memuat model baseline: {exc}"


@st.cache_data
def load_report_json(filename: str):
    """Membaca berkas JSON hasil evaluasi dari folder reports/."""
    path = os.path.join("reports", filename)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_indobert(text: str):
    """Menjalankan inferensi IndoBERT dan mengembalikan probabilitas serta info tokenisasi."""
    tokenizer, model, device, err = load_indobert_model()
    if err:
        return None, err

    t0 = time.perf_counter()
    raw_tokens = tokenizer.tokenize(text)
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True,
    ).to(device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    prob_valid = float(probs[0])
    prob_hoax = float(probs[1])
    pred_class = int(np.argmax(probs))

    return {
        "model_label": "IndoBERT (indobenchmark/indobert-base-p1)",
        "pred_class": pred_class,
        "prob_valid": prob_valid,
        "prob_hoax": prob_hoax,
        "latency_ms": elapsed_ms,
        "device": str(device).upper(),
        "total_tokens": len(raw_tokens),
        "used_tokens": min(len(raw_tokens) + 2, 128),
        "truncated": (len(raw_tokens) + 2) > 128,
        "sample_tokens": raw_tokens[:24],
    }, None


def predict_baseline(text: str):
    """Menjalankan inferensi TF-IDF + Logistic Regression beserta kontribusi fitur."""
    artifact, err = load_baseline_model()
    if err:
        return None, err

    t0 = time.perf_counter()
    vec = artifact["vectorizer"]
    clf = artifact["model"]
    X = vec.transform([text])
    probs = clf.predict_proba(X)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    feature_names = vec.get_feature_names_out()
    coefs = clf.coef_[0]
    nonzero_idx = X.nonzero()[1]
    contributions = []
    for idx in nonzero_idx:
        tfidf_val = float(X[0, idx])
        contrib = tfidf_val * float(coefs[idx])
        contributions.append(
            {
                "N-Gram": feature_names[idx],
                "Bobot TF-IDF": round(tfidf_val, 4),
                "Kontribusi Skor": round(contrib, 4),
                "Arah": "Hoaks" if contrib > 0 else "Valid",
            }
        )
    contributions.sort(key=lambda item: abs(item["Kontribusi Skor"]), reverse=True)

    return {
        "model_label": "TF-IDF + Logistic Regression (Baseline)",
        "pred_class": int(np.argmax(probs)),
        "prob_valid": float(probs[0]),
        "prob_hoax": float(probs[1]),
        "latency_ms": elapsed_ms,
        "active_features": len(nonzero_idx),
        "top_contributions": contributions[:10],
    }, None


def render_prediction_card(result: dict, title: str = None):
    """Merender kartu hasil klasifikasi dan bar probabilitas untuk satu model."""
    if title:
        st.markdown(f"#### {title}")

    is_hoax = result["pred_class"] == 1
    confidence = result["prob_hoax"] if is_hoax else result["prob_valid"]
    card_class = "verdict-hoax" if is_hoax else "verdict-valid"
    verdict_text = "TERDETEKSI: HOAKS (Kelas 1)" if is_hoax else "TERDETEKSI: VALID (Kelas 0)"

    st.markdown(
        f"""
        <div class="verdict-card {card_class}">
            <div class="verdict-label">{verdict_text}</div>
            <div class="verdict-meta">
                Tingkat Keyakinan: <strong>{confidence * 100:.2f}%</strong> &bull;
                Waktu Inferensi: <strong>{result['latency_ms']:.1f} ms</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.caption(f"Probabilitas Valid (0): {result['prob_valid'] * 100:.2f}%")
        st.progress(min(max(result["prob_valid"], 0.0), 1.0))
    with col_p2:
        st.caption(f"Probabilitas Hoaks (1): {result['prob_hoax'] * 100:.2f}%")
        st.progress(min(max(result["prob_hoax"], 0.0), 1.0))


def set_preset_text(preset_key: str):
    """Callback tombol contoh untuk mengisi kolom teks berita."""
    st.session_state.news_input_box = PRESET_SAMPLES[preset_key][1]


def clear_input_text():
    """Callback tombol bersihkan untuk mengosongkan kolom teks."""
    st.session_state.news_input_box = ""


if "news_input_box" not in st.session_state:
    st.session_state.news_input_box = ""

# Sidebar: Identitas Kelompok, Pemilihan Model, dan Ringkasan Metrik Nyata
metrics_base = load_report_json("metrics_baseline.json")
metrics_bert = load_report_json("metrics_indobert.json")

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">Universitas Syiah Kuala</div>
            <p class="sidebar-brand-sub">Kelompok 9 &bull; Kecerdasan Artifisial 2026<br>Jurusan Informatika, FMIPA</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Anggota Kelompok 9", expanded=False):
        st.markdown(
            """
            1. Raisa Salsa Nabila (`2408107010007`)
            2. Thary Nabila Jannatul Rizki (`2408107010009`)
            3. Abdan Syakura Bin Yasir (`2408107010014`)
            4. Aulia Luthfi (`2408107010033`)
            5. Yogi Wanda Putra (`2408107010056`)
            """
        )

    st.markdown("### Pengaturan Model")
    selected_model_type = st.radio(
        "Pilih Jalur Inferensi:",
        options=MODEL_OPTIONS,
        index=0,
        help="Pilih satu model atau jalankan perbandingan langsung antara IndoBERT dan Baseline.",
    )

    st.divider()
    st.markdown("### Ringkasan Uji (3.132 Berita)")
    if metrics_bert and metrics_base:
        st.markdown(
            f"""
            | Model | Akurasi | Macro-F1 | FP |
            | :--- | :---: | :---: | :---: |
            | **IndoBERT** | **{metrics_bert['accuracy']*100:.2f}%** | **{metrics_bert['macro_f1']:.4f}** | **{metrics_bert['confusion_matrix']['FP']}** |
            | Baseline | {metrics_base['accuracy']*100:.2f}% | {metrics_base['macro_f1']:.4f} | {metrics_base['confusion_matrix']['FP']} |
            """
        )
    else:
        st.info("Berkas metrik evaluasi pada folder `reports/` belum tersedia.")

    st.caption("Batas konteks IndoBERT: 128 token per masukan.")

# Header Utama
st.markdown(
    """
    <div class="app-header">
        <div class="app-title">Sistem Deteksi Berita Hoaks Berbahasa Indonesia</div>
        <p class="app-subtitle">
            Klasifikasi biner teks berita (Valid vs Hoaks) menggunakan <strong>Fine-Tuning IndoBERT</strong>
            dan model pembanding <strong>TF-IDF + Logistic Regression</strong> untuk penyaringan awal informasi.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_demo, tab_method, tab_eval = st.tabs(
    ["Deteksi & Uji Teks", "Permasalahan & Metode AI", "Hasil Pengujian & Evaluasi"]
)

# ==============================================================================
# TAB 1: DETEKSI & UJI TEKS (DEMO APLIKASI)
# ==============================================================================
with tab_demo:
    st.markdown("##### Coba Contoh Berita Cepat")
    col_ex1, col_ex2, col_ex3 = st.columns(3)
    with col_ex1:
        st.button(
            PRESET_SAMPLES["hoax_wa"][0],
            on_click=set_preset_text,
            args=("hoax_wa",),
            width="stretch",
        )
    with col_ex2:
        st.button(
            PRESET_SAMPLES["valid_kompas"][0],
            on_click=set_preset_text,
            args=("valid_kompas",),
            width="stretch",
        )
    with col_ex3:
        st.button(
            PRESET_SAMPLES["valid_tol"][0],
            on_click=set_preset_text,
            args=("valid_tol",),
            width="stretch",
        )

    news_input = st.text_area(
        "Masukkan Teks Berita (Judul dan/atau Narasi Artikel):",
        key="news_input_box",
        height=165,
        placeholder="Tempelkan judul berita atau narasi pesan berbahasa Indonesia di sini...",
    )

    char_count = len(news_input)
    word_count = len(news_input.split()) if news_input.strip() else 0
    st.markdown(
        f'<div class="meta-strip">Statistik masukan: <strong>{word_count}</strong> kata &bull; <strong>{char_count}</strong> karakter (IndoBERT memproses hingga 128 token awal)</div>',
        unsafe_allow_html=True,
    )

    col_btn1, col_btn2, col_spacer = st.columns([2, 1.5, 4.5])
    with col_btn1:
        analyze_btn = st.button("Deteksi Berita", type="primary", width="stretch")
    with col_btn2:
        st.button("Bersihkan Teks", on_click=clear_input_text, width="stretch")

    if analyze_btn:
        if not news_input.strip():
            st.warning("Silakan masukkan teks berita terlebih dahulu sebelum menekan tombol Deteksi Berita.")
        else:
            if selected_model_type == MODEL_OPTIONS[2]:
                with st.spinner("Menjalankan inferensi pada IndoBERT dan model Baseline secara paralel..."):
                    res_bert, err_bert = predict_indobert(news_input)
                    res_base, err_base = predict_baseline(news_input)

                st.markdown("### Hasil Perbandingan Kedua Model")
                c_left, c_right = st.columns(2)
                with c_left:
                    if err_bert:
                        st.error(err_bert)
                    else:
                        render_prediction_card(res_bert, title="IndoBERT (Transformer)")
                with c_right:
                    if err_base:
                        st.error(err_base)
                    else:
                        render_prediction_card(res_base, title="TF-IDF + Logistic Regression")

                if res_bert and res_base:
                    if res_bert["pred_class"] != res_base["pred_class"]:
                        st.info(
                            "Kedua model menghasilkan prediksi yang berbeda. Perbedaan ini umumnya terjadi karena model Baseline hanya menimbang frekuensi kata (n-gram), sedangkan IndoBERT membaca konteks kalimat secara dua arah."
                        )
                    with st.expander("Detail Teknis Input & Fitur Aktif"):
                        d1, d2 = st.columns(2)
                        with d1:
                            st.write(f"**IndoBERT ({res_bert['device']})**")
                            st.write(f"- Panjang token teks: `{res_bert['total_tokens']}` token (diproses `{res_bert['used_tokens']}/128`)")
                            st.write(f"- Terpotong (>128 token): `{'Ya' if res_bert['truncated'] else 'Tidak'}`")
                            st.caption("Potongan token awal: " + " | ".join(res_bert["sample_tokens"][:15]))
                        with d2:
                            st.write("**Baseline TF-IDF + Logistic Regression**")
                            st.write(f"- Jumlah fitur n-gram aktif pada teks: `{res_base['active_features']}`")
                            if res_base["top_contributions"]:
                                st.dataframe(pd.DataFrame(res_base["top_contributions"]), width="stretch", hide_index=True)

            elif "IndoBERT" in selected_model_type:
                with st.spinner("Memuat dan menjalankan inferensi IndoBERT..."):
                    res_bert, err_bert = predict_indobert(news_input)

                if err_bert:
                    st.error(err_bert)
                else:
                    st.markdown("### Hasil Analisis IndoBERT")
                    render_prediction_card(res_bert)
                    if res_bert["truncated"]:
                        st.info(
                            f"Teks masukan memiliki {res_bert['total_tokens']} subword token. Sesuai batas model (128 token), bagian akhir artikel terpotong saat inferensi."
                        )
                    with st.expander("Detail Teknis Tokenisasi IndoBERT"):
                        st.write(f"- Perangkat komputasi: `{res_bert['device']}`")
                        st.write(f"- Total token subword: `{res_bert['total_tokens']}` (digunakan `{res_bert['used_tokens']}` dari maksimum `128`)")
                        st.caption("Contoh token awal: " + " | ".join(res_bert["sample_tokens"]))

            else:
                with st.spinner("Menjalankan inferensi Baseline TF-IDF + Logistic Regression..."):
                    res_base, err_base = predict_baseline(news_input)

                if err_base:
                    st.error(err_base)
                else:
                    st.markdown("### Hasil Analisis Baseline (TF-IDF + Logistic Regression)")
                    render_prediction_card(res_base)
                    with st.expander("Fitur N-Gram Paling Berpengaruh pada Teks Ini"):
                        st.write(f"Total fitur TF-IDF aktif dalam kosakata latih: `{res_base['active_features']}`")
                        if res_base["top_contributions"]:
                            st.dataframe(pd.DataFrame(res_base["top_contributions"]), width="stretch", hide_index=True)
                        else:
                            st.caption("Tidak ada fitur n-gram dari teks ini yang ditemukan dalam kosakata latih.")

            st.markdown(
                """
                <div class="disclaimer-box">
                    <strong>Peringatan Metodologis (Bab 3.8 Laporan):</strong><br>
                    Sistem mengklasifikasikan teks berdasarkan pola bahasa dari korpus latih (TurnBackHoax, CNN Indonesia, Kompas, dan Tempo).
                    Skor keyakinan tinggi menggambarkan keyakinan internal model terhadap label korpus, <em>bukan bukti verifikasi fakta lapangan</em>.
                    Pengguna tetap perlu memeriksa sumber primer dan kanal pemeriksa fakta resmi.
                </div>
                """,
                unsafe_allow_html=True,
            )

# ==============================================================================
# TAB 2: PERMASALAHAN & METODE AI
# ==============================================================================
with tab_method:
    st.markdown("### 1. Permasalahan yang Diselesaikan")
    st.markdown(
        """
        Pembaca pesan berantai sering hanya menerima potongan judul atau narasi singkat tanpa konteks media.
        Sistem ini dikembangkan sebagai alat bantu penyaringan awal untuk memetakan teks berita berbahasa Indonesia
        ke dua kelas (**Valid = 0**, **Hoaks = 1**) sekaligus menjawab tiga tantangan utama pengembangan:
        1. **Perbedaan gaya bahasa**: pesan berantai yang provokatif berbeda dari gaya penulisan redaksi berita.
        2. **Pencegahan kebocoran data (*data leakage*)**: penanda seperti `[SALAH]`, `[DISINFORMASI]`, `[KLARIFIKASI]`, dan `(HOAKS)` pada judul TurnBackHoax dihapus memakai regex sebelum pelatihan agar model tidak sekadar menghafal tag pemeriksa fakta.
        3. **Risiko salah tafsir skor**: antarmuka menyertakan peringatan metodologis bahwa prediksi tidak menggantikan verifikasi fakta jurnalistik.
        """
    )

    col_d1, col_d2 = st.columns([1.15, 1])
    with col_d1:
        st.markdown("### 2. Komposisi Korpus Bersih & Partisi")
        dataset_df = pd.DataFrame(
            [
                {"Sumber": "TurnBackHoax (MAFINDO)", "Label Korpus": "Hoaks (1)", "Jumlah Teks": "10.366"},
                {"Sumber": "CNN Indonesia", "Label Korpus": "Valid (0)", "Jumlah Teks": "9.630"},
                {"Sumber": "Kompas", "Label Korpus": "Valid (0)", "Jumlah Teks": "4.729"},
                {"Sumber": "Tempo", "Label Korpus": "Valid (0)", "Jumlah Teks": "6.592"},
                {"Sumber": "Total Korpus Bersih", "Label Korpus": "20.951 Valid / 10.366 Hoaks", "Jumlah Teks": "31.317"},
            ]
        )
        st.dataframe(dataset_df, width="stretch", hide_index=True)

        split_df = pd.DataFrame(
            [
                {"Partisi": "Latih (80%)", "Valid (0)": "16.760", "Hoaks (1)": "8.293", "Total": "25.053"},
                {"Partisi": "Validasi (10%)", "Valid (0)": "2.095", "Hoaks (1)": "1.037", "Total": "3.132"},
                {"Partisi": "Uji (10%)", "Valid (0)": "2.096", "Hoaks (1)": "1.036", "Total": "3.132"},
            ]
        )
        st.dataframe(split_df, width="stretch", hide_index=True)

    with col_d2:
        dist_img = os.path.join("reports", "figures", "01_distribusi_dataset.png")
        if os.path.exists(dist_img):
            st.image(dist_img, caption="Distribusi kelas dan panjang teks pada korpus bersih.", width="stretch")

    st.markdown("### 3. Perbandingan Dua Metode Kecerdasan Artifisial")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            """
            <div class="section-card">
                <h4>Model Pembanding: TF-IDF + Logistic Regression</h4>
                <ul>
                    <li><strong>Representasi:</strong> Unigram dan Bigram (<code>ngram_range=(1,2)</code>), <code>min_df=3</code>, maksimal 50.000 fitur, <code>sublinear_tf=True</code>.</li>
                    <li><strong>Klasifier:</strong> Regresi Logistik dengan <code>C=10.0</code> dan <code>class_weight='balanced'</code>.</li>
                    <li><strong>Karakteristik:</strong> Sangat cepat dan transparan per kata, tetapi rentan terkecoh bila berita valid mengutip kata-kata provokatif.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            """
            <div class="section-card">
                <h4>Model Utama: Fine-Tuning IndoBERT</h4>
                <ul>
                    <li><strong>Arsitektur:</strong> <code>indobenchmark/indobert-base-p1</code> (12 lapisan encoder, 12 attention heads, dimensi 768).</li>
                    <li><strong>Konfigurasi:</strong> Batas 128 token, AdamW (<code>lr=2e-5</code>, weight decay 0,01), warmup 10%, 2 epoch, effective batch size 16.</li>
                    <li><strong>Optimalisasi Memori:</strong> Mixed Precision FP16 dan Gradient Checkpointing untuk GPU VRAM 4 GB (RTX 2050).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==============================================================================
# TAB 3: HASIL PENGUJIAN & EVALUASI
# ==============================================================================
with tab_eval:
    st.markdown("### 1. Ringkasan Kinerja pada 3.132 Teks Uji Independen")
    if metrics_bert and metrics_base:
        fp_base = metrics_base["confusion_matrix"]["FP"]
        fp_bert = metrics_bert["confusion_matrix"]["FP"]
        fp_drop = ((fp_base - fp_bert) / fp_base) * 100.0

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                f'<div class="metric-tile"><div class="metric-tile-label">Akurasi IndoBERT</div>'
                f'<div class="metric-tile-val">{metrics_bert["accuracy"]*100:.2f}%</div>'
                f'<div class="metric-tile-sub">Baseline: {metrics_base["accuracy"]*100:.2f}% (+{(metrics_bert["accuracy"]-metrics_base["accuracy"])*100:.2f} poin)</div></div>',
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f'<div class="metric-tile"><div class="metric-tile-label">Macro-F1 IndoBERT</div>'
                f'<div class="metric-tile-val">{metrics_bert["macro_f1"]:.4f}</div>'
                f'<div class="metric-tile-sub">Baseline: {metrics_base["macro_f1"]:.4f} (+{metrics_bert["macro_f1"]-metrics_base["macro_f1"]:.4f})</div></div>',
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f'<div class="metric-tile"><div class="metric-tile-label">False Positive (Valid divonis Hoaks)</div>'
                f'<div class="metric-tile-val">{fp_bert} kasus</div>'
                f'<div class="metric-tile-sub">Baseline: {fp_base} kasus (turun {fp_drop:.1f}%)</div></div>',
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f'<div class="metric-tile"><div class="metric-tile-label">False Negative (Hoaks lolos)</div>'
                f'<div class="metric-tile-val">{metrics_bert["confusion_matrix"]["FN"]} kasus</div>'
                f'<div class="metric-tile-sub">Baseline: {metrics_base["confusion_matrix"]["FN"]} kasus</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("#### Metrik Uji per Kelas & Matriks Kebingungan")
        c_t1, c_t2 = st.columns(2)
        with c_t1:
            per_class_df = pd.DataFrame(
                [
                    {
                        "Model": "Baseline",
                        "Kelas": "Valid (0)",
                        "Precision": f"{metrics_base['class_valid']['precision']:.4f}",
                        "Recall": f"{metrics_base['class_valid']['recall']:.4f}",
                        "F1-Score": f"{metrics_base['class_valid']['f1']:.4f}",
                    },
                    {
                        "Model": "Baseline",
                        "Kelas": "Hoaks (1)",
                        "Precision": f"{metrics_base['class_hoax']['precision']:.4f}",
                        "Recall": f"{metrics_base['class_hoax']['recall']:.4f}",
                        "F1-Score": f"{metrics_base['class_hoax']['f1']:.4f}",
                    },
                    {
                        "Model": "IndoBERT",
                        "Kelas": "Valid (0)",
                        "Precision": f"{metrics_bert['class_valid']['precision']:.4f}",
                        "Recall": f"{metrics_bert['class_valid']['recall']:.4f}",
                        "F1-Score": f"{metrics_bert['class_valid']['f1']:.4f}",
                    },
                    {
                        "Model": "IndoBERT",
                        "Kelas": "Hoaks (1)",
                        "Precision": f"{metrics_bert['class_hoax']['precision']:.4f}",
                        "Recall": f"{metrics_bert['class_hoax']['recall']:.4f}",
                        "F1-Score": f"{metrics_bert['class_hoax']['f1']:.4f}",
                    },
                ]
            )
            st.dataframe(per_class_df, width="stretch", hide_index=True)

        with c_t2:
            cm_df = pd.DataFrame(
                [
                    {
                        "Label Sebenarnya": "Valid (0)",
                        "Prediksi": "Valid (TN)",
                        "Baseline": metrics_base["confusion_matrix"]["TN"],
                        "IndoBERT": metrics_bert["confusion_matrix"]["TN"],
                    },
                    {
                        "Label Sebenarnya": "Valid (0)",
                        "Prediksi": "Hoaks (FP)",
                        "Baseline": metrics_base["confusion_matrix"]["FP"],
                        "IndoBERT": metrics_bert["confusion_matrix"]["FP"],
                    },
                    {
                        "Label Sebenarnya": "Hoaks (1)",
                        "Prediksi": "Valid (FN)",
                        "Baseline": metrics_base["confusion_matrix"]["FN"],
                        "IndoBERT": metrics_bert["confusion_matrix"]["FN"],
                    },
                    {
                        "Label Sebenarnya": "Hoaks (1)",
                        "Prediksi": "Hoaks (TP)",
                        "Baseline": metrics_base["confusion_matrix"]["TP"],
                        "IndoBERT": metrics_bert["confusion_matrix"]["TP"],
                    },
                ]
            )
            st.dataframe(cm_df, width="stretch", hide_index=True)

        if "history" in metrics_bert:
            st.markdown("#### Riwayat Pelatihan IndoBERT per Epoch")
            hist = metrics_bert["history"]
            hist_rows = []
            for ep in range(len(hist["train_loss"])):
                hist_rows.append(
                    {
                        "Epoch": ep + 1,
                        "Loss Latih": f"{hist['train_loss'][ep]:.4f}",
                        "Loss Validasi": f"{hist['val_loss'][ep]:.4f}",
                        "Macro-F1 Validasi": f"{hist['val_macro_f1'][ep]:.4f}",
                        "Akurasi Validasi": f"{hist['val_acc'][ep]*100:.2f}%",
                    }
                )
            st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)
    else:
        st.warning("Berkas JSON hasil evaluasi belum lengkap di direktori `reports/`.")

    st.markdown("### 2. Visualisasi Evaluasi Eksperimen")
    fig_comp = os.path.join("reports", "figures", "04_perbandingan_model.png")
    fig_curves = os.path.join("reports", "figures", "03_training_curves_indobert.png")
    fig_cm_base = os.path.join("reports", "figures", "02_cm_baseline.png")
    fig_cm_bert = os.path.join("reports", "figures", "03_cm_indobert.png")
    fig_ngrams = os.path.join("reports", "figures", "02_top_ngrams_baseline.png")

    g1, g2 = st.columns(2)
    with g1:
        if os.path.exists(fig_comp):
            st.image(fig_comp, caption="Perbandingan metrik IndoBERT vs Baseline pada 3.132 teks uji.", width="stretch")
    with g2:
        if os.path.exists(fig_curves):
            st.image(fig_curves, caption="Kurva pelatihan dan validasi IndoBERT (Epoch 1 dan 2).", width="stretch")

    g3, g4 = st.columns(2)
    with g3:
        if os.path.exists(fig_cm_bert):
            st.image(fig_cm_bert, caption="Confusion Matrix IndoBERT (FP = 13, FN = 12).", width="stretch")
    with g4:
        if os.path.exists(fig_cm_base):
            st.image(fig_cm_base, caption="Confusion Matrix Baseline TF-IDF + LR (FP = 37, FN = 12).", width="stretch")

    if os.path.exists(fig_ngrams):
        with st.expander("Lihat Top N-Gram Informatif Model Baseline"):
            st.image(fig_ngrams, caption="Bobot koefisien n-gram teratas pada Regresi Logistik.", width="stretch")

st.divider()
st.markdown(
    '<div class="app-footer">Proyek UAS Kecerdasan Artifisial 2026 &bull; Jurusan Informatika, FMIPA, Universitas Syiah Kuala &bull; Kelompok 9</div>',
    unsafe_allow_html=True,
)
