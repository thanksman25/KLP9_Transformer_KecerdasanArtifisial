"""
Aplikasi Web Antarmuka Deteksi Berita Hoaks Berbahasa Indonesia
Menggunakan Model Transformer (IndoBERT) & Baseline TF-IDF
Kelompok 9 - Kecerdasan Artifisial, Universitas Syiah Kuala (2026)
Sesuai Bab 3.8 Laporan Penelitian.
"""

import os
import joblib
import torch
import numpy as np
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Deteksi Hoaks - IndoBERT (Kelompok 9)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling CSS
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .badge-hoax {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 0.6rem 1.2rem;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: 700;
        text-align: center;
        border: 2px solid #EF4444;
    }
    .badge-valid {
        background-color: #DCFCE7;
        color: #166534;
        padding: 0.6rem 1.2rem;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: 700;
        text-align: center;
        border: 2px solid #22C55E;
    }
    .disclaimer-box {
        background-color: #FFFBEB;
        border-left: 5px solid #F59E0B;
        padding: 0.8rem 1rem;
        border-radius: 4px;
        font-size: 0.9rem;
        color: #92400E;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Cache pemuatan model agar cepat
@st.cache_resource
def load_indobert_model():
    model_dir = "models/best_indobert"
    if not os.path.exists(model_dir):
        return None, None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return tokenizer, model, device

@st.cache_resource
def load_baseline_model():
    model_path = "models/baseline_tfidf_lr.joblib"
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)


# Sidebar Info & Model Selection
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/4/4b/Logo_Universitas_Syiah_Kuala.png", width=120)
    st.markdown("### **Kelompok 9 - Kecerdasan Artifisial**")
    st.markdown("""
    **Anggota Tim:**
    1. Raisa Salsa Nabila (2408107010007)
    2. Thary Nabila Jannatul Rizki (2408107010009)
    3. Abdan Syakura Bin Yasir (2408107010014)
    4. Aulia Luthfi (2408107010033)
    5. Yogi Wanda Putra (2408107010056)
    
    *Jurusan Informatika, FMIPA, Universitas Syiah Kuala (2026)*
    """)
    st.divider()

    st.markdown("#### **Pengaturan Model:**")
    selected_model_type = st.radio(
        "Pilih Model Inferensi:",
        options=["IndoBERT (Transformer - Unggul)", "TF-IDF + Logistic Regression (Baseline)"],
        index=0
    )

    st.markdown("---")
    st.markdown("#### **Ringkasan Performa Uji:**")
    st.markdown("""
    | Model | Akurasi | Macro-F1 |
    | :--- | :---: | :---: |
    | **IndoBERT** | **99.20%** | **0.9910** |
    | **Baseline** | 98.44% | 0.9824 |
    """)

# Main Page Header
st.markdown('<div class="main-title">🛡️ Sistem Deteksi Berita Hoaks Berbahasa Indonesia</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Klasifikasi Otomatis Teks Berita Menggunakan Fine-Tuning Model Deep Learning Transformer (IndoBERT)</div>', unsafe_allow_html=True)

# Presets Contoh
st.markdown("##### 💡 Coba Sampel Berita Cepat:")
col_ex1, col_ex2, col_ex3 = st.columns(3)

sample_text_hoax = "Beredar pesan di grup WhatsApp bahwa pemerintah akan mematikan jaringan internet nasional secara serentak selama tiga hari mulai malam ini. Harap segera amankan saldo rekening dan tarik tunai."
sample_text_valid = "Presiden Joko Widodo didampingi Menteri PUPR meresmikan proyek jalan tol ruas baru sepanjang 45 kilometer. Pembangunan infrastruktur ini diharapkan dapat memangkas waktu tempuh antarkota dan menekan biaya logistik daerah."
sample_text_health = "Kementerian Kesehatan mengonfirmasi bahwa imunisasi polio dosis tambahan telah menjangkau lebih dari 8,5 juta anak di seluruh wilayah sasaran dengan pengawasan ketat tenaga medis."

if "input_text" not in st.session_state:
    st.session_state.input_text = ""

with col_ex1:
    if st.button("🚨 Contoh 1: Isu Hoaks WhatsApp"):
        st.session_state.input_text = sample_text_hoax
with col_ex2:
    if st.button("📰 Contoh 2: Berita Pembangunan Tol (Valid)"):
        st.session_state.input_text = sample_text_valid
with col_ex3:
    if st.button("🏥 Contoh 3: Berita Imunisasi Kemenkes (Valid)"):
        st.session_state.input_text = sample_text_health

# Text Area Input
news_input = st.text_area(
    "Masukkan Teks Berita (Judul dan/atau Narasi Artikel):",
    value=st.session_state.input_text,
    height=160,
    placeholder="Ketik atau tempelkan teks berita berbahasa Indonesia di sini..."
)

col_btn, col_clear = st.columns([1, 6])
with col_btn:
    analyze_btn = st.button("🔍 Deteksi Berita", type="primary", use_container_width=True)

if analyze_btn:
    if not news_input.strip():
        st.warning("Silakan masukkan teks berita terlebih dahulu sebelum melakukan deteksi.")
    else:
        with st.spinner("Menganalisis semantik dan konteks kalimat..."):
            pred_class = None
            prob_hoax = 0.0
            prob_valid = 0.0

            if "IndoBERT" in selected_model_type:
                tokenizer, model, device = load_indobert_model()
                if model is None:
                    st.error("Model IndoBERT belum ditemukan di folder `models/best_indobert`.")
                else:
                    inputs = tokenizer(
                        news_input,
                        return_tensors="pt",
                        truncation=True,
                        max_length=128,
                        padding=True
                    ).to(device)
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                            outputs = model(**inputs)
                            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
                    prob_valid = float(probs[0])
                    prob_hoax = float(probs[1])
                    pred_class = int(np.argmax(probs))
            else:
                baseline_art = load_baseline_model()
                if baseline_art is None:
                    st.error("Model baseline belum ditemukan di folder `models/baseline_tfidf_lr.joblib`.")
                else:
                    vec = baseline_art["vectorizer"]
                    clf = baseline_art["model"]
                    X = vec.transform([news_input])
                    probs = clf.predict_proba(X)[0]
                    prob_valid = float(probs[0])
                    prob_hoax = float(probs[1])
                    pred_class = int(np.argmax(probs))

            if pred_class is not None:
                st.markdown("### Hasil Analisis Sistem:")
                col_res1, col_res2 = st.columns([1, 1])

                with col_res1:
                    if pred_class == 1:
                        st.markdown(
                            f'<div class="badge-hoax">⚠️ TERDETEKSI: HOAKS / BERITA PALSU<br>'
                            f'<span style="font-size:1rem; font-weight:normal;">Tingkat Keyakinan: {prob_hoax*100:.2f}%</span></div>',
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            f'<div class="badge-valid">✅ TERDETEKSI: VALID / FAKTUAL<br>'
                            f'<span style="font-size:1rem; font-weight:normal;">Tingkat Keyakinan: {prob_valid*100:.2f}%</span></div>',
                            unsafe_allow_html=True
                        )

                with col_res2:
                    st.markdown("##### Distribusi Probabilitas Prediksi:")
                    st.write(f"🟢 **Probabilitas Valid**: `{prob_valid*100:.2f}%`")
                    st.progress(prob_valid)
                    st.write(f"🔴 **Probabilitas Hoaks**: `{prob_hoax*100:.2f}%`")
                    st.progress(prob_hoax)

                # Disclaimer Penting Sesuai Bab 3.8
                st.markdown("""
                <div class="disclaimer-box">
                    <strong>⚠️ Peringatan Metodologis (Bab 3.8):</strong><br>
                    Sistem ini mendeteksi berita berdasarkan pembelajaran pola representasi bahasa teks dari korpus latih. 
                    Sistem <em>tidak melakukan verifikasi langsung ke fakta lapangan atau sumber eksternal</em> secara otomatis, 
                    dan tidak menggantikan proses pemeriksaan fakta jurnalistik profesional.
                </div>
                """, unsafe_allow_html=True)

# Footer
st.divider()
st.markdown(
    "<center><small>Proyek Akhir Kecerdasan Artifisial 2026 | Jurusan Informatika Universitas Syiah Kuala | Kelompok 9</small></center>",
    unsafe_allow_html=True
)
