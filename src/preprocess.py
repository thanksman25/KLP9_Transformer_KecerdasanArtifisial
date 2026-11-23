"""
Modul Prapemrosesan Data & Stratified Splitting
Deteksi Berita Hoaks Berbahasa Indonesia Menggunakan Transformer
Kelompok 9 - Universitas Syiah Kuala (2026)
Sesuai Bab 3.2, 3.4, dan 3.5 Laporan Penelitian.
"""

import os
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def clean_hoax_title(title: str) -> str:
    """
    Menghapus tag verifikasi fakta dari judul TurnBackHoax
    seperti [SALAH], [DISINFORMASI], [KLARIFIKASI], dll.
    Pencegahan Data Leakage (Bab 3.5).
    """
    if not isinstance(title, str):
        return ""
    pattern_bracket = r"^\[(?:SALAH|DISINFORMASI|KLARIFIKASI|HOAKS|HOAX|BENAR|MISINFORMASI|SATIR|PARODI|MANIPULASI)[^\]]*\]\s*"
    pattern_paren = r"^\((?:SALAH|DISINFORMASI|KLARIFIKASI|HOAKS|HOAX|BENAR|MISINFORMASI|SATIR|PARODI|MANIPULASI)[^\)]*\)\s*"
    cleaned = re.sub(pattern_bracket, "", title, flags=re.IGNORECASE)
    cleaned = re.sub(pattern_paren, "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def normalize_whitespace(text: str) -> str:
    """
    Menghapus whitespace berlebih dan merapikan string teks.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_and_preprocess_all(
    tbh_path: str = "archive/Cleaned/dataset_turnbackhoax_10_cleaned.xlsx",
    cnn_path: str = "archive/Cleaned/dataset_cnn_10k_cleaned.xlsx",
    kompas_path: str = "archive/Cleaned/dataset_kompas_4k_cleaned.xlsx",
    tempo_path: str = "archive/Cleaned/dataset_tempo_6k_cleaned.xlsx",
) -> pd.DataFrame:
    """
    Memuat dan membersihkan 4 dataset (TurnBackHoax, CNN, Kompas, Tempo).
    Menggabungkan judul dan isi berita secara konsisten.
    Label: 1 = Hoaks, 0 = Valid.
    """
    print("1. Memuat dataset...")
    raw_tbh = pd.read_excel(tbh_path)
    raw_cnn = pd.read_excel(cnn_path)
    raw_kompas = pd.read_excel(kompas_path)
    raw_tempo = pd.read_excel(tempo_path)

    print(f"   - TurnBackHoax : {len(raw_tbh):,} baris")
    print(f"   - CNN          : {len(raw_cnn):,} baris")
    print(f"   - Kompas       : {len(raw_kompas):,} baris")
    print(f"   - Tempo        : {len(raw_tempo):,} baris")

    print("\n2. Membersihkan dan menyatukan format data...")
    # 1. TurnBackHoax (Label 1 = Hoaks)
    tbh_records = []
    for _, row in raw_tbh.iterrows():
        c_title = clean_hoax_title(str(row["Title"]))
        c_narasi = (
            str(row["Clean Narasi"])
            if pd.notna(row["Clean Narasi"]) and str(row["Clean Narasi"]).strip() != ""
            else ""
        )
        combined = (c_title + " " + c_narasi).strip()
        tbh_records.append(
            {"text": normalize_whitespace(combined), "label": 1, "source": "turnbackhoax"}
        )
    df_tbh = pd.DataFrame(tbh_records)

    # 2. CNN (Label 0 = Valid)
    cnn_records = []
    for _, row in raw_cnn.iterrows():
        text_content = (
            str(row["text_new"])
            if pd.notna(row["text_new"])
            else str(row.get("Title", ""))
        )
        cnn_records.append(
            {"text": normalize_whitespace(text_content), "label": 0, "source": "cnn"}
        )
    df_cnn = pd.DataFrame(cnn_records)

    # 3. Kompas (Label 0 = Valid)
    kompas_records = []
    for _, row in raw_kompas.iterrows():
        text_content = (
            str(row["text_new"])
            if pd.notna(row["text_new"])
            else str(row.get("Title", ""))
        )
        kompas_records.append(
            {"text": normalize_whitespace(text_content), "label": 0, "source": "kompas"}
        )
    df_kompas = pd.DataFrame(kompas_records)

    # 4. Tempo (Label 0 = Valid)
    tempo_records = []
    for _, row in raw_tempo.iterrows():
        text_content = (
            str(row["text_new"])
            if pd.notna(row["text_new"])
            else str(row.get("Title", ""))
        )
        tempo_records.append(
            {"text": normalize_whitespace(text_content), "label": 0, "source": "tempo"}
        )
    df_tempo = pd.DataFrame(tempo_records)

    df_combined = pd.concat([df_tbh, df_cnn, df_kompas, df_tempo], ignore_index=True)
    print(f"   Total gabungan: {len(df_combined):,} baris")

    print("\n3. Menyaring teks pendek (<10 karakter) & duplikasi...")
    df_filtered = df_combined[df_combined["text"].str.len() >= 10].copy()
    dropped_short = len(df_combined) - len(df_filtered)

    dup_count = df_filtered.duplicated(subset=["text"]).sum()
    df_clean = df_filtered.drop_duplicates(subset=["text"]).reset_index(drop=True)

    print(f"   - Teks dibuang (<10 char) : {dropped_short}")
    print(f"   - Teks duplikat dibuang    : {dup_count}")
    print(f"   - Total data bersih final  : {len(df_clean):,} baris")

    return df_clean


def split_and_save(
    df: pd.DataFrame,
    output_dir: str = "data",
    random_state: int = 42,
):
    """
    Membagi dataset secara terstratifikasi (Stratified Split):
    80% Data Latih, 10% Data Validasi, 10% Data Uji (Bab 3.4).
    """
    os.makedirs(output_dir, exist_ok=True)
    print("\n4. Pembagian dataset terstratifikasi (80% Train, 10% Val, 10% Test)...")

    # Split 80% train, 20% temp
    train_df, temp_df = train_test_split(
        df, test_size=0.20, random_state=random_state, stratify=df["label"]
    )

    # Split 20% temp -> 50% val (10% total) dan 50% test (10% total)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=random_state, stratify=temp_df["label"]
    )

    # Simpan ke CSV
    clean_path = os.path.join(output_dir, "dataset_cleaned.csv")
    train_path = os.path.join(output_dir, "train.csv")
    val_path = os.path.join(output_dir, "val.csv")
    test_path = os.path.join(output_dir, "test.csv")

    df.to_csv(clean_path, index=False, encoding="utf-8")
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    val_df.to_csv(val_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    print(f"   - Train set : {len(train_df):,} baris ({len(train_df)/len(df)*100:.1f}%) -> {train_path}")
    print(f"   - Val set   : {len(val_df):,} baris ({len(val_df)/len(df)*100:.1f}%) -> {val_path}")
    print(f"   - Test set  : {len(test_df):,} baris ({len(test_df)/len(df)*100:.1f}%) -> {test_path}")

    summary = pd.DataFrame({
        "Train (80%)": train_df["label"].value_counts(),
        "Val (10%)": val_df["label"].value_counts(),
        "Test (10%)": test_df["label"].value_counts(),
        "Total (100%)": df["label"].value_counts(),
    }, index=[0, 1])
    summary.index = ["Valid (0)", "Hoaks (1)"]
    print("\nRingkasan Distribusi Kelas:")
    print(summary)

    return train_df, val_df, test_df


if __name__ == "__main__":
    df_clean = load_and_preprocess_all()
    split_and_save(df_clean)
