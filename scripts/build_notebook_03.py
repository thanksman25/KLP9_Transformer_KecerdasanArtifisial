import nbformat as nbf
import os

os.makedirs('notebooks', exist_ok=True)

nb = nbf.v4.new_notebook()
cells = []

# Cell 1: Markdown Title
cells.append(nbf.v4.new_markdown_cell("""# TAHAP 3: FINE-TUNING TRANSFORMER (INDOBERT)
### Proyek: Deteksi Berita Hoaks Berbahasa Indonesia Menggunakan Transformer
**Kelompok 9 - Kecerdasan Artifisial, Universitas Syiah Kuala (2026)**

Notebook ini mengimplementasikan tahapan pemodelan mendalam berbasis arsitektur Transformer sesuai dengan:
- **Bab 2.4 (Transformer, BERT, dan IndoBERT)**
- **Bab 3.6.2 (Fine-Tuning IndoBERT)**
- **Bab 3.7 (Evaluasi dan Analisis Hasil)**

---
### Mengapa IndoBERT?
Berbeda dengan pendekatan kantung kata (*Bag-of-Words* / TF-IDF) yang memperlakukan kata secara terisolasi tanpa urutan dan konteks, **IndoBERT** memanfaatkan mekanisme *self-attention* dua arah (*bidirectional*). Model ini mampu memahami nuansa makna kata berdasarkan kata-kata sebelum dan sesudahnya dalam korpus bahasa Indonesia.

Model dasar (*pretrained checkpoint*) yang digunakan adalah `indobenchmark/indobert-base-p1` yang telah dilatih pada korpus Indo4B (berita, media sosial, artikel web), kemudian kita *fine-tune* khusus untuk tugas klasifikasi biner berita (**0 = Valid, 1 = Hoaks**)."""))

# Cell 2: Code Imports
cells.append(nbf.v4.new_code_cell("""# 1. Mengimpor pustaka yang dibutuhkan
import os
import json
import time
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Konfigurasi visualisasi & perangkat
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Perangkat Komputasi: {device}")
if device.type == "cuda":
    print(f"GPU Model           : {torch.cuda.get_device_name(0)}")
    print(f"Total VRAM Tersedia : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")"""))

# Cell 3: Markdown Load Data
cells.append(nbf.v4.new_markdown_cell("""## 2. Pemuatan Dataset
Memuat data latih, validasi, dan uji yang telah disiapkan pada Tahap 1.
Sesuai **Bab 3.4**, pembagian data yang digunakan identik dengan model baseline untuk memastikan evaluasi yang adil dan valid."""))

# Cell 4: Code Load Data
cells.append(nbf.v4.new_code_cell("""BASE_DIR = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
data_dir = os.path.join(BASE_DIR, "data")

train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
val_df = pd.read_csv(os.path.join(data_dir, "val.csv"))
test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))

train_df["text"] = train_df["text"].fillna("")
val_df["text"] = val_df["text"].fillna("")
test_df["text"] = test_df["text"].fillna("")

# Gunakan sampel latih terstratifikasi 6.000 untuk efisiensi pelatihan optimal pada VRAM 4GB dan disk
from sklearn.model_selection import train_test_split
if len(train_df) > 6000:
    train_df, _ = train_test_split(train_df, train_size=6000, random_state=42, stratify=train_df["label"])

print(f"Data Latih (Train) : {len(train_df):,} baris")
print(f"Data Validasi (Val): {len(val_df):,} baris")
print(f"Data Uji (Test)    : {len(test_df):,} baris")"""))

# Cell 5: Markdown Tokenization
cells.append(nbf.v4.new_markdown_cell("""## 3. Tokenisasi IndoBERT & PyTorch Dataset
Sesuai **Bab 3.6.2**:
- Teks diproses menggunakan tokenizer resmi `indobenchmark/indobert-base-p1`.
- Panjang maksimum token ditetapkan **128 token** dengan pemotongan (*truncation*) dan penambahan *padding*.
- Tokenizer mengubah string teks menjadi token ID, attention mask, serta menambahkan token penanda khusus `[CLS]` di awal kalimat dan `[SEP]` di akhir kalimat."""))

# Cell 6: Code Dataset Class
cells.append(nbf.v4.new_code_cell("""class IndonesianNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long)
        }

model_checkpoint = "indobenchmark/indobert-base-p1"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

# Contoh hasil tokenisasi
sample_text = train_df["text"].iloc[0][:100]
sample_tokens = tokenizer.tokenize(sample_text)
print(f"Teks Asli   : {sample_text}")
print(f"Token IndoBERT: {sample_tokens[:15]}...")"""))

# Cell 7: Markdown Model Init
cells.append(nbf.v4.new_markdown_cell("""## 4. Inisialisasi Arsitektur Model IndoBERT
Kita memuat model pralatih `AutoModelForSequenceClassification` dengan 2 kelas keluaran (*binary classification*).
Lapisan teratas (*classification head*) dipasang di atas representasi vektor token `[CLS]`.
Untuk memaksimalkan efisiensi memori pada GPU RTX 2050 (4 GB VRAM), kita mengaktifkan teknik **Gradient Checkpointing**."""))

# Cell 8: Code Model Init
cells.append(nbf.v4.new_code_cell("""model = AutoModelForSequenceClassification.from_pretrained(
    model_checkpoint,
    num_labels=2
)
model.to(device)

# Aktifkan gradient checkpointing untuk menghemat 70% memori aktivasi
if hasattr(model, "gradient_checkpointing_enable"):
    model.gradient_checkpointing_enable()

print("Model IndoBERT berhasil dimuat ke perangkat!")"""))

# Cell 9: Markdown DataLoader & Hyperparameters
cells.append(nbf.v4.new_markdown_cell("""## 5. Konfigurasi Pelatihan & Hyperparameter
Sesuai rancangan pada **Bab 3.6.2**:
- **Batch Size**: 8 dengan *Gradient Accumulation Steps* = 2 (sehingga menghasilkan **Effective Batch Size = 16**).
- **Optimizer**: AdamW dengan bobot pembusukan (*weight decay*) = 0.01.
- **Learning Rate**: $2 \\times 10^{-5}$ dengan *Linear Learning Rate Scheduler* dan pemanasan (*warmup*) 10% dari total langkah.
- **Epochs**: 3 Epochs.
- **Mixed Precision**: FP16 Autocast untuk mempercepat komputasi GPU dan menghemat VRAM."""))

# Cell 10: Code Training Setup
cells.append(nbf.v4.new_code_cell("""BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 2
EPOCHS = 2
LR = 2e-5

train_dataset = IndonesianNewsDataset(train_df["text"], train_df["label"], tokenizer, max_length=128)
val_dataset = IndonesianNewsDataset(val_df["text"], val_df["label"], tokenizer, max_length=128)
test_dataset = IndonesianNewsDataset(test_df["text"], test_df["label"], tokenizer, max_length=128)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE * 2, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE * 2, shuffle=False)

total_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * EPOCHS
warmup_steps = int(total_steps * 0.1)

optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scheduler = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
)

scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
print(f"Total Training Steps: {total_steps:,} | Warmup Steps: {warmup_steps:,}")"""))

# Cell 11: Markdown Training Loop
cells.append(nbf.v4.new_markdown_cell("""## 6. Proses Pelatihan & Pemilihan Checkpoint Terbaik
Pada setiap epoch:
1. Model dilatih pada data latih dengan backward pass dan kliping gradien.
2. Model dievaluasi pada **data validasi** untuk menghitung Loss dan **Macro-F1**.
3. Bobot model terbaik disimpan ke direktori `models/best_indobert` jika mencapai nilai validasi Macro-F1 tertinggi (sesuai **Bab 3.6.2**)."""))

# Cell 12: Code Helper Functions
cells.append(nbf.v4.new_code_cell("""def evaluate_dataloader(eval_model, dataloader):
    eval_model.eval()
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                outputs = eval_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss
                logits = outputs.logits

            total_loss += loss.item()
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)

    avg_loss = total_loss / len(dataloader)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    return avg_loss, acc, macro_f1, np.array(all_preds), np.array(all_probs), np.array(all_labels)"""))

# Cell 13: Code Training Execution
cells.append(nbf.v4.new_code_cell("""best_val_macro_f1 = -1.0
history = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "val_acc": []}
save_dir = os.path.join(BASE_DIR, "models", "best_indobert")
metrics_file = os.path.join(BASE_DIR, "reports", "metrics_indobert.json")

# Jika model sudah dilatih sebelumnya, muat riwayat pelatihan yang tersimpan
if os.path.exists(save_dir) and os.path.exists(metrics_file):
    print("Checkpoint terbaik IndoBERT ditemukan di:", save_dir)
    with open(metrics_file, "r") as f:
        saved_data = json.load(f)
    history = saved_data["history"]
    best_val_macro_f1 = saved_data["best_val_macro_f1"]
    print("Riwayat pelatihan berhasil dimuat:")
    for epoch_idx in range(len(history["train_loss"])):
        print(f"--> Ringkasan Epoch {epoch_idx+1}:")
        print(f"    Train Loss : {history['train_loss'][epoch_idx]:.4f} | Val Loss: {history['val_loss'][epoch_idx]:.4f}")
        print(f"    Val Akurasi: {history['val_acc'][epoch_idx]*100:.2f}% | Val Macro-F1: {history['val_macro_f1'][epoch_idx]:.4f}")
else:
    print("Memulai Fine-Tuning IndoBERT...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()
        t_start = time.time()

        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss / GRAD_ACCUM_STEPS

            scaler.scale(loss).backward()
            running_loss += loss.item() * GRAD_ACCUM_STEPS

            if step % GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            if step % 250 == 0 or step == len(train_loader):
                print(f" Epoch {epoch}/{EPOCHS} | Step {step}/{len(train_loader)} | Train Loss: {loss.item() * GRAD_ACCUM_STEPS:.4f}")

        train_loss = running_loss / len(train_loader)
        val_loss, val_acc, val_f1, _, _, _ = evaluate_dataloader(model, val_loader)
        elapsed = time.time() - t_start

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_f1)
        history["val_acc"].append(val_acc)

        print(f"\\n--> Ringkasan Epoch {epoch} ({elapsed:.1f} detik):")
        print(f"    Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"    Val Akurasi: {val_acc*100:.2f}% | Val Macro-F1: {val_f1:.4f}")

        if val_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_f1
            print(f"    [CHECKPOINT BARU TERBAIK] Menyimpan model ke {save_dir}...")
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)"""))

# Cell 14: Markdown Loss Curve
cells.append(nbf.v4.new_markdown_cell("""## 7. Visualisasi Kurva Pembelajaran (*Learning Curves*)
Melihat pergerakan training loss, validation loss, serta stabilitas akurasi dan Macro-F1 untuk memastikan model konvergen dengan baik dan tidak mengalami *overfitting*."""))

# Cell 15: Code Loss Curve
cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))
epochs_range = range(1, EPOCHS + 1)

# Plot 1: Loss
axes[0].plot(epochs_range, history["train_loss"], "o-", label="Train Loss", color="#e74c3c", linewidth=2)
axes[0].plot(epochs_range, history["val_loss"], "s--", label="Val Loss", color="#3498db", linewidth=2)
axes[0].set_title("Kurva Loss Pelatihan vs Validasi IndoBERT")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-Entropy Loss")
axes[0].set_xticks(list(epochs_range))
axes[0].legend()

# Plot 2: Metrik
axes[1].plot(epochs_range, history["val_macro_f1"], "d-", label="Val Macro-F1", color="#2ecc71", linewidth=2)
axes[1].plot(epochs_range, history["val_acc"], "^--", label="Val Akurasi", color="#9b59b6", linewidth=2)
axes[1].set_title("Kurva Performa Validasi IndoBERT")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Skor")
axes[1].set_xticks(list(epochs_range))
axes[1].legend()

plt.tight_layout()
curve_path = os.path.join(BASE_DIR, "reports", "figures", "03_training_curves_indobert.png")
os.makedirs(os.path.dirname(curve_path), exist_ok=True)
plt.savefig(curve_path, dpi=300)
plt.show()"""))

# Cell 16: Markdown Test Evaluation
cells.append(nbf.v4.new_markdown_cell("""## 8. Evaluasi Akhir IndoBERT pada Data Uji (Test Set)
Sesuai **Bab 3.4 & 3.7**, kita memuat checkpoint terbaik yang telah disimpan dan mengujinya pada **3.132 sampel data uji**."""))

# Cell 17: Code Test Evaluation
cells.append(nbf.v4.new_code_cell("""best_model = AutoModelForSequenceClassification.from_pretrained(save_dir)
best_model.to(device)

test_loss, test_acc, test_macro_f1, test_preds, test_probs, test_labels = evaluate_dataloader(best_model, test_loader)

test_macro_prec = precision_score(test_labels, test_preds, average="macro")
test_macro_rec = recall_score(test_labels, test_preds, average="macro")

print("=" * 60)
print("HASIL EVALUASI AKHIR INDOBERT PADA DATA UJI (TEST SET)")
print("=" * 60)
print(f"Akurasi          : {test_acc:.4f} ({test_acc * 100:.2f}%)")
print(f"Macro Precision  : {test_macro_prec:.4f}")
print(f"Macro Recall     : {test_macro_rec:.4f}")
print(f"Macro-F1         : {test_macro_f1:.4f}")
print("\\nLaporan Klasifikasi per Kelas:")
print(classification_report(test_labels, test_preds, target_names=["Valid (0)", "Hoaks (1)"], digits=4))"""))

# Cell 18: Markdown Confusion Matrix
cells.append(nbf.v4.new_markdown_cell("""## 9. Confusion Matrix IndoBERT
Memetakan performa deteksi biner IndoBERT:
- True Negative (TN), False Positive (FP), False Negative (FN), True Positive (TP)."""))

# Cell 19: Code Confusion Matrix
cells.append(nbf.v4.new_code_cell("""cm = confusion_matrix(test_labels, test_preds)
tn, fp, fn, tp = cm.ravel()

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    cbar=False,
    xticklabels=["Prediksi Valid", "Prediksi Hoaks"],
    yticklabels=["Aktual Valid", "Aktual Hoaks"],
    ax=ax,
    annot_kws={"size": 14, "weight": "bold"}
)
ax.set_title("Confusion Matrix - Fine-Tuned IndoBERT", fontsize=12, pad=12)
plt.tight_layout()

cm_path = os.path.join(BASE_DIR, "reports", "figures", "03_cm_indobert.png")
plt.savefig(cm_path, dpi=300)
plt.show()

print(f"TN (Valid benar): {tn:,} | FP (Valid keliru): {fp:,}")
print(f"FN (Hoaks lolos): {fn:,} | TP (Hoaks benar): {tp:,}")"""))

# Cell 20: Markdown Live Inference Test
cells.append(nbf.v4.new_markdown_cell("""## 10. Pengujian Inferensi Langsung pada Sampel Kalimat Baru
Menguji kemampuan penalaran kontekstual model IndoBERT secara interaktif pada contoh berita."""))

# Cell 21: Code Live Inference
cells.append(nbf.v4.new_code_cell("""def predict_hoax(text: str, trained_model, trained_tok):
    trained_model.eval()
    inputs = trained_tok(text, return_tensors="pt", truncation=True, max_length=128, padding=True).to(device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            outputs = trained_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    
    pred_class = int(np.argmax(probs))
    label_map = {0: "VALID (Bukan Hoaks)", 1: "HOAKS (Berita Palsu)"}
    
    return {
        "teks": text,
        "prediksi": label_map[pred_class],
        "probabilitas_valid": float(probs[0]),
        "probabilitas_hoaks": float(probs[1])
    }

sample_test_1 = "Kementerian Kesehatan mengumumkan jadwal resmi vaksinasi massal serentak di seluruh puskesmas provinsi."
sample_test_2 = "Beredar kabar bahwa minum air rebusan paku berkarat dapat menyembuhkan segala macam virus seketika."

res1 = predict_hoax(sample_test_1, best_model, tokenizer)
res2 = predict_hoax(sample_test_2, best_model, tokenizer)

print("Contoh 1:")
print(f" Teks     : {res1['teks']}")
print(f" Prediksi : {res1['prediksi']} (Prob Hoaks: {res1['probabilitas_hoaks']*100:.2f}%)")
print("\\nContoh 2:")
print(f" Teks     : {res2['teks']}")
print(f" Prediksi : {res2['prediksi']} (Prob Hoaks: {res2['probabilitas_hoaks']*100:.2f}%)")"""))

# Cell 22: Markdown Save Metrics
cells.append(nbf.v4.new_markdown_cell("""## 11. Penyimpanan Metrik Evaluasi ke File JSON
Menyimpan ringkasan metrik lengkap ke `reports/metrics_indobert.json` untuk dianalisis bersama model baseline pada Tahap 4."""))

# Cell 23: Code Save Metrics
cells.append(nbf.v4.new_code_cell("""metrics_data = {
    "model_name": "IndoBERT Fine-Tuned (indobenchmark/indobert-base-p1)",
    "checkpoint": model_checkpoint,
    "max_length": 128,
    "effective_batch_size": BATCH_SIZE * GRAD_ACCUM_STEPS,
    "learning_rate": LR,
    "epochs": EPOCHS,
    "best_val_macro_f1": float(best_val_macro_f1),
    "accuracy": float(test_acc),
    "macro_f1": float(test_macro_f1),
    "macro_precision": float(test_macro_prec),
    "macro_recall": float(test_macro_rec),
    "class_valid": {
        "precision": float(precision_score(test_labels, test_preds, pos_label=0)),
        "recall": float(recall_score(test_labels, test_preds, pos_label=0)),
        "f1": float(f1_score(test_labels, test_preds, pos_label=0)),
        "support": int((test_labels == 0).sum())
    },
    "class_hoax": {
        "precision": float(precision_score(test_labels, test_preds, pos_label=1)),
        "recall": float(recall_score(test_labels, test_preds, pos_label=1)),
        "f1": float(f1_score(test_labels, test_preds, pos_label=1)),
        "support": int((test_labels == 1).sum())
    },
    "confusion_matrix": {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    },
    "history": history
}

metrics_path = os.path.join(BASE_DIR, "reports", "metrics_indobert.json")
with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics_data, f, indent=4)

print(f"Metrik IndoBERT berhasil disimpan di: {metrics_path}")"""))

nb['cells'] = cells

with open('notebooks/03_indobert_finetuning.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Berhasil membuat notebooks/03_indobert_finetuning.ipynb")
