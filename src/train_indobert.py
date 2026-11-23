"""
Modul Pelatihan & Fine-Tuning IndoBERT
Deteksi Berita Hoaks Berbahasa Indonesia Menggunakan Transformer
Kelompok 9 - Universitas Syiah Kuala (2026)
Sesuai Bab 2.4, Bab 3.6.2, dan Bab 3.7 Laporan Penelitian.
"""

import os
import json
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


class IndonesianNewsDataset(Dataset):
    """Custom PyTorch Dataset untuk tokenisasi teks berita."""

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
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def compute_metrics(y_true, y_pred):
    """Menghitung metrik klasifikasi evaluasi (Bab 2.5 & 3.7)."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    macro_prec = precision_score(y_true, y_pred, average="macro")
    macro_rec = recall_score(y_true, y_pred, average="macro")

    f1_0 = f1_score(y_true, y_pred, pos_label=0)
    rec_0 = recall_score(y_true, y_pred, pos_label=0)
    prec_0 = precision_score(y_true, y_pred, pos_label=0)

    f1_1 = f1_score(y_true, y_pred, pos_label=1)
    rec_1 = recall_score(y_true, y_pred, pos_label=1)
    prec_1 = precision_score(y_true, y_pred, pos_label=1)

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "class_valid": {
            "precision": float(prec_0),
            "recall": float(rec_0),
            "f1": float(f1_0),
            "support": int((np.array(y_true) == 0).sum()),
        },
        "class_hoax": {
            "precision": float(prec_1),
            "recall": float(rec_1),
            "f1": float(f1_1),
            "support": int((np.array(y_true) == 1).sum()),
        },
    }


def evaluate(model, dataloader, device):
    """Evaluasi model pada dataloader (validasi atau pengujian)."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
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
    metrics = compute_metrics(all_labels, all_preds)
    metrics["loss"] = float(avg_loss)
    return metrics, np.array(all_preds), np.array(all_probs), np.array(all_labels)


def train_indobert(
    model_name: str = "indobenchmark/indobert-base-p1",
    data_dir: str = "data",
    output_dir: str = "models/best_indobert",
    reports_dir: str = "reports",
    max_length: int = 128,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    lr: float = 2e-5,
    epochs: int = 2,
    sample_train_limit: int = 6000,
):
    """
    Fine-tuning IndoBERT sesuai konfigurasi Bab 3.6.2.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(reports_dir, "figures"), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Perangkat komputasi: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1. Muat dataset
    print("Memuat dataset dari:", data_dir)
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(data_dir, "val.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))

    train_df["text"] = train_df["text"].fillna("")
    val_df["text"] = val_df["text"].fillna("")
    test_df["text"] = test_df["text"].fillna("")

    # Jika sample_train_limit diset, gunakan subset terstratifikasi untuk efisiensi pelatihan
    if sample_train_limit and len(train_df) > sample_train_limit:
        from sklearn.model_selection import train_test_split
        train_df, _ = train_test_split(
            train_df,
            train_size=sample_train_limit,
            random_state=42,
            stratify=train_df["label"],
        )
        print(f"Menggunakan sampel terstratifikasi {len(train_df):,} data latih untuk pelatihan optimal.")

    print(f"Jumlah sampel - Train: {len(train_df):,}, Val: {len(val_df):,}, Test: {len(test_df):,}")

    # 2. Inisialisasi Tokenizer & Model
    print(f"Menginisialisasi Tokenizer dan Model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)

    # Aktifkan gradient checkpointing untuk efisiensi VRAM 4GB
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # 3. Buat DataLoader
    train_dataset = IndonesianNewsDataset(train_df["text"], train_df["label"], tokenizer, max_length)
    val_dataset = IndonesianNewsDataset(val_df["text"], val_df["label"], tokenizer, max_length)
    test_dataset = IndonesianNewsDataset(test_df["text"], test_df["label"], tokenizer, max_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size * 2, shuffle=False)

    # 4. Optimizer & Scheduler
    total_steps = (len(train_loader) // grad_accum_steps) * epochs
    warmup_steps = int(total_steps * 0.1)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    print("\n" + "=" * 55)
    print(f"MULAI FINE-TUNING INDOBERT ({epochs} Epochs)")
    print(f"Effective Batch Size: {batch_size * grad_accum_steps} | Learning Rate: {lr}")
    print(f"Total Steps: {total_steps} | Warmup Steps: {warmup_steps}")
    print("=" * 55)

    history = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "val_acc": []}
    best_val_macro_f1 = -1.0

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss / grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += loss.item() * grad_accum_steps

            if step % grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            if step % 250 == 0 or step == len(train_loader):
                print(f"Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)} | Train Loss: {loss.item() * grad_accum_steps:.4f}")

        train_loss = running_loss / len(train_loader)

        # Evaluasi Validasi per Epoch (Bab 3.6.2)
        val_metrics, _, _, _ = evaluate(model, val_loader, device)
        val_loss = val_metrics["loss"]
        val_f1 = val_metrics["macro_f1"]
        val_acc = val_metrics["accuracy"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_f1)
        history["val_acc"].append(val_acc)

        print(f"\n[HASIL EPOCH {epoch}]")
        print(f" Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Akurasi: {val_acc*100:.2f}% | Val Macro-F1: {val_f1:.4f}")

        # Simpan checkpoint terbaik berdasarkan Macro-F1 validasi
        if val_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_f1
            print(f" -> Checkpoint Baru Terbaik! (Val Macro-F1: {val_f1:.4f}). Menyimpan model ke {output_dir}...")
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

    print("\n" + "=" * 55)
    print("PELATIHAN SELESAI! EVALUASI AKHIR PADA TEST SET MENGGUNAKAN CHECKPOINT TERBAIK")
    print("=" * 55)

    # 5. Muat checkpoint terbaik untuk evaluasi akhir pada Test Set (Bab 3.7)
    best_model = AutoModelForSequenceClassification.from_pretrained(output_dir)
    best_model.to(device)

    test_metrics, test_preds, test_probs, test_labels = evaluate(best_model, test_loader, device)

    cm = confusion_matrix(test_labels, test_preds)
    tn, fp, fn, tp = cm.ravel()
    test_metrics["confusion_matrix"] = {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

    print(f"Akurasi Test Set : {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)")
    print(f"Macro Precision  : {test_metrics['macro_precision']:.4f}")
    print(f"Macro Recall     : {test_metrics['macro_recall']:.4f}")
    print(f"Macro-F1         : {test_metrics['macro_f1']:.4f}")
    print("\nLaporan Klasifikasi Rinci:")
    print(classification_report(test_labels, test_preds, target_names=["Valid (0)", "Hoaks (1)"], digits=4))
    print(f"Confusion Matrix -> TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")

    # 6. Simpan hasil dan kurva pelatihan
    # Plot kurva loss
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, epochs + 1)
    axes[0].plot(epochs_range, history["train_loss"], "o-", label="Train Loss", color="#e74c3c")
    axes[0].plot(epochs_range, history["val_loss"], "s--", label="Val Loss", color="#3498db")
    axes[0].set_title("Kurva Loss Pelatihan & Validasi IndoBERT")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs_range, history["val_macro_f1"], "d-", label="Val Macro-F1", color="#2ecc71")
    axes[1].plot(epochs_range, history["val_acc"], "^--", label="Val Akurasi", color="#9b59b6")
    axes[1].set_title("Kurva Metrik Validasi per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Skor")
    axes[1].legend()

    plt.tight_layout()
    loss_fig_path = os.path.join(reports_dir, "figures", "03_training_curves_indobert.png")
    plt.savefig(loss_fig_path, dpi=300)
    plt.close()

    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        cbar=False,
        xticklabels=["Prediksi Valid", "Prediksi Hoaks"],
        yticklabels=["Aktual Valid", "Aktual Hoaks"],
        annot_kws={"size": 14, "weight": "bold"},
    )
    plt.title("Confusion Matrix - Fine-Tuned IndoBERT", fontsize=12, pad=12)
    plt.tight_layout()
    cm_fig_path = os.path.join(reports_dir, "figures", "03_cm_indobert.png")
    plt.savefig(cm_fig_path, dpi=300)
    plt.close()

    # Simpan metrik ke JSON
    test_metrics["model_name"] = "IndoBERT Fine-Tuned (indobenchmark/indobert-base-p1)"
    test_metrics["history"] = history
    test_metrics["best_val_macro_f1"] = float(best_val_macro_f1)
    metrics_path = os.path.join(reports_dir, "metrics_indobert.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=4)

    print(f"Hasil metrik IndoBERT disimpan di: {metrics_path}")
    print(f"Visualisasi disimpan di {loss_fig_path} dan {cm_fig_path}")

    return test_metrics


if __name__ == "__main__":
    train_indobert()
