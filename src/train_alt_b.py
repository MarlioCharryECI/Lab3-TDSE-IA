"""Alternativa B (Ajustar): fine-tuning completo de BETO.

Modelo base: dccuchile/bert-base-spanish-wwm-cased (BETO).
Metodo de ajuste: fine-tuning completo (se actualizan todos los pesos del
modelo preentrenado, incluida la capa de clasificacion agregada encima),
no se congela ninguna capa.
"""

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

RANDOM_STATE = 42
MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"
MAX_LENGTH = 64
EPOCHS = 4
BATCH_SIZE = 16
LEARNING_RATE = 2e-5

SPLITS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "splits"
RESULTS_PATH = Path(__file__).resolve().parent.parent / "outputs" / "resultados_alt_b.json"
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "beto_checkpoints"

set_seed(RANDOM_STATE)


class IncidentesDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }


def main() -> None:
    train = pd.read_csv(SPLITS_DIR / "train.csv")
    val = pd.read_csv(SPLITS_DIR / "val.csv")
    test = pd.read_csv(SPLITS_DIR / "test.csv")

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train["categoria"])
    y_val = label_encoder.transform(val["categoria"])
    y_test = label_encoder.transform(test["categoria"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    gpu_mem_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else None
    )
    print(f"Dispositivo: {device} | GPU: {gpu_name} | VRAM: {gpu_mem_gb} GB")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(texts):
        return tokenizer(
            list(texts), padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
        )

    train_enc = tokenize(train["texto_incidente"])
    val_enc = tokenize(val["texto_incidente"])
    test_enc = tokenize(test["texto_incidente"])

    train_ds = IncidentesDataset(train_enc, y_train)
    val_ds = IncidentesDataset(val_enc, y_val)
    test_ds = IncidentesDataset(test_enc, y_test)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(label_encoder.classes_)
    ).to(device)

    use_fp16 = device == "cuda"
    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=32,
        learning_rate=LEARNING_RATE,
        eval_strategy="epoch",
        save_strategy="no",
        logging_strategy="epoch",
        fp16=use_fp16,
        seed=RANDOM_STATE,
        report_to=[],
        disable_tqdm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    start = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - start

    val_metrics = trainer.evaluate(val_ds)
    test_metrics = trainer.evaluate(test_ds)

    results = {
        "modelo_base": MODEL_NAME,
        "metodo_ajuste": "fine-tuning completo (todas las capas entrenables), cabeza de clasificacion nueva de 5 clases",
        "max_length_tokens": MAX_LENGTH,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "dispositivo": device,
        "gpu_nombre": gpu_name,
        "gpu_vram_gb": gpu_mem_gb,
        "fp16": use_fp16,
        "torch_version": torch.__version__,
        "tiempo_entrenamiento_segundos": elapsed,
        "val_accuracy": val_metrics["eval_accuracy"],
        "val_f1_macro": val_metrics["eval_f1_macro"],
        "test_accuracy": test_metrics["eval_accuracy"],
        "test_f1_macro": test_metrics["eval_f1_macro"],
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n=== RESULTADOS ALTERNATIVA B ===")
    for k, v in results.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
