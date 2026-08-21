"""Alternativa A (Construir): TF-IDF + red densa entrenada desde cero.

Arquitectura acordada en CONTEXT.md:
- Representacion: TF-IDF, max_features=3000, fit solo sobre train.
- Red: Dense(128, relu) -> Dense(64, relu) -> Dropout(0.3) -> Dense(5, softmax).
"""

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

RANDOM_STATE = 42
MAX_FEATURES = 3000
EPOCHS = 30
BATCH_SIZE = 16

SPLITS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "splits"
RESULTS_PATH = Path(__file__).resolve().parent.parent / "outputs" / "resultados_alt_a.json"

tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def build_model(input_dim: int, n_classes: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(n_classes, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    train = pd.read_csv(SPLITS_DIR / "train.csv")
    val = pd.read_csv(SPLITS_DIR / "val.csv")
    test = pd.read_csv(SPLITS_DIR / "test.csv")

    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES)
    X_train = vectorizer.fit_transform(train["texto_incidente"]).toarray()
    X_val = vectorizer.transform(val["texto_incidente"]).toarray()
    X_test = vectorizer.transform(test["texto_incidente"]).toarray()

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train["categoria"])
    y_val = label_encoder.transform(val["categoria"])
    y_test = label_encoder.transform(test["categoria"])

    print(f"Vocabulario TF-IDF real: {len(vectorizer.vocabulary_)} terminos (limite {MAX_FEATURES})")
    print(f"Dispositivos fisicos TensorFlow: {tf.config.list_physical_devices()}")

    model = build_model(input_dim=X_train.shape[1], n_classes=len(label_encoder.classes_))
    model.summary()

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )

    start = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=2,
    )
    elapsed = time.perf_counter() - start
    epochs_run = len(history.history["loss"])

    val_pred = np.argmax(model.predict(X_val), axis=1)
    test_pred = np.argmax(model.predict(X_test), axis=1)

    results = {
        "representacion": f"TF-IDF, max_features={MAX_FEATURES}, vocabulario_real={len(vectorizer.vocabulary_)}",
        "arquitectura": "Dense(128, relu) -> Dense(64, relu) -> Dropout(0.3) -> Dense(5, softmax)",
        "epochs_configurados": EPOCHS,
        "epochs_ejecutados": epochs_run,
        "batch_size": BATCH_SIZE,
        "early_stopping": "monitor=val_loss, patience=3, restore_best_weights=True",
        "procesador": platform.processor(),
        "dispositivos_tf": [str(d) for d in tf.config.list_physical_devices()],
        "tiempo_entrenamiento_segundos": elapsed,
        "val_accuracy": accuracy_score(y_val, val_pred),
        "val_f1_macro": f1_score(y_val, val_pred, average="macro"),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "test_f1_macro": f1_score(y_test, test_pred, average="macro"),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n=== RESULTADOS ALTERNATIVA A ===")
    for k, v in results.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
