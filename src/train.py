"""
train.py
--------
Ovoz buyruqlarini aniqlash (speech command recognition) modelini
o'qitish skripti.

Ishlatish:
    python -m src.train

Bosqichlar:
    1. data/speech_commands/ ichidan barcha .wav fayllarni topadi
    2. Har biridan MFCC asosidagi feature vektor chiqaradi
    3. Train/test qismlarga bo'ladi (stratified split)
    4. RandomForestClassifier modelini o'qitadi
    5. Aniqlik (accuracy), classification report va confusion matrix chop etadi
    6. Model, label encoder va scaler'ni models/ papkasiga saqlaydi
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .dataset import DEFAULT_DATA_DIR, list_samples, summarize
from .features import extract_features

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "voice_command_model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.png"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def build_dataset(data_dir: Path = DEFAULT_DATA_DIR):
    samples = list_samples(data_dir)
    print(f"Feature chiqarish boshlandi ({len(samples)} ta fayl)...")

    X, y = [], []
    t0 = time.time()
    for i, sample in enumerate(samples, 1):
        X.append(extract_features(sample.path))
        y.append(sample.label)
        if i % 100 == 0 or i == len(samples):
            print(f"  {i}/{len(samples)} fayl qayta ishlandi")

    print(f"Feature chiqarish tugadi ({time.time() - t0:.1f}s)")
    return np.stack(X), np.array(y)


def plot_confusion_matrix(y_true, y_pred, classes, out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cm = confusion_matrix(y_true, y_pred, labels=classes)
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_yticklabels(classes)
        ax.set_xlabel("Bashorat qilingan (predicted)")
        ax.set_ylabel("Haqiqiy (true)")
        ax.set_title("Confusion Matrix - Ovoz buyruqlarini aniqlash")
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Confusion matrix saqlandi: {out_path}")
    except ImportError:
        print("matplotlib o'rnatilmagan, confusion matrix rasmi chizilmadi "
              "(pip install matplotlib bilan o'rnatishingiz mumkin).")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    summarize()
    X, y = build_dataset()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nModel o'qitilmoqda (RandomForestClassifier)...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nTest aniqligi (accuracy): {acc * 100:.2f}%\n")
    print("Classification report:")
    print(classification_report(
        y_test, y_pred,
        target_names=label_encoder.classes_,
        zero_division=0,
    ))

    plot_confusion_matrix(
        y_test, y_pred,
        classes=list(range(len(label_encoder.classes_))),
        out_path=CONFUSION_MATRIX_PATH,
    )
    # Confusion matrixni o'qish osonroq bo'lishi uchun nom ustunlarini alohida saqlaymiz
    joblib.dump(list(label_encoder.classes_), MODELS_DIR / "class_names.joblib")

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    print(f"\nModel saqlandi: {MODEL_PATH}")
    print(f"Scaler saqlandi: {SCALER_PATH}")
    print(f"Label encoder saqlandi: {LABEL_ENCODER_PATH}")


if __name__ == "__main__":
    main()
