"""
predict.py
----------
O'qitilgan modeldan foydalanib, berilgan bitta .wav fayl qaysi
ovoz buyrug'i (masalan "yes", "stop", "go" ...) ekanligini bashorat qiladi.

Ishlatish:
    python -m src.predict path/to/audio.wav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

from .features import extract_features
from .train import LABEL_ENCODER_PATH, MODEL_PATH, SCALER_PATH


def load_artifacts():
    missing = [p for p in (MODEL_PATH, SCALER_PATH, LABEL_ENCODER_PATH) if not p.exists()]
    if missing:
        missing_str = "\n  ".join(str(p) for p in missing)
        raise FileNotFoundError(
            "Model fayllari topilmadi:\n  " + missing_str +
            "\n\nAvval modelni o'qiting: python -m src.train"
        )
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    return model, scaler, label_encoder


def predict_file(wav_path: Path) -> tuple[str, float]:
    model, scaler, label_encoder = load_artifacts()

    features = extract_features(wav_path).reshape(1, -1)
    features_scaled = scaler.transform(features)

    probs = model.predict_proba(features_scaled)[0]
    pred_idx = int(np.argmax(probs))
    label = label_encoder.inverse_transform([pred_idx])[0]
    confidence = float(probs[pred_idx])
    return label, confidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Ovoz buyrug'ini aniqlash (.wav fayl orqali)")
    parser.add_argument("wav_path", type=str, help="Bashorat qilinadigan .wav fayl yo'li")
    args = parser.parse_args()

    wav_path = Path(args.wav_path)
    if not wav_path.exists():
        print(f"Xato: fayl topilmadi -> {wav_path}", file=sys.stderr)
        sys.exit(1)

    label, confidence = predict_file(wav_path)
    print(f"Fayl: {wav_path}")
    print(f"Bashorat qilingan buyruq: '{label}' (ishonch: {confidence * 100:.1f}%)")


if __name__ == "__main__":
    main()
