"""
dataset.py
----------
Ovoz buyruqlari (speech commands) datasetini diskdan o'qish uchun
yordamchi funksiyalar.

Dataset tuzilishi (Google Speech Commands formatiga o'xshash):

    data/speech_commands/
        yes/0000.wav
        yes/0001.wav
        ...
        no/0000.wav
        ...

Har bir pastki papka (masalan "yes", "no", "up", ...) bitta klassni
(buyruqni) bildiradi, ichidagi .wav fayllar esa o'sha buyruqning
turli namunalaridir.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "speech_commands"
SAMPLE_RATE = 16_000  # datasetdagi barcha fayllar shu chastotada (16 kHz, mono)


@dataclass
class Sample:
    path: Path
    label: str


def discover_classes(data_dir: Path = DEFAULT_DATA_DIR) -> List[str]:
    """data_dir ichidagi pastki papkalarni (klasslarni) alifbo tartibida qaytaradi."""
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset papkasi topilmadi: {data_dir}\n"
            f"Iltimos, 'data/speech_commands/<label>/*.wav' tuzilishida "
            f"ma'lumotlar joylashganiga ishonch hosil qiling."
        )
    classes = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    if not classes:
        raise RuntimeError(f"{data_dir} ichida hech qanday klass papkasi topilmadi.")
    return classes


def list_samples(data_dir: Path = DEFAULT_DATA_DIR) -> List[Sample]:
    """Barcha .wav fayllarni (label bilan birga) ro'yxat qilib qaytaradi."""
    samples: List[Sample] = []
    for label in discover_classes(data_dir):
        label_dir = data_dir / label
        for wav_path in sorted(label_dir.glob("*.wav")):
            samples.append(Sample(path=wav_path, label=label))
    if not samples:
        raise RuntimeError(f"{data_dir} ichida .wav fayllar topilmadi.")
    return samples


def summarize(data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Dataset haqida qisqacha statistika chop etadi (nechta klass, nechta fayl)."""
    samples = list_samples(data_dir)
    classes = discover_classes(data_dir)
    print(f"Klasslar soni: {len(classes)} -> {classes}")
    print(f"Jami audio fayllar: {len(samples)}")
    for label in classes:
        count = sum(1 for s in samples if s.label == label)
        print(f"  {label:10s}: {count} ta fayl")
