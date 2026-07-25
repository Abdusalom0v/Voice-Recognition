"""
features.py
-----------
Audio fayllardan (.wav) klassifikatsiya uchun mos raqamli belgilar
(feature) chiqarib olish.

Har bir audio uchun MFCC (Mel-Frequency Cepstral Coefficients) hisoblanadi,
so'ngra vaqt o'qi bo'yicha o'rtacha (mean) va standart og'ish (std) olinib,
uzunligi doim bir xil bo'lgan feature vektor hosil qilinadi. Bu yondashuv
kichik hajmdagi datasetlar (bizdagi ~500 ta namuna) uchun klassik
Random Forest / SVM kabi modellarga juda mos keladi.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import librosa
import numpy as np

from .dataset import SAMPLE_RATE

N_MFCC = 40
FIXED_DURATION = 1.0  # sekund (datasetdagi fayllar ~1s)


def load_audio(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Wav faylni yuklaydi, kerak bo'lsa belgilangan uzunlikka moslab
    (padding / kesish) qaytaradi."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    target_len = int(sr * FIXED_DURATION)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
    return y.astype(np.float32)


def extract_features(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Bitta audio fayl uchun feature vektorini qaytaradi.

    Feature vektor tarkibi:
      - MFCC (40 koeffitsient) bo'yicha mean va std  -> 80 qiymat
      - Spektral markaz (spectral centroid) mean/std  -> 2 qiymat
      - Zero-crossing rate mean/std                   -> 2 qiymat
    Jami: 84 o'lchamli vektor.
    """
    y = load_audio(path, sr=sr)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    mfcc_mean = mfcc.mean(axis=1)
    mfcc_std = mfcc.std(axis=1)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]

    feature_vector = np.concatenate(
        [
            mfcc_mean,
            mfcc_std,
            [centroid.mean(), centroid.std()],
            [zcr.mean(), zcr.std()],
        ]
    ).astype(np.float32)

    return feature_vector


def feature_dim() -> int:
    """extract_features() natijasining o'lchamini qaytaradi (test/predict uchun)."""
    return N_MFCC * 2 + 2 + 2
