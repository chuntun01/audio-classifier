from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import librosa


@dataclass(frozen=True)
class AudioConfig:
    sr: int = 16000
    duration_sec: float = 4.0


def load_and_preprocess(audio_path: str, cfg: AudioConfig) -> np.ndarray:
    """
    Load audio -> mono -> resample -> normalize -> pad/crop to fixed length.
    Returns waveform float32 in [-1, 1], shape (N,)
    """
    y, _sr = librosa.load(audio_path, sr=cfg.sr, mono=True)

    if y.size == 0:
        raise ValueError("Empty audio after decoding.")

    # Peak normalize
    peak = float(np.max(np.abs(y))) + 1e-9
    y = (y / peak).astype(np.float32)

    # Fix length
    n_samples = int(cfg.sr * cfg.duration_sec)
    if y.shape[0] < n_samples:
        y = np.pad(y, (0, n_samples - y.shape[0]))
    else:
        y = y[:n_samples]

    return y
