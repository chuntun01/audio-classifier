from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import librosa


@dataclass(frozen=True)
class FeatureConfig:
    sr: int = 16000
    n_fft: int = 400
    hop_length: int = 160
    n_mfcc: int = 40
    use_delta: bool = True
    use_delta2: bool = True


def extract_mfcc(y: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """
    Return MFCC features as (C, T)
    Optionally stack delta and delta-delta: (C', T) where C' = n_mfcc * (1/2/3)
    """
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=cfg.sr,
        n_mfcc=cfg.n_mfcc,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
    )

    feats = [mfcc]
    if cfg.use_delta:
        feats.append(librosa.feature.delta(mfcc))
    if cfg.use_delta2:
        feats.append(librosa.feature.delta(mfcc, order=2))

    return np.vstack(feats).astype(np.float32)


def stats_pool(feat_2d: np.ndarray) -> np.ndarray:
    """
    Convert (C, T) -> vector (2C,) via mean/std pooling over time.
    """
    mu = feat_2d.mean(axis=1)
    sd = feat_2d.std(axis=1)
    return np.concatenate([mu, sd], axis=0).astype(np.float32)
