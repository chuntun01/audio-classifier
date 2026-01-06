from __future__ import annotations

from typing import Any, Dict

import numpy as np

from app.deps import ModelBundle
from src.audio_io import AudioConfig, load_and_preprocess
from src.features import FeatureConfig, extract_mfcc, stats_pool


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _labels(bundle: ModelBundle, pred_id: int) -> str:
    return bundle.labels.get(str(pred_id), str(pred_id))


def predict_from_file(
    audio_path: str,
    bundle: ModelBundle,
    model_type: str = "ml",
    return_features: bool = False,
) -> Dict[str, Any]:
    cfg = bundle.config

    audio_cfg = AudioConfig(sr=int(cfg["sr"]), duration_sec=float(cfg["duration_sec"]))
    feat_cfg = FeatureConfig(
        sr=int(cfg["sr"]),
        n_fft=int(cfg["n_fft"]),
        hop_length=int(cfg["hop_length"]),
        n_mfcc=int(cfg["n_mfcc"]),
        use_delta=bool(cfg.get("use_delta", True)),
        use_delta2=bool(cfg.get("use_delta2", True)),
    )

    y = load_and_preprocess(audio_path, audio_cfg)
    mfcc2d = extract_mfcc(y, feat_cfg)

    if model_type == "ml":
        if bundle.ml_model is None or bundle.ml_scaler is None:
            raise RuntimeError("ML model not loaded.")
        vec = stats_pool(mfcc2d)  # (2C,)
        x = bundle.ml_scaler.transform([vec])  # (1, 2C)

        model = bundle.ml_model
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(x)[0]
            pred_id = int(np.argmax(proba))
            conf = float(np.max(proba))
        elif hasattr(model, "decision_function"):
            score = float(model.decision_function(x)[0])
            # binary score -> probability
            p1 = _sigmoid(score)
            pred_id = 1 if p1 >= 0.5 else 0
            conf = p1 if pred_id == 1 else 1.0 - p1
        else:
            pred_id = int(model.predict(x)[0])
            conf = 0.5  # fallback if probability is unavailable

        out = {
            "label": _labels(bundle, pred_id),
            "confidence": conf,
        }

    elif model_type == "cnn":
        if bundle.cnn_model is None:
            raise RuntimeError("CNN model not loaded.")
        # CNN expects (B, C, T, 1) or (B, T, C, 1) depending on training.
        # Here we standardize to (B, C, T, 1). Ensure you train the same way.
        x = mfcc2d[np.newaxis, ..., np.newaxis]  # (1, C, T, 1)
        yhat = bundle.cnn_model.predict(x, verbose=0)

        # Binary (sigmoid) -> shape (1,1) or (1,)
        p1 = float(np.ravel(yhat)[0])
        pred_id = 1 if p1 >= 0.5 else 0
        conf = p1 if pred_id == 1 else 1.0 - p1

        out = {
            "label": _labels(bundle, pred_id),
            "confidence": conf,
        }

    else:
        raise ValueError("Invalid model_type. Use 'ml' or 'cnn'.")

    if return_features:
        out["details"] = {
            "mfcc_shape": list(mfcc2d.shape),
            "sr": int(cfg["sr"]),
            "duration_sec": float(cfg["duration_sec"]),
        }

    return out
