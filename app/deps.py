from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import joblib

from app.settings import Settings


@dataclass
class ModelBundle:
    config: Dict[str, Any]
    labels: Dict[str, str]

    # ML artifacts
    ml_model: Optional[Any] = None
    ml_scaler: Optional[Any] = None

    # CNN artifacts
    cnn_model: Optional[Any] = None

    def is_loaded(self, model_type: str) -> bool:
        if model_type == "ml":
            return self.ml_model is not None and self.ml_scaler is not None
        if model_type == "cnn":
            return self.cnn_model is not None
        return False

    def is_any_loaded(self) -> bool:
        return self.is_loaded("ml") or self.is_loaded("cnn")

    def loaded_model_types(self) -> List[str]:
        out: List[str] = []
        if self.is_loaded("ml"):
            out.append("ml")
        if self.is_loaded("cnn"):
            out.append("cnn")
        return out



_bundle: Optional[ModelBundle] = None


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_joblib_load(path: str) -> Optional[Any]:
    """
    Safe load: return None if file missing/corrupt/incompatible.
    This prevents the whole API from crashing at import/startup.
    """
    try:
        return joblib.load(path)
    except Exception:
        return None


def get_bundle(settings: Settings) -> ModelBundle:
    """
    Load config + labels + optional model artifacts once.
    If artifacts are missing/corrupt, keep them as None; /predict will return 503.
    """
    global _bundle
    if _bundle is not None:
        return _bundle

    model_dir = settings.MODEL_DIR

    # ---- config.json
    config_path = os.path.join(model_dir, "config.json")
    if os.path.exists(config_path):
        config = _read_json(config_path)
    else:
        # sane defaults
        config = {
            "sr": 16000,
            "duration_sec": 4.0,
            "n_fft": 400,
            "hop_length": 160,
            "n_mfcc": 40,
            "use_delta": True,
            "use_delta2": True,
        }

    # ---- labels.json
    labels_path = os.path.join(model_dir, "labels.json")
    if os.path.exists(labels_path):
        labels = _read_json(labels_path)
    else:
        labels = {"0": "class_0", "1": "class_1"}

    bundle = ModelBundle(config=config, labels=labels)

    # ---- ML artifacts
    ml_model_path = os.path.join(model_dir, "ml", "model.joblib")
    ml_scaler_path = os.path.join(model_dir, "ml", "scaler.joblib")

    if os.path.exists(ml_model_path) and os.path.exists(ml_scaler_path):
        bundle.ml_model = _safe_joblib_load(ml_model_path)
        bundle.ml_scaler = _safe_joblib_load(ml_scaler_path)

    # ---- CNN artifacts (optional)
    cnn_model_path = os.path.join(model_dir, "cnn", "model.keras")
    if os.path.exists(cnn_model_path):
        try:
            import tensorflow as tf  # type: ignore # optional dependency
            bundle.cnn_model = tf.keras.models.load_model(cnn_model_path)
        except Exception:
            bundle.cnn_model = None

    _bundle = bundle
    return bundle
