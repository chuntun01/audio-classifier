from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from src.audio_io import AudioConfig, load_and_preprocess
from src.features import FeatureConfig, extract_mfcc, stats_pool


@dataclass
class SplitConfig:
    train_folds: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
    val_folds: Tuple[int, ...] = (9,)
    test_folds: Tuple[int, ...] = (10,)


def _read_config(model_dir: str) -> dict:
    path = os.path.join(model_dir, "config.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "sr": 16000,
        "duration_sec": 4.0,
        "n_fft": 400,
        "hop_length": 160,
        "n_mfcc": 40,
        "use_delta": True,
        "use_delta2": True,
    }


def _save_labels(model_dir: str, label0: str, label1: str) -> None:
    os.makedirs(model_dir, exist_ok=True)
    labels_path = os.path.join(model_dir, "labels.json")
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump({"0": label0, "1": label1}, f, ensure_ascii=False, indent=2)


def _make_dataset(
    df: pd.DataFrame,
    audio_root: str,
    classes: Tuple[str, str],
    folds: Tuple[int, ...],
    audio_cfg: AudioConfig,
    feat_cfg: FeatureConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    c0, c1 = classes
    subset = df[df["class"].isin([c0, c1]) & df["fold"].isin(folds)].copy()

    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    for _, row in subset.iterrows():
        rel_path = row["relative_path"]
        audio_path = os.path.join(audio_root, rel_path)

        y = load_and_preprocess(audio_path, audio_cfg)
        mfcc2d = extract_mfcc(y, feat_cfg)
        vec = stats_pool(mfcc2d)  # (2C,)

        label = row["class"]
        target = 0 if label == c0 else 1

        X_list.append(vec)
        y_list.append(target)

    if not X_list:
        raise RuntimeError("No samples found. Check paths/classes/folds.")

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_csv", required=True, help="Path to UrbanSound8K.csv")
    parser.add_argument("--audio_root", required=True, help="Root folder containing audio (UrbanSound8K root)")
    parser.add_argument("--class0", required=True, help="First class label (mapped to 0)")
    parser.add_argument("--class1", required=True, help="Second class label (mapped to 1)")
    parser.add_argument("--model_dir", default="models", help="Where to write artifacts")
    args = parser.parse_args()

    df = pd.read_csv(args.metadata_csv)

    # Build relative path if not present
    # Many UrbanSound8K setups have: foldX/<file.wav>
    if "relative_path" not in df.columns:
        df["relative_path"] = df.apply(lambda r: f"fold{int(r['fold'])}/{r['slice_file_name']}", axis=1)

    cfg = _read_config(args.model_dir)
    audio_cfg = AudioConfig(sr=int(cfg["sr"]), duration_sec=float(cfg["duration_sec"]))
    feat_cfg = FeatureConfig(
        sr=int(cfg["sr"]),
        n_fft=int(cfg["n_fft"]),
        hop_length=int(cfg["hop_length"]),
        n_mfcc=int(cfg["n_mfcc"]),
        use_delta=bool(cfg.get("use_delta", True)),
        use_delta2=bool(cfg.get("use_delta2", True)),
    )

    splits = SplitConfig()
    classes = (args.class0, args.class1)

    print("Building train set...")
    X_train, y_train = _make_dataset(df, args.audio_root, classes, splits.train_folds, audio_cfg, feat_cfg)

    print("Building test set...")
    X_test, y_test = _make_dataset(df, args.audio_root, classes, splits.test_folds, audio_cfg, feat_cfg)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_train_s, y_train)

    preds = clf.predict(X_test_s)

    print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    print("\nClassification report:\n", classification_report(y_test, preds, digits=4))

    # Export artifacts
    ml_dir = os.path.join(args.model_dir, "ml")
    os.makedirs(ml_dir, exist_ok=True)

    joblib.dump(clf, os.path.join(ml_dir, "model.joblib"))
    joblib.dump(scaler, os.path.join(ml_dir, "scaler.joblib"))

    _save_labels(args.model_dir, args.class0, args.class1)

    print(f"\nSaved artifacts to: {ml_dir}")
    print("Saved labels.json to:", os.path.join(args.model_dir, "labels.json"))


if __name__ == "__main__":
    main()
