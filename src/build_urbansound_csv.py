from __future__ import annotations

import argparse
import os
import re
import pandas as pd

# UrbanSound8K standard mapping (classID -> class name)
CLASS_MAP = {
    0: "air_conditioner",
    1: "car_horn",
    2: "children_playing",
    3: "dog_bark",
    4: "drilling",
    5: "engine_idling",
    6: "gun_shot",
    7: "jackhammer",
    8: "siren",
    9: "street_music",
}

FOLD_RE = re.compile(r"fold(\d+)$")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_root", required=True, help="E.g. E:\\Datasets\\UrbanSound8K\\audio")
    ap.add_argument("--out_csv", required=True, help="Where to write CSV")
    args = ap.parse_args()

    rows = []
    audio_root = args.audio_root

    for fold_name in sorted(os.listdir(audio_root)):
        fold_path = os.path.join(audio_root, fold_name)
        if not os.path.isdir(fold_path):
            continue

        m = FOLD_RE.search(fold_name)
        if not m:
            continue
        fold = int(m.group(1))

        for fn in os.listdir(fold_path):
            if not fn.lower().endswith(".wav"):
                continue

            # Expected filename: fsID-classID-occurrenceID-sliceID.wav
            parts = fn.split("-")
            if len(parts) < 4:
                continue

            try:
                class_id = int(parts[1])
            except ValueError:
                continue

            class_name = CLASS_MAP.get(class_id, f"class_{class_id}")
            rel_path = f"{fold_name}/{fn}"

            rows.append(
                {
                    "slice_file_name": fn,
                    "fold": fold,
                    "classID": class_id,
                    "class": class_name,
                    "relative_path": rel_path,
                }
            )

    if not rows:
        raise RuntimeError("No wav files found / filename pattern not matching.")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False, encoding="utf-8")
    print("Wrote:", args.out_csv)
    print("Rows:", len(df))
    print(df.head(5).to_string(index=False))

if __name__ == "__main__":
    main()
