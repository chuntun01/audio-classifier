from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Set


@dataclass(frozen=True)
class Settings:
    APP_NAME: str = os.getenv("APP_NAME", "Audio Classifier API")
    VERSION: str = os.getenv("VERSION", "1.0.0")

    # default inference model type
    DEFAULT_MODEL_TYPE: str = os.getenv("DEFAULT_MODEL_TYPE", "ml").lower().strip()

    # upload limits
    MAX_UPLOAD_MB: int = int(os.getenv("MAX_UPLOAD_MB", "10"))

    # allowed file extensions (keep minimal & reliable)
    ALLOWED_EXTS: Set[str] = field(
        default_factory=lambda: {"wav", "flac", "ogg", "mp3"}
    )

    # where model artifacts live
    MODEL_DIR: str = os.getenv("MODEL_DIR", "models")
