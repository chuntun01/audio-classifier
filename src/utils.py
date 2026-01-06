from __future__ import annotations

import os
import tempfile


def get_file_ext(filename: str) -> str:
    filename = (filename or "").strip()
    if "." not in filename:
        return ""
    return filename.rsplit(".", 1)[-1].lower().strip()


def save_upload_to_tempfile(content: bytes, suffix: str = "") -> str:
    fd, path = tempfile.mkstemp(prefix="upload_", suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(content)
    return path


def safe_unlink(path: str) -> None:
    try:
        os.remove(path)
    except Exception:
        pass
