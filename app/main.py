from __future__ import annotations

import time
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from starlette.status import (
    HTTP_400_BAD_REQUEST,
    HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    HTTP_503_SERVICE_UNAVAILABLE,
)

from app.deps import get_bundle
from app.schemas import HealthResponse, PredictResponse
from app.settings import Settings
from src.inference import predict_from_file
from src.utils import get_file_ext, save_upload_to_tempfile, safe_unlink

settings = Settings()
app = FastAPI(title=settings.APP_NAME, version=settings.VERSION)

bundle = None


@app.on_event("startup")
def _startup() -> None:
    global bundle
    bundle = get_bundle(settings)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    model_loaded = bool(bundle) and bundle.is_any_loaded()
    loaded_types = bundle.loaded_model_types() if bundle else []

    return HealthResponse(
        status="ok",
        version=settings.VERSION,
        default_model_type=settings.DEFAULT_MODEL_TYPE,
        model_loaded=model_loaded,
        loaded_model_types=loaded_types,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...),
    model_type: Optional[str] = Form(None),
    return_features: bool = Form(False),
) -> PredictResponse:
    """
    Upload audio + options -> preprocess -> MFCC -> predict -> JSON response
    """
    if bundle is None:
        raise HTTPException(
            status_code=HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service not ready: model bundle not initialized yet.",
        )

    chosen_model = (model_type or settings.DEFAULT_MODEL_TYPE).lower().strip()

    if chosen_model not in ("ml", "cnn"):
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail="Invalid model_type. Allowed: ml, cnn.",
        )

    if not bundle.is_loaded(chosen_model):
        raise HTTPException(
            status_code=HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Model not loaded for model_type='{chosen_model}'. "
                "Train/export artifacts into /models first."
            ),
        )

    ext = get_file_ext(file.filename or "")
    if ext and ext not in settings.ALLOWED_EXTS:
        raise HTTPException(
            status_code=HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file extension '{ext}'. Allowed: "
                f"{sorted(list(settings.ALLOWED_EXTS))}"
            ),
        )

    raw = await file.read()
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024

    if len(raw) == 0:
        raise HTTPException(status_code=HTTP_400_BAD_REQUEST, detail="Empty file.")

    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail=f"File too large. Limit is {settings.MAX_UPLOAD_MB}MB.",
        )

    start = time.perf_counter()
    tmp_path: Optional[str] = None

    try:
        tmp_path = save_upload_to_tempfile(raw, suffix=f".{ext}" if ext else "")

        result = predict_from_file(
            audio_path=tmp_path,
            bundle=bundle,
            model_type=chosen_model,
            return_features=return_features,
        )

        elapsed_ms = int((time.perf_counter() - start) * 1000)

        return PredictResponse(
            label=result["label"],
            confidence=float(result["confidence"]),
            model_type=chosen_model,
            processing_ms=elapsed_ms,
            details=result.get("details"),
        )

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail=f"Failed to process audio: {type(e).__name__}",
        ) from e

    finally:
        if tmp_path:
            safe_unlink(tmp_path)
            
from fastapi.responses import HTMLResponse
from pathlib import Path

@app.get("/", include_in_schema=False)
def ui() -> HTMLResponse:
    html_path = Path(__file__).resolve().parent.parent / "static" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))



@app.exception_handler(HTTPException)
def http_exception_handler(_, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})
