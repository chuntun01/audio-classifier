from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    default_model_type: str
    model_loaded: bool
    loaded_model_types: List[str] = Field(default_factory=list)


class PredictResponse(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    model_type: str
    processing_ms: int = Field(ge=0)
    details: Optional[Dict[str, Any]] = None
