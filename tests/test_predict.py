import io
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def _make_wav_bytes(sr=16000, sec=1.0):
    y = np.zeros(int(sr * sec), dtype=np.float32)
    bio = io.BytesIO()
    sf.write(bio, y, sr, format="WAV")
    return bio.getvalue()

def test_predict_returns_503_when_no_model():
    wav_bytes = _make_wav_bytes()
    files = {"file": ("test.wav", wav_bytes, "audio/wav")}
    r = client.post("/predict", files=files, data={"model_type": "ml"})
    # If you haven't exported model artifacts yet, this is expected.
    assert r.status_code in (503, 400)
