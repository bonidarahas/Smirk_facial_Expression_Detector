import io
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

MOCK_PRED = {
    "emotion": "happy",
    "confidence": 0.92,
    "probabilities": {
        "angry": 0.01, "disgust": 0.01, "fear": 0.01,
        "happy": 0.92, "neutral": 0.02, "sad": 0.01, "surprise": 0.02,
    },
}

MOCK_BBOXES = [(50, 50, 100, 100)]


def make_jpeg_bytes() -> bytes:
    """Generate a minimal valid JPEG in memory."""
    import cv2
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[50:150, 50:150] = (150, 120, 100)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


@pytest.fixture
def jpeg_bytes():
    return make_jpeg_bytes()


def test_health():
    with patch("app.core.model.get_model"):
        resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"


def test_predict_image_no_faces(jpeg_bytes):
    with (
        patch("app.api.routes.detect_faces", return_value=[]),
        patch("app.api.routes.predict_single", return_value=MOCK_PRED),
    ):
        resp = client.post(
            "/api/v1/predict/image",
            files={"file": ("test.jpg", io.BytesIO(jpeg_bytes), "image/jpeg")},
        )
    assert resp.status_code == 200
    assert resp.json()["num_faces"] == 0


def test_predict_image_with_face(jpeg_bytes):
    with (
        patch("app.api.routes.detect_faces", return_value=MOCK_BBOXES),
        patch("app.api.routes.predict_single", return_value=MOCK_PRED),
    ):
        resp = client.post(
            "/api/v1/predict/image",
            files={"file": ("test.jpg", io.BytesIO(jpeg_bytes), "image/jpeg")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["num_faces"] == 1
    assert body["predictions"][0]["emotion"] == "happy"
    assert body["predictions"][0]["confidence"] == 0.92


def test_predict_image_bad_type():
    resp = client.post(
        "/api/v1/predict/image",
        files={"file": ("x.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert resp.status_code == 415


def test_predict_batch_too_many():
    files = [
        ("files", (f"{i}.jpg", io.BytesIO(make_jpeg_bytes()), "image/jpeg"))
        for i in range(101)
    ]
    resp = client.post("/api/v1/predict/batch", files=files)
    assert resp.status_code == 400
