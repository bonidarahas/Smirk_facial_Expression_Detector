import os
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pydantic_settings import BaseSettings
from pydantic import ConfigDict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

EMOTION_COLORS = {
    "angry":    (0,   0,   255),
    "disgust":  (0,   140, 0),
    "fear":     (128, 0,   128),
    "happy":    (0,   255, 0),
    "neutral":  (200, 200, 200),
    "sad":      (255, 100, 0),
    "surprise": (0,   215, 255),
}


class Settings(BaseSettings):
    model_config = ConfigDict(env_file=".env")

    model_path: str = str(BASE_DIR / "model" / "weights" / "smirk_cnn.keras")
    face_cascade_path: str = str(
        BASE_DIR / "assets" / "haarcascade_frontalface_default.xml"
    )
    img_size: int = 48
    batch_size: int = 32
    max_batch_images: int = 100
    confidence_threshold: float = 0.4


settings = Settings()
