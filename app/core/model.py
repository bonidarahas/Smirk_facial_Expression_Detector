import numpy as np
from pathlib import Path
from functools import lru_cache

from app.core.config import settings, EMOTION_LABELS


def _load_model():
    """Lazy-load the Keras model once and cache it."""
    import tensorflow as tf  # noqa: import inside function for fast startup

    model_path = Path(settings.model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model weights not found at {model_path}. "
            "Run `python model/train.py` to train and save the model."
        )
    model = tf.keras.models.load_model(str(model_path))
    model.compile()  # ensure metrics graph is built
    return model


_model = None


def get_model():
    global _model
    if _model is None:
        _model = _load_model()
    return _model


def predict_single(face_input: np.ndarray) -> dict:
    """
    Run inference on a single preprocessed face crop (1, H, W, 1).
    Returns {'emotion': str, 'confidence': float, 'probabilities': dict}.
    """
    model = get_model()
    probs = model.predict(face_input, verbose=0)[0]
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    return {
        "emotion": EMOTION_LABELS[idx],
        "confidence": round(confidence, 4),
        "probabilities": {
            label: round(float(p), 4)
            for label, p in zip(EMOTION_LABELS, probs)
        },
    }


def predict_batch(inputs: np.ndarray) -> list[dict]:
    """
    Run inference on (N, H, W, 1) batch.
    Returns list of prediction dicts.
    """
    if inputs.shape[0] == 0:
        return []
    model = get_model()
    all_probs = model.predict(inputs, batch_size=settings.batch_size, verbose=0)
    results = []
    for probs in all_probs:
        idx = int(np.argmax(probs))
        results.append({
            "emotion": EMOTION_LABELS[idx],
            "confidence": round(float(probs[idx]), 4),
            "probabilities": {
                label: round(float(p), 4)
                for label, p in zip(EMOTION_LABELS, probs)
            },
        })
    return results
