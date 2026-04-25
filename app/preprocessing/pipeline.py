import cv2
import numpy as np
from pathlib import Path
from app.core.config import settings


def load_face_cascade() -> cv2.CascadeClassifier:
    cascade_path = Path(settings.face_cascade_path)
    if not cascade_path.exists():
        # Fall back to OpenCV's bundled cascade
        cascade_path = Path(cv2.__file__).parent / "data" / "haarcascade_frontalface_default.xml"
    classifier = cv2.CascadeClassifier(str(cascade_path))
    if classifier.empty():
        raise RuntimeError(f"Failed to load face cascade from {cascade_path}")
    return classifier


_cascade: cv2.CascadeClassifier | None = None


def get_cascade() -> cv2.CascadeClassifier:
    global _cascade
    if _cascade is None:
        _cascade = load_face_cascade()
    return _cascade


def detect_faces(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Return list of (x, y, w, h) bounding boxes for detected faces."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
    cascade = get_cascade()
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    return [tuple(f) for f in faces] if len(faces) > 0 else []


def preprocess_face(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    img_size: int = None,
) -> np.ndarray:
    """Crop, resize, normalize a face ROI into model-ready input (1, H, W, 1)."""
    size = img_size or settings.img_size
    x, y, w, h = bbox

    # Add small padding to capture full face context
    pad = int(0.1 * min(w, h))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(frame.shape[1], x + w + pad)
    y2 = min(frame.shape[0], y + h + pad)

    roi = frame[y1:y2, x1:x2]
    if len(roi.shape) == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    roi = cv2.resize(roi, (size, size), interpolation=cv2.INTER_AREA)
    roi = roi.astype(np.float32) / 255.0
    return roi.reshape(1, size, size, 1)


def decode_bytes_to_frame(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes (JPEG/PNG) into an OpenCV BGR frame."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image bytes — unsupported format.")
    return frame


def preprocess_batch(
    frames: list[np.ndarray],
    img_size: int = None,
) -> tuple[np.ndarray, list[list[tuple]]]:
    """
    Detect faces in each frame, preprocess every face found.
    Returns:
        inputs  — (N, H, W, 1) float32 array of all face crops
        mapping — list[list[bbox]] mapping each crop back to its source frame/face
    """
    size = img_size or settings.img_size
    inputs, mapping = [], []

    for frame_idx, frame in enumerate(frames):
        bboxes = detect_faces(frame)
        frame_faces = []
        for bbox in bboxes:
            crop = preprocess_face(frame, bbox, size)
            inputs.append(crop)
            frame_faces.append((frame_idx, bbox))
        mapping.append(frame_faces)

    if not inputs:
        return np.empty((0, size, size, 1), dtype=np.float32), mapping

    return np.concatenate(inputs, axis=0), mapping
