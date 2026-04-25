import numpy as np
import pytest
from app.preprocessing.pipeline import preprocess_face, detect_faces, preprocess_batch


def make_gray_frame(h=300, w=300):
    return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)


def test_preprocess_face_output_shape():
    frame = make_gray_frame()
    bbox = (50, 50, 100, 100)
    crop = preprocess_face(frame, bbox, img_size=48)
    assert crop.shape == (1, 48, 48, 1)


def test_preprocess_face_normalized():
    frame = make_gray_frame()
    bbox = (10, 10, 80, 80)
    crop = preprocess_face(frame, bbox, img_size=48)
    assert crop.min() >= 0.0
    assert crop.max() <= 1.0


def test_preprocess_face_boundary_clamp():
    """Bounding box touching the frame edge should not crash."""
    frame = make_gray_frame(100, 100)
    bbox = (90, 90, 20, 20)
    crop = preprocess_face(frame, bbox, img_size=48)
    assert crop.shape == (1, 48, 48, 1)


def test_preprocess_batch_no_faces():
    """Frame with no detectable faces returns empty array."""
    blank = np.zeros((48, 48, 3), dtype=np.uint8)
    inputs, mapping = preprocess_batch([blank])
    assert inputs.shape[0] == 0
    assert len(mapping) == 1
    assert mapping[0] == []
