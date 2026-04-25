from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import StreamingResponse
import numpy as np
import cv2
import io

from app.api.schemas import (
    ImagePredictionResponse,
    BatchPredictionResponse,
    BatchImageResult,
    FacePrediction,
    EmotionProbabilities,
    HealthResponse,
)
from app.core.config import settings, EMOTION_COLORS
from app.core.model import predict_single, predict_batch
from app.preprocessing.pipeline import (
    decode_bytes_to_frame,
    detect_faces,
    preprocess_face,
    preprocess_batch,
)

router = APIRouter()

_ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


def _build_face_prediction(face_idx: int, bbox, pred: dict) -> FacePrediction:
    return FacePrediction(
        face_index=face_idx,
        bbox=tuple(int(v) for v in bbox),
        emotion=pred["emotion"],
        confidence=pred["confidence"],
        probabilities=EmotionProbabilities(**pred["probabilities"]),
    )


@router.get("/health", response_model=HealthResponse, tags=["utility"])
async def health_check():
    model_loaded = False
    try:
        from app.core.model import get_model
        get_model()
        model_loaded = True
    except Exception:
        pass
    return HealthResponse(status="ok", model_loaded=model_loaded)


@router.post("/predict/image", response_model=ImagePredictionResponse, tags=["inference"])
async def predict_image(file: UploadFile = File(...)):
    """Detect faces and predict emotions from a single uploaded image."""
    if file.content_type not in _ALLOWED_TYPES:
        raise HTTPException(415, f"Unsupported media type: {file.content_type}")

    raw = await file.read()
    try:
        frame = decode_bytes_to_frame(raw)
    except ValueError as e:
        raise HTTPException(400, str(e))

    bboxes = detect_faces(frame)
    if not bboxes:
        return ImagePredictionResponse(
            num_faces=0, predictions=[], message="No faces detected."
        )

    predictions = []
    for idx, bbox in enumerate(bboxes):
        crop = preprocess_face(frame, bbox)
        pred = predict_single(crop)
        if pred["confidence"] >= settings.confidence_threshold:
            predictions.append(_build_face_prediction(idx, bbox, pred))

    return ImagePredictionResponse(num_faces=len(bboxes), predictions=predictions)


@router.post("/predict/image/annotated", tags=["inference"])
async def predict_image_annotated(file: UploadFile = File(...)):
    """Return the image with bounding boxes and emotion labels drawn on it."""
    if file.content_type not in _ALLOWED_TYPES:
        raise HTTPException(415, f"Unsupported media type: {file.content_type}")

    raw = await file.read()
    try:
        frame = decode_bytes_to_frame(raw)
    except ValueError as e:
        raise HTTPException(400, str(e))

    bboxes = detect_faces(frame)
    for bbox in bboxes:
        crop = preprocess_face(frame, bbox)
        pred = predict_single(crop)
        x, y, w, h = (int(v) for v in bbox)
        label = f"{pred['emotion']} {pred['confidence']:.0%}"
        color = EMOTION_COLORS.get(pred["emotion"], (255, 255, 255))

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x, y - th - 8), (x + tw + 4, y), color, -1)
        cv2.putText(
            frame, label, (x + 2, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA,
        )

    _, buf = cv2.imencode(".jpg", frame)
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/jpeg")


@router.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
async def predict_batch_images(
    files: list[UploadFile] = File(...),
):
    """Predict emotions across a batch of uploaded images (max 100)."""
    if len(files) > settings.max_batch_images:
        raise HTTPException(
            400, f"Too many images. Max allowed: {settings.max_batch_images}"
        )

    frames, filenames = [], []
    for f in files:
        if f.content_type not in _ALLOWED_TYPES:
            raise HTTPException(415, f"Unsupported type for {f.filename}: {f.content_type}")
        raw = await f.read()
        try:
            frames.append(decode_bytes_to_frame(raw))
            filenames.append(f.filename or "unknown")
        except ValueError:
            raise HTTPException(400, f"Could not decode image: {f.filename}")

    inputs, mapping = preprocess_batch(frames)
    preds = predict_batch(inputs)

    # mapping[frame_idx] = [(crop_offset, bbox), ...]
    # Re-map flat pred list back to per-frame structure
    flat_idx = 0
    results = []
    for frame_idx, frame_faces in enumerate(mapping):
        face_preds = []
        for face_seq, (_, bbox) in enumerate(frame_faces):
            pred = preds[flat_idx]
            flat_idx += 1
            if pred["confidence"] >= settings.confidence_threshold:
                face_preds.append(_build_face_prediction(face_seq, bbox, pred))
        results.append(
            BatchImageResult(
                image_index=frame_idx,
                filename=filenames[frame_idx],
                num_faces=len(frame_faces),
                predictions=face_preds,
            )
        )

    total_faces = sum(r.num_faces for r in results)
    return BatchPredictionResponse(
        total_images=len(frames), total_faces=total_faces, results=results
    )
