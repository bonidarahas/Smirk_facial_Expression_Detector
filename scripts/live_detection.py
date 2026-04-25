"""
Real-time facial expression detection via webcam.

Usage:
    python scripts/live_detection.py
    python scripts/live_detection.py --camera 1 --show_probs
"""
import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from app.core.config import EMOTION_COLORS, EMOTION_LABELS, settings
from app.core.model import get_model, predict_single
from app.preprocessing.pipeline import detect_faces, preprocess_face


def draw_emotion_bar(frame: np.ndarray, probs: dict, x: int, y: int, w: int):
    """Draw a mini probability bar chart for all emotions."""
    bar_h = 10
    bar_w = 80
    start_y = y + 5
    for i, (emotion, prob) in enumerate(probs.items()):
        color = EMOTION_COLORS.get(emotion, (200, 200, 200))
        filled = int(bar_w * prob)
        row_y = start_y + i * (bar_h + 3)
        cv2.rectangle(frame, (x, row_y), (x + bar_w, row_y + bar_h), (50, 50, 50), -1)
        cv2.rectangle(frame, (x, row_y), (x + filled, row_y + bar_h), color, -1)
        cv2.putText(
            frame, f"{emotion[:3]} {prob:.0%}",
            (x + bar_w + 4, row_y + bar_h - 1),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (220, 220, 220), 1,
        )


def run(camera_idx: int = 0, show_probs: bool = False):
    print("Loading model...")
    get_model()
    print("Model ready. Press 'q' to quit.")

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"Cannot open camera {camera_idx}")
        return

    frame_count = 0
    fps_display = 0.0
    prev_tick = cv2.getTickCount()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        bboxes = detect_faces(frame)
        for bbox in bboxes:
            crop = preprocess_face(frame, bbox)
            pred = predict_single(crop)

            x, y, w, h = (int(v) for v in bbox)
            emotion = pred["emotion"]
            conf = pred["confidence"]
            color = EMOTION_COLORS.get(emotion, (255, 255, 255))

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = f"{emotion}  {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y), color, -1)
            cv2.putText(
                frame, label, (x + 3, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA,
            )

            if show_probs:
                draw_emotion_bar(frame, pred["probabilities"], x + w + 5, y, w)

        # FPS counter
        frame_count += 1
        if frame_count % 10 == 0:
            tick = cv2.getTickCount()
            elapsed = (tick - prev_tick) / cv2.getTickFrequency()
            fps_display = 10.0 / elapsed
            prev_tick = tick

        cv2.putText(
            frame, f"FPS: {fps_display:.1f}", (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2,
        )
        cv2.imshow("Smirk — Live Expression Detection  [q to quit]", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera",     type=int,  default=0)
    parser.add_argument("--show_probs", action="store_true")
    args = parser.parse_args()
    run(args.camera, args.show_probs)
