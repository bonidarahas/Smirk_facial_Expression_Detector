"""
Offline batch inference — process a directory of images and write results to CSV/JSON.

Usage:
    python scripts/batch_inference.py --input_dir samples/ --output results.json
    python scripts/batch_inference.py --input_dir samples/ --output results.csv --annotate
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from app.core.config import EMOTION_COLORS
from app.core.model import get_model, predict_batch
from app.preprocessing.pipeline import decode_bytes_to_frame, preprocess_batch

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(input_dir: str) -> list[Path]:
    return sorted(
        p for p in Path(input_dir).rglob("*") if p.suffix.lower() in IMG_EXTS
    )


def annotate_and_save(frame: np.ndarray, bboxes, preds: list[dict], out_path: Path):
    for bbox, pred in zip(bboxes, preds):
        x, y, w, h = (int(v) for v in bbox)
        color = EMOTION_COLORS.get(pred["emotion"], (255, 255, 255))
        label = f"{pred['emotion']} {pred['confidence']:.0%}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x, y - th - 8), (x + tw + 4, y), color, -1)
        cv2.putText(
            frame, label, (x + 2, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA,
        )
    cv2.imwrite(str(out_path), frame)


def run(input_dir: str, output: str, annotate: bool, batch_size: int):
    paths = collect_images(input_dir)
    if not paths:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(paths)} images. Loading model...")
    get_model()

    annotated_dir = Path(output).parent / "annotated"
    if annotate:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    all_records = []

    for i in range(0, len(paths), batch_size):
        chunk = paths[i : i + batch_size]
        frames = []
        valid_paths = []
        for p in chunk:
            try:
                frame = decode_bytes_to_frame(p.read_bytes())
                frames.append(frame)
                valid_paths.append(p)
            except Exception as e:
                print(f"  Skip {p.name}: {e}")

        inputs, mapping = preprocess_batch(frames)
        preds = predict_batch(inputs)

        flat_idx = 0
        for frame_idx, (frame, path, frame_faces) in enumerate(
            zip(frames, valid_paths, mapping)
        ):
            face_preds = []
            face_bboxes = []
            for _, bbox in frame_faces:
                pred = preds[flat_idx]
                flat_idx += 1
                face_preds.append(pred)
                face_bboxes.append(bbox)
                all_records.append(
                    {
                        "file": str(path),
                        "bbox": list(int(v) for v in bbox),
                        "emotion": pred["emotion"],
                        "confidence": pred["confidence"],
                        **{f"prob_{k}": v for k, v in pred["probabilities"].items()},
                    }
                )

            if annotate and face_preds:
                out_img = annotated_dir / path.name
                annotate_and_save(frame.copy(), face_bboxes, face_preds, out_img)

        print(f"  Processed {min(i + batch_size, len(paths))}/{len(paths)}", end="\r")

    print(f"\nTotal faces detected: {len(all_records)}")

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.suffix == ".json":
        out_path.write_text(json.dumps(all_records, indent=2))
    else:
        if all_records:
            with open(out_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
                writer.writeheader()
                writer.writerows(all_records)

    print(f"Results saved to {out_path}")
    if annotate:
        print(f"Annotated images saved to {annotated_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir",  required=True)
    parser.add_argument("--output",     default="results/predictions.json")
    parser.add_argument("--annotate",   action="store_true")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    run(args.input_dir, args.output, args.annotate, args.batch_size)
