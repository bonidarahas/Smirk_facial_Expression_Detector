"""
Evaluate SmirkCNN on the test split and save a classification report + confusion matrix.

Usage:
    python model/evaluate.py --data_dir data --model_path model/weights/smirk_cnn.keras
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMG_SIZE = 48


def evaluate(data_dir: str, model_path: str, batch_size: int, out_dir: str):
    model = tf.keras.models.load_model(model_path)

    gen = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        Path(data_dir) / "test",
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=batch_size,
        shuffle=False,
        classes=LABELS,
    )

    loss, acc = model.evaluate(gen, verbose=1)
    print(f"\nTest loss: {loss:.4f}  |  Test accuracy: {acc:.4f}")

    probs = model.predict(gen, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = gen.classes

    report = classification_report(y_true, y_pred, target_names=LABELS, digits=4)
    print("\n" + report)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=LABELS, yticklabels=LABELS, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"SmirkCNN — Confusion Matrix  (acc={acc:.2%})")
    plt.tight_layout()
    fig.savefig(out_path / "confusion_matrix.png", dpi=150)
    print(f"Artifacts saved to {out_path}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default="data")
    parser.add_argument("--model_path", default="model/weights/smirk_cnn.keras")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--out_dir",    default="model/eval_results")
    args = parser.parse_args()
    evaluate(args.data_dir, args.model_path, args.batch_size, args.out_dir)
