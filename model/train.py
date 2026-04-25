"""
Training script for SmirkCNN on FER-2013.

Dataset download:
    kaggle datasets download -d msambare/fer2013
    unzip fer2013.zip -d data/

Expected structure:
    data/train/{angry,disgust,fear,happy,neutral,sad,surprise}/
    data/test/{angry,disgust,fear,happy,neutral,sad,surprise}/

Usage:
    python model/train.py --data_dir data --epochs 60 --lr 1e-3
"""
import argparse
import os
import sys
from pathlib import Path

# Allow running as `python model/train.py` from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model.architecture import build_model

IMG_SIZE = 48
NUM_CLASSES = 7
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def make_generators(data_dir: str, batch_size: int):
    train_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        shear_range=0.05,
        fill_mode="nearest",
    )
    val_aug = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_aug.flow_from_directory(
        os.path.join(data_dir, "train"),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=batch_size,
        shuffle=True,
        classes=LABELS,
    )
    val_gen = val_aug.flow_from_directory(
        os.path.join(data_dir, "test"),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=batch_size,
        shuffle=False,
        classes=LABELS,
    )
    return train_gen, val_gen


def compute_class_weights(generator) -> dict:
    from sklearn.utils.class_weight import compute_class_weight
    labels = generator.classes
    classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    return dict(zip(classes.tolist(), weights.tolist()))


def train(data_dir: str, epochs: int, lr: float, batch_size: int, output_dir: str):
    train_gen, val_gen = make_generators(data_dir, batch_size)
    class_weights = compute_class_weights(train_gen)
    print("Class weights:", class_weights)

    model = build_model(IMG_SIZE, NUM_CLASSES)
    model.summary()

    optimizer = optimizers.Adam(learning_rate=lr)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    weights_path = output_path / "smirk_cnn.keras"

    cb = [
        callbacks.ModelCheckpoint(
            str(weights_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=12,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.CSVLogger(str(output_path / "training_log.csv")),
        callbacks.TensorBoard(log_dir=str(output_path / "logs"), histogram_freq=1),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=cb,
    )

    print(f"\nBest val_accuracy: {max(history.history['val_accuracy']):.4f}")
    print(f"Weights saved to {weights_path}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default="data",               help="Root data directory")
    parser.add_argument("--output_dir", default="model/weights",      help="Where to save weights")
    parser.add_argument("--epochs",     type=int,   default=60)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int,   default=64)
    args = parser.parse_args()

    train(args.data_dir, args.epochs, args.lr, args.batch_size, args.output_dir)
