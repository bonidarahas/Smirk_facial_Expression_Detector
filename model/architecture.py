"""
Smirk CNN — compact VGG-style architecture for 48×48 grayscale facial expression classification.
7 output classes: angry, disgust, fear, happy, neutral, sad, surprise  (FER-2013 order).
"""
import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers


def conv_block(x, filters: int, kernel: int = 3, pool: bool = True, dropout: float = 0.25):
    x = layers.Conv2D(filters, kernel, padding="same", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, kernel, padding="same", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    if pool:
        x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(dropout)(x)
    return x


def build_model(img_size: int = 48, num_classes: int = 7) -> Model:
    inputs = layers.Input(shape=(img_size, img_size, 1), name="face_input")

    x = conv_block(inputs, 32,  dropout=0.20)   # → 24×24
    x = conv_block(x,      64,  dropout=0.25)   # → 12×12
    x = conv_block(x,      128, dropout=0.30)   # →  6×6
    x = conv_block(x,      256, dropout=0.30)   # →  3×3

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.50)(x)

    x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="emotion_output")(x)

    return Model(inputs, outputs, name="SmirkCNN")


if __name__ == "__main__":
    model = build_model()
    model.summary()
