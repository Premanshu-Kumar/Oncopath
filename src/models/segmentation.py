"""
Pancreas and tumour outlining for the web app.

The model is the U-Net from scripts/train_segmentation_v2.py. It expects one full
axial abdominal CT slice in a soft-tissue window, displayed the usual way
(anterior on top, patient's right on the left of the image).
"""

import threading
from pathlib import Path

import cv2
import numpy as np

MODEL_NAME = "pancreas_unet"
SIZE = 256
CROP_FRACTION = 0.75  # training used the central 384 of 512 pixels
PANCREAS, TUMOUR = 1, 2
# Chosen on validation patients. Test slices: 60% of tumour slices flagged, 76% of others not flagged.
MIN_TUMOUR_PIXELS = 13


def crop_window(height: int, width: int):
    """Side length and top-left corner of the central square the model sees."""
    side = round(max(height, width) * CROP_FRACTION)
    return side, (height - side) // 2, (width - side) // 2


def preprocess(gray: np.ndarray) -> np.ndarray:
    """Cut the central square (padding with black if needed) and resize it to SIZE."""
    side, top, left = crop_window(*gray.shape)
    pad = side
    padded = np.pad(gray, pad)
    patch = np.ascontiguousarray(padded[top + pad:top + pad + side, left + pad:left + pad + side])
    return cv2.resize(patch, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def to_original(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Place a SIZE x SIZE mask back onto an image of the uploaded size."""
    side, top, left = crop_window(height, width)
    big = cv2.resize(mask, (side, side), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((height + 2 * side, width + 2 * side), np.uint8)
    canvas[top + side:top + 2 * side, left + side:left + 2 * side] = big
    return canvas[side:side + height, side:side + width]


class LiteModel:
    """A TensorFlow Lite model with the predict_on_batch method of a Keras model."""

    def __init__(self, path: Path):
        import tensorflow as tf

        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]["index"]
        self.input_shape = tuple(self.input["shape"])
        self.lock = threading.Lock()  # an interpreter is not safe to share between requests

    def predict_on_batch(self, images: np.ndarray) -> np.ndarray:
        results = []
        with self.lock:
            for image in images:
                self.interpreter.set_tensor(self.input["index"], image[None])
                self.interpreter.invoke()
                results.append(self.interpreter.get_tensor(self.output))
        return np.concatenate(results)


class PancreasSegmenter:
    def __init__(self, path: Path):
        self.model = LiteModel(path)

    def predict(self, rgb: np.ndarray) -> dict:
        """Outline one uploaded image given as an H x W x 3 uint8 array."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        x = preprocess(gray).astype(np.float32)[None, ..., None] / 255.0
        small = self.model.predict_on_batch(x)[0].argmax(-1).astype(np.uint8)
        tumour_pixels = int((small == TUMOUR).sum())
        tumour_found = tumour_pixels >= MIN_TUMOUR_PIXELS
        if not tumour_found:
            small[small == TUMOUR] = PANCREAS
        mask = to_original(small, *gray.shape)
        return {
            "mask": mask,
            "pancreas_found": bool((small > 0).any()),
            "tumour_found": tumour_found,
            "tumour_pixels": tumour_pixels,
        }


def overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Tint the pancreas green and the tumour red."""
    out = rgb.astype(np.float32)
    for label, colour in ((PANCREAS, (0, 255, 0)), (TUMOUR, (255, 0, 0))):
        out[mask == label] = 0.55 * out[mask == label] + 0.45 * np.array(colour)
    return out.astype(np.uint8)


def tumour_boxes(mask: np.ndarray) -> list:
    """(x, y, width, height) around each separate tumour area."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask == TUMOUR))
    return [tuple(int(v) for v in stats[i, :4]) for i in range(1, count)]
