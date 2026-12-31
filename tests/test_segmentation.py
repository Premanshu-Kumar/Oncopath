"""The app must crop images the same way training did."""

import cv2
import numpy as np

import scripts.train_segmentation as training
from src.models.segmentation import SIZE, crop_window, preprocess, to_original


def test_preprocess_matches_training(monkeypatch):
    monkeypatch.setattr(training, "SIZE", SIZE)
    ras = np.random.default_rng(0).integers(0, 255, (512, 512), dtype=np.uint8)
    displayed = np.ascontiguousarray(np.rot90(ras)[:, ::-1])
    assert np.array_equal(preprocess(displayed), training.fit(ras, cv2.INTER_AREA))


def test_mask_returns_to_the_same_place():
    image = np.zeros((500, 600), np.uint8)
    image[200:260, 300:360] = 255
    back = to_original((preprocess(image) > 127).astype(np.uint8), 500, 600)
    assert back.shape == image.shape
    assert np.logical_and(back, image).sum() / np.logical_or(back, image).sum() > 0.9
    assert crop_window(512, 512) == (384, 64, 64)
