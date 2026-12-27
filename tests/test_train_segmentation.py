"""Checks for the slice geometry and overlap score used by the segmentation script."""

import cv2
import numpy as np

from scripts.train_segmentation import SIZE, dice, fit, slice_label_small


def test_fit_keeps_image_and_mask_aligned():
    mask = np.zeros((512, 512), np.uint8)
    mask[300:340, 200:240] = 2
    small = fit(mask, cv2.INTER_NEAREST)

    assert small.shape == (SIZE, SIZE)
    assert set(np.unique(small)) == {0, 2}
    assert slice_label_small(small) == "Cancerous"


def test_dice():
    a = np.array([True, True, False, False])
    b = np.array([True, False, False, False])
    assert dice(a, a) == 1.0
    assert abs(dice(a, b) - 2 / 3) < 1e-9
    assert dice(np.zeros(4, bool), np.zeros(4, bool)) == 1.0
