"""Checks for the ResNet50 U-Net and the per-patient score."""

import numpy as np

from scripts.train_segmentation_v2 import BGR_MEANS, SIZE, build_model, patient_scores


def test_model_converts_grey_input_and_returns_three_classes():
    model = build_model(weights=None)
    grey = np.ones((1, SIZE, SIZE, 1), np.float32)

    converted = model.get_layer("to_resnet")(grey).numpy()
    assert np.allclose(converted[0, 0, 0], 255 - np.array(BGR_MEANS), atol=1e-3)
    assert model.output_shape == (None, SIZE, SIZE, 3)


def test_patient_scores_average_over_patients():
    truth = np.zeros((3, 4, 4), np.uint8)
    truth[0, :2] = 2
    truth[1:, :2] = 2
    predicted = truth.copy()
    predicted[1:] = 0  # the second patient is missed completely

    organ, tumour = patient_scores(predicted, truth, counts=[1, 2])
    assert organ == 0.5
    assert tumour == 0.5
