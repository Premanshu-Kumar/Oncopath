"""Tests for the MSD pancreas preparation script, using tiny made-up volumes."""

import tarfile

import numpy as np
import pytest
from PIL import Image

from scripts.prepare_msd import extract_training_volumes, prepare, split_patients

nib = pytest.importorskip("nibabel")


def test_split_keeps_patients_apart():
    splits = split_patients([f"p{i}" for i in range(20)])
    everyone = splits["train"] + splits["val"] + splits["test"]
    assert len(everyone) == len(set(everyone)) == 20


def test_extract_and_label_slices(tmp_path):
    source = tmp_path / "Task07_Pancreas"
    for folder in ("imagesTr", "labelsTr"):
        (source / folder).mkdir(parents=True)
    for i in range(10):
        mask = np.zeros((32, 32, 3), dtype=np.uint8)
        mask[:10, :10, 0] = 1  # pancreas only
        mask[:10, :10, 1] = 2  # tumour
        name = f"pancreas_{i:03d}.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros((32, 32, 3), np.float32), np.eye(4)), source / "imagesTr" / name)
        nib.save(nib.Nifti1Image(mask, np.eye(4)), source / "labelsTr" / name)
    with tarfile.open(tmp_path / "data.tar", "w") as tar:
        tar.add(source, arcname="Task07_Pancreas")

    extract_training_volumes(tmp_path / "data.tar", tmp_path / "extracted")
    counts = prepare(tmp_path / "extracted", tmp_path / "out")

    assert sum(v for (_, label), v in counts.items() if label == "Normal") == 10
    assert sum(v for (_, label), v in counts.items() if label == "Cancerous") == 10
    sample = next((tmp_path / "out" / "processed" / "train" / "Normal").glob("*.png"))
    assert Image.open(sample).size == (224, 224)
