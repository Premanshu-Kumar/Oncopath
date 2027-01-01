"""PANORAMA preparation: the split, the crops and the scores."""

import json

import nibabel as nib
import numpy as np

from scripts import panorama


def row(patient, label, level="radiology", visit=1):
    return {"PANORAMA_patient_id": patient, "PANORAMA_study_id": f"{patient}_{visit:05d}",
            "label": label, "level": level}


def test_outside_hospitals_are_test_only_and_patients_stay_together():
    rows = [row(p, "PDAC" if p % 3 == 0 else "non-PDAC", visit=v) for p in range(100) for v in (1, 2)]
    rows += [row(500, "PDAC", "MSD_dataset"), row(501, "non-PDAC", "NIH_dataset")]
    cases = panorama.split_cases(rows)
    assert {s for s, c in cases.items() if c["split"] == "test"} == {"500_00001", "501_00001"}
    assert all(cases[f"{p}_00001"]["split"] == cases[f"{p}_00002"]["split"] for p in range(100))
    assert sum(c["split"] == "val" for c in cases.values()) == 30


def scan(tmp_path):
    """An anisotropic scan with a pancreas block and a tumour inside it."""
    affine = np.diag([0.8, 0.8, 2.5, 1.0])
    affine[:3, 3] = (-100, -90, -50)
    image = np.random.default_rng(0).integers(-200, 300, (250, 240, 80)).astype(np.int16)
    label = np.zeros(image.shape, np.uint8)
    label[100:150, 110:140, 30:45] = 4
    label[110:125, 115:130, 35:40] = 1
    nib.save(nib.Nifti1Image(image, affine), tmp_path / "image.nii.gz")
    nib.save(nib.Nifti1Image(label, affine), tmp_path / "label.nii.gz")
    return tmp_path / "image.nii.gz", tmp_path / "label.nii.gz"


def world(image):
    """World position of the centre of the tumour voxels."""
    voxels = np.argwhere(np.asarray(image.dataobj) == 2).mean(axis=0)
    return image.affine[:3, :3] @ voxels + image.affine[:3, 3]


def test_training_crop_keeps_the_tumour_in_place(tmp_path):
    image, label = scan(tmp_path)
    panorama.prepare_case(image, label, "1_00001", "train", tmp_path / "out")
    cut = nib.load(tmp_path / "out" / panorama.FINE / "labelsTr" / "1_00001.nii.gz")
    assert (np.asarray(cut.dataobj) == 2).sum() == 15 * 15 * 5
    assert cut.shape < (250, 240, 80)
    original = nib.load(label)
    centre = np.argwhere(np.asarray(original.dataobj) == 1).mean(axis=0)
    assert np.allclose(world(cut), original.affine[:3, :3] @ centre + original.affine[:3, 3])


def test_evaluation_crop_uses_the_located_mask_not_the_labels(tmp_path):
    image, label = scan(tmp_path)
    out = tmp_path / "out"
    panorama.prepare_case(image, label, "1_00001", "test", out)
    assert not (out / panorama.FINE).exists()
    located = out / panorama.COARSE / "labelsTs"  # stands in for a perfect coarse model
    panorama.crop_eval_case(image, label, "1_00001", "test", located, out)
    meta = json.loads((out / "eval_meta" / "1_00001.json").read_text())
    cut = np.asarray(nib.load(out / panorama.FINE / "labelsTs" / "1_00001.nii.gz").dataobj)
    assert meta == {"full_tumour_voxels": int((cut == 2).sum()), "pancreas_located": True}


def test_tumour_outside_the_crop_lowers_dice():
    truth = np.zeros((10, 10, 10), np.uint8)
    truth[:5] = 2
    assert panorama.score_case(truth, truth, 500, 0.001)["dice"] == 1.0
    assert panorama.score_case(truth, truth, 1500, 0.001)["dice"] == 0.5


def test_threshold_comes_from_the_given_cases():
    cases = [{"pdac": True, "volume_ml": 5.0, "dice": 0.5}, {"pdac": False, "volume_ml": 0.2, "dice": None}]
    threshold = panorama.pick_threshold(cases)
    result = panorama.detection(cases, threshold)
    assert (result["sensitivity"], result["specificity"]) == (1.0, 1.0)
