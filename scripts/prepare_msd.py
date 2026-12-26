"""
Prepare the Medical Segmentation Decathlon pancreas set for slice classification.

Each axial slice that contains pancreas or tumour becomes a PNG:
  Cancerous: at least MIN_PIXELS tumour pixels
  Normal:    pancreas visible and no tumour pixels
Patients are split before slicing, so no patient appears in two splits.

Every patient in this dataset has a tumour. A model trained on it separates
tumour slices from non-tumour slices; it is not a screening test.

Usage:
    python scripts/prepare_msd.py
"""

import argparse
import csv
import random
import shutil
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
WINDOW_MIN, WINDOW_MAX = -130.0, 220.0  # soft-tissue window in Hounsfield units
PANCREAS, TUMOUR = 1, 2
MIN_PIXELS = 50
IMAGE_SIZE = 224


def extract_training_volumes(tar_path: Path, out_dir: Path) -> None:
    """Extract only the labelled volumes, writing each under its bare file name."""
    with tarfile.open(tar_path) as tar:
        for member in tar:
            parts = Path(member.name).parts
            name = parts[-1] if parts else ""
            if (not member.isfile() or len(parts) < 2 or parts[-2] not in ("imagesTr", "labelsTr")
                    or name.startswith(".") or not name.endswith(".nii.gz")):
                continue
            target = out_dir / parts[-2] / name
            if target.exists() and target.stat().st_size == member.size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.parent / (name + ".partial")
            with tar.extractfile(member) as src, open(partial, "wb") as dst:
                shutil.copyfileobj(src, dst)
            partial.replace(target)


def split_patients(patients, seed: int = 42) -> dict:
    """Assign whole patients to train (70%), val (15%) and test (the rest)."""
    ordered = sorted(patients)
    random.Random(seed).shuffle(ordered)
    n_train, n_val = round(len(ordered) * 0.70), round(len(ordered) * 0.15)
    return {
        "train": ordered[:n_train],
        "val": ordered[n_train:n_train + n_val],
        "test": ordered[n_train + n_val:],
    }


def slice_label(mask: np.ndarray):
    """Return the class for one mask slice, or None if the slice should be skipped."""
    tumour = int((mask == TUMOUR).sum())
    if tumour >= MIN_PIXELS:
        return "Cancerous"
    if tumour == 0 and int((mask == PANCREAS).sum()) >= MIN_PIXELS:
        return "Normal"
    return None


def to_image(hounsfield: np.ndarray) -> Image.Image:
    """Window one axial slice and orient it the way CT is usually displayed."""
    scaled = (np.clip(hounsfield, WINDOW_MIN, WINDOW_MAX) - WINDOW_MIN) / (WINDOW_MAX - WINDOW_MIN)
    # RAS array (right, anterior) -> anterior on top, patient right on the image left
    image = Image.fromarray(np.uint8(np.rot90(scaled)[:, ::-1] * 255))
    return image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)


def prepare(volumes_dir: Path, out_dir: Path, seed: int = 42) -> dict:
    """Write the slice PNGs and a manifest. Returns slice counts per split and class."""
    import nibabel as nib

    processed = out_dir / "processed"
    if processed.exists():
        raise SystemExit(f"{processed} already exists. Delete it to prepare the data again.")

    cases = {p.name[:-len(".nii.gz")]: p for p in (volumes_dir / "imagesTr").glob("*.nii.gz")}
    if not cases:
        raise SystemExit(f"No volumes found in {volumes_dir / 'imagesTr'}")

    counts, rows = {}, []
    for split, patients in split_patients(cases, seed).items():
        for label in ("Normal", "Cancerous"):
            (processed / split / label).mkdir(parents=True, exist_ok=True)
            counts[(split, label)] = 0
        for patient in patients:
            image = nib.as_closest_canonical(nib.load(cases[patient]))
            mask = nib.as_closest_canonical(nib.load(volumes_dir / "labelsTr" / cases[patient].name))
            voxels = image.get_fdata(dtype=np.float32)
            labels = np.asarray(mask.dataobj)
            for z in range(voxels.shape[2]):
                label = slice_label(labels[:, :, z])
                if label is None:
                    continue
                name = f"{patient}_slice_{z:03d}.png"
                to_image(voxels[:, :, z]).save(processed / split / label / name)
                rows.append({"split": split, "class_name": label, "patient_id": patient, "filename": name})
                counts[(split, label)] += 1
            print(f"  {split}: {patient}", flush=True)

    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "class_name", "patient_id", "filename"])
        writer.writeheader()
        writer.writerows(rows)
    return counts


def main() -> None:
    raw = ROOT / "data" / "raw" / "msd"
    parser = argparse.ArgumentParser(description="Prepare MSD Task07 pancreas slices")
    parser.add_argument("--tar", type=Path, default=raw / "Task07_Pancreas.tar")
    parser.add_argument("--volumes", type=Path, default=raw / "extracted")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "msd")
    args = parser.parse_args()

    extract_training_volumes(args.tar, args.volumes)
    for (split, label), count in prepare(args.volumes, args.out).items():
        print(f"{split:5s} {label:9s} {count}")


if __name__ == "__main__":
    main()
