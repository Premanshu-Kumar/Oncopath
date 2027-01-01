"""
Prepare the PANORAMA pancreatic cancer CT data for nnU-Net and score the result.

Two nnU-Net 3D datasets are written:
  501  coarse: the whole scan at 4.5 mm, to locate the pancreas
  502  fine:   the region around the pancreas at full resolution, to outline it and PDAC

Models train on the two Dutch hospitals only. The 274 US scans (NIH and Medical
Segmentation Decathlon) are the outside-hospital test. For validation and test scans
the fine region comes from the coarse model's prediction, never from the labels.

    python scripts/panorama.py prepare --cases ... --labels ... --out ... --batch 1
    python scripts/panorama.py crop-eval --cases ... --labels ... --out ... \
        --located <coarse predictions> --batch 1
    python scripts/panorama.py score --out ... --predictions <fine predictions>

The data is licensed CC BY-NC 4.0: no commercial use.
"""

import argparse
import json
import random
import shutil
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

BATCHES = {
    1: "https://zenodo.org/records/13715870/files/batch_1.zip",
    2: "https://zenodo.org/records/13742336/files/batch_2.zip",
    3: "https://zenodo.org/records/11034011/files/batch_3.zip",
    4: "https://zenodo.org/records/10999754/files/batch_4.zip",
}
OUTSIDE = {"MSD_dataset": "MSD", "NIH_dataset": "NIH"}
PDAC_CODE, PANCREAS_CODES = 1, (4, 5)  # in the PANORAMA label files
COARSE, FINE = "Dataset501_PanoramaCoarse", "Dataset502_PanoramaPancreas"
COARSE_SPACING = 4.5
MARGIN_MM = (50, 50, 30)
HU_RANGE = (-1024, 3071)


def split_cases(rows: list, val_share: float = 0.15, seed: int = 42) -> dict:
    """{study_id: {"split", "source", "pdac"}}. Patients never cross splits."""
    cases, patients = {}, {}
    for row in rows:
        study = str(row["PANORAMA_study_id"])
        source = OUTSIDE.get(row["level"], "Dutch")
        pdac = row["label"] == "PDAC"
        cases[study] = {"split": "test" if source != "Dutch" else "train",
                        "source": source, "pdac": pdac}
        if source == "Dutch":
            patients.setdefault(str(row["PANORAMA_patient_id"]), []).append(study)

    rng = random.Random(seed)
    for wanted in (True, False):
        group = sorted(p for p, s in patients.items() if any(cases[x]["pdac"] for x in s) == wanted)
        rng.shuffle(group)
        for patient in group[:round(len(group) * val_share)]:
            for study in patients[patient]:
                cases[study]["split"] = "val"
    return cases


def read_cases(spreadsheet: Path) -> dict:
    import pandas as pd

    return split_cases(pd.read_excel(spreadsheet).to_dict("records"))


def find_label(labels_dir: Path, study: str) -> Path:
    # A radiologist-supervised outline is preferred over an automatic one
    for folder in ("manual_labels", "automatic_labels"):
        path = labels_dir / folder / f"{study}.nii.gz"
        if path.exists():
            return path
    raise FileNotFoundError(f"no label for {study}")


def load_pair(image_path: Path, label_path: Path):
    """Scan and label in RAS orientation, checked to lie on the same grid."""
    image = nib.as_closest_canonical(nib.load(image_path))
    label = nib.as_closest_canonical(nib.load(label_path))
    if image.shape != label.shape or not np.allclose(image.affine, label.affine, atol=1e-2):
        raise ValueError(f"{image_path.name} and its label are not on the same grid")
    return image, np.asarray(label.dataobj).astype(np.uint8)


def fine_classes(raw: np.ndarray) -> np.ndarray:
    """0 background, 1 pancreas (with duct), 2 PDAC."""
    out = np.zeros(raw.shape, np.uint8)
    out[np.isin(raw, PANCREAS_CODES)] = 1
    out[raw == PDAC_CODE] = 2
    return out


def resample(data: np.ndarray, affine: np.ndarray, spacing: float, order: int):
    """Resample to a cubic voxel of the given size, keeping world positions."""
    voxel = np.linalg.norm(affine[:3, :3], axis=0)
    shape = np.maximum(1, np.round(np.array(data.shape) * voxel / spacing)).astype(int)
    step = np.array(data.shape) / shape
    # Map the centre of each new voxel to old voxel coordinates
    offset = (step - 1) / 2
    out = ndimage.affine_transform(data, step, offset=offset, output_shape=tuple(shape),
                                   order=order, mode="nearest")
    new_affine = affine.copy()
    new_affine[:3, :3] = affine[:3, :3] * step
    new_affine[:3, 3] = affine[:3, 3] + affine[:3, :3] @ offset
    return out, new_affine


def world_box(mask: np.ndarray, affine: np.ndarray, margin=MARGIN_MM):
    """Bounding box in millimetres around a mask, or None. Small stray regions are ignored."""
    regions, count = ndimage.label(mask)
    if not count:
        return None
    sizes = ndimage.sum_labels(mask > 0, regions, range(1, count + 1))
    # The pancreas can break into several pieces at low resolution
    kept = np.isin(regions, 1 + np.flatnonzero(sizes >= 0.1 * sizes.max()))
    found = ndimage.find_objects(kept.astype(np.uint8))[0]
    ends = [(s.start - 0.5, s.stop - 0.5) for s in found]
    corners = np.array([[x, y, z, 1] for x in ends[0] for y in ends[1] for z in ends[2]])
    world = (affine @ corners.T)[:3]
    return world.min(axis=1) - margin, world.max(axis=1) + margin


def crop_slices(box, affine: np.ndarray, shape: tuple) -> tuple:
    """Voxel slices of a scan that cover a box given in millimetres."""
    if box is None:
        return tuple(slice(0, n) for n in shape)
    low, high = box
    corners = np.array([[x, y, z, 1] for x in (low[0], high[0])
                        for y in (low[1], high[1]) for z in (low[2], high[2])])
    voxels = (np.linalg.inv(affine) @ corners.T)[:3]
    starts = np.clip(np.floor(voxels.min(axis=1)).astype(int), 0, np.array(shape) - 1)
    stops = np.clip(np.ceil(voxels.max(axis=1)).astype(int) + 1, starts + 1, shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(starts, stops))


def save(data: np.ndarray, affine: np.ndarray, path: Path, dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("tmp_" + path.name)
    nib.save(nib.Nifti1Image(data.astype(dtype), affine), temporary)
    temporary.replace(path)  # a half-written file never counts as done


def scan_data(image) -> np.ndarray:
    return np.clip(np.rint(image.get_fdata(dtype=np.float32)), *HU_RANGE)


def prepare_case(image_path: Path, label_path: Path, study: str, split: str, out: Path) -> None:
    """Coarse images for every split; fine images here for training scans only."""
    image, raw = load_pair(image_path, label_path)
    data, classes = scan_data(image), fine_classes(raw)
    images, labels = ("imagesTs", "labelsTs") if split == "test" else ("imagesTr", "labelsTr")

    small, affine = resample(data, image.affine, COARSE_SPACING, order=1)
    save(small, affine, out / COARSE / images / f"{study}_0000.nii.gz", np.int16)
    small_label, _ = resample((classes > 0).astype(np.uint8), image.affine, COARSE_SPACING, order=0)
    save(small_label, affine, out / COARSE / labels / f"{study}.nii.gz", np.uint8)

    if split == "train":
        where = crop_slices(world_box(classes > 0, image.affine), image.affine, data.shape)
        cut = image.slicer[where].affine
        save(data[where], cut, out / FINE / "imagesTr" / f"{study}_0000.nii.gz", np.int16)
        save(classes[where], cut, out / FINE / "labelsTr" / f"{study}.nii.gz", np.uint8)


def crop_eval_case(image_path: Path, label_path: Path, study: str, split: str,
                   located: Path, out: Path) -> None:
    """Crop a validation or test scan around the pancreas the coarse model found."""
    image, raw = load_pair(image_path, label_path)
    classes = fine_classes(raw)
    found = nib.load(located / f"{study}.nii.gz")
    box = world_box(np.asarray(found.dataobj) > 0, found.affine)
    where = crop_slices(box, image.affine, image.shape)
    cut = image.slicer[where].affine
    images, labels = ("imagesTs", "labelsTs") if split == "test" else ("imagesTr", "labelsTr")
    save(scan_data(image)[where], cut, out / FINE / images / f"{study}_0000.nii.gz", np.int16)
    save(classes[where], cut, out / FINE / labels / f"{study}.nii.gz", np.uint8)
    # Tumour outside the crop still counts against the score
    record = out / "eval_meta" / f"{study}.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"full_tumour_voxels": int((classes == 2).sum()),
                                  "pancreas_located": box is not None}))


def stream_batch(url: str, wanted, handle) -> list:
    """Download scans one at a time from a zip on the server; return failures."""
    from remotezip import RemoteZip

    failures = []
    with RemoteZip(url) as archive, tempfile.TemporaryDirectory() as folder:
        members = {Path(n).name.replace("_0000", "").replace(".nii.gz", ""): n
                   for n in archive.namelist() if n.endswith(".nii.gz")}
        todo = [s for s in members if wanted(s)]
        print(f"{len(members)} scans in this part, {len(todo)} still to do", flush=True)
        for number, study in enumerate(todo, 1):
            for attempt in range(4):
                try:
                    path = Path(archive.extract(members[study], folder))
                    handle(path, study)
                    path.unlink()
                    break
                except Exception as error:  # network errors are worth another try
                    if attempt == 3:
                        failures.append((study, str(error)))
                        print(f"FAILED {study}: {error}", flush=True)
                    else:
                        time.sleep(30 * (attempt + 1))
            if number % 25 == 0:
                print(f"{number}/{len(todo)}", flush=True)
    return failures


def write_dataset_files(out: Path, cases: dict) -> None:
    """dataset.json and the fixed train/validation split nnU-Net should use."""
    for name, labels in ((COARSE, {"background": 0, "pancreas": 1}),
                         (FINE, {"background": 0, "pancreas": 1, "pdac": 2})):
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        present = sorted(p.name[:-len(".nii.gz")] for p in (folder / "labelsTr").glob("*.nii.gz")
                         if not p.name.startswith("tmp_"))
        (folder / "dataset.json").write_text(json.dumps({
            "channel_names": {"0": "CT"}, "labels": labels,
            "numTraining": len(present), "file_ending": ".nii.gz"}, indent=2))
        # The fine validation crops come from predictions, so train on labels of train scans
        split = [{"train": [s for s in present if cases[s]["split"] == "train"],
                  "val": [s for s in present if cases[s]["split"] == "val"]}]
        (folder / "splits_final.json").write_text(json.dumps(split))


def score_case(predicted: np.ndarray, truth: np.ndarray, full_tumour: int, voxel_ml: float) -> dict:
    found = predicted == 2
    overlap = int(np.logical_and(found, truth == 2).sum())
    total = int(found.sum()) + full_tumour
    return {"volume_ml": float(found.sum() * voxel_ml),
            "dice": 2 * overlap / total if full_tumour else None}


def detection(cases: list, threshold: float) -> dict:
    """Sensitivity, specificity and mean PDAC Dice at one volume threshold."""
    positive = [c for c in cases if c["pdac"]]
    negative = [c for c in cases if not c["pdac"]]

    def share(group, flagged):
        return sum((c["volume_ml"] > threshold) == flagged for c in group) / len(group) if group else None

    return {"scans": len(cases), "pdac": len(positive),
            "sensitivity": share(positive, True), "specificity": share(negative, False),
            "mean_dice": float(np.mean([c["dice"] for c in positive])) if positive else None}


def pick_threshold(cases: list) -> float:
    """The volume that best balances sensitivity and specificity."""
    def balance(threshold):
        result = detection(cases, threshold)
        return (result["sensitivity"] or 0) + (result["specificity"] or 0)

    return max(sorted({0.0} | {c["volume_ml"] for c in cases}), key=balance)


def score(out: Path, predictions: Path, cases: dict) -> dict:
    from sklearn.metrics import roc_auc_score

    results = {"val": [], "test": []}
    for study, case in cases.items():
        if case["split"] == "train":
            continue
        labels = "labelsTs" if case["split"] == "test" else "labelsTr"
        prediction = nib.load(predictions / f"{study}.nii.gz")
        truth = np.asarray(nib.load(out / FINE / labels / f"{study}.nii.gz").dataobj)
        meta = json.loads((out / "eval_meta" / f"{study}.json").read_text())
        voxel_ml = float(np.prod(prediction.header.get_zooms()[:3])) / 1000
        row = score_case(np.asarray(prediction.dataobj), truth, meta["full_tumour_voxels"], voxel_ml)
        results[case["split"]].append({**case, **row, "study": study})

    threshold = pick_threshold(results["val"])  # never chosen on the outside hospitals
    summary = {"threshold_ml": threshold}
    groups = {"val": results["val"], "outside": results["test"]}
    for source in sorted(set(OUTSIDE.values())):
        groups[source] = [c for c in results["test"] if c["source"] == source]
    for name, group in groups.items():
        summary[name] = detection(group, threshold)
        if len({c["pdac"] for c in group}) == 2:
            summary[name]["auc"] = float(roc_auc_score(
                [c["pdac"] for c in group], [c["volume_ml"] for c in group]))
    (out / "scores.json").write_text(json.dumps({"summary": summary, "cases": results}))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PANORAMA data for nnU-Net")
    parser.add_argument("step", choices=["split", "prepare", "crop-eval", "score"])
    parser.add_argument("--cases", type=Path, required=True, help="clinical_information.xlsx")
    parser.add_argument("--labels", type=Path, help="clone of DIAGNijmegen/panorama_labels")
    parser.add_argument("--out", type=Path, help="nnU-Net raw data folder")
    parser.add_argument("--batch", type=int, choices=sorted(BATCHES))
    parser.add_argument("--located", type=Path, help="coarse model predictions")
    parser.add_argument("--predictions", type=Path, help="fine model predictions")
    args = parser.parse_args()
    cases = read_cases(args.cases)

    if args.step == "split":
        for split in ("train", "val", "test"):
            group = [c for c in cases.values() if c["split"] == split]
            print(f"{split}: {len(group)} scans, {sum(c['pdac'] for c in group)} with PDAC")
        return
    if args.step == "score":
        score(args.out, args.predictions, cases)
        return

    free = shutil.disk_usage(args.out.parent if not args.out.exists() else args.out).free
    if free < 5 * 2**30:
        raise SystemExit("less than 5 GB free in the output folder")
    if args.step == "prepare":
        def wanted(study):
            # The last file prepare_case writes for this scan
            split = cases[study]["split"]
            name = FINE if split == "train" else COARSE
            labels = "labelsTs" if split == "test" else "labelsTr"
            return not (args.out / name / labels / f"{study}.nii.gz").exists()

        def handle(path, study):
            prepare_case(path, find_label(args.labels, study), study, cases[study]["split"], args.out)
    else:
        def wanted(study):
            return (cases[study]["split"] != "train"
                    and not (args.out / "eval_meta" / f"{study}.json").exists())

        def handle(path, study):
            crop_eval_case(path, find_label(args.labels, study), study, cases[study]["split"],
                           args.located, args.out)

    failures = stream_batch(BATCHES[args.batch], lambda s: s in cases and wanted(s), handle)
    write_dataset_files(args.out, cases)
    if failures:
        raise SystemExit(f"{len(failures)} scans failed; run the same command again")


if __name__ == "__main__":
    main()
