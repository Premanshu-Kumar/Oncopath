"""
Train a small 2D U-Net that outlines the pancreas and tumour (MSD Task07).

Uses the same patient split as prepare_msd.py. Each axial slice is windowed,
oriented, cut to its central 384 x 384 pixels and resized to 192 x 192.
The model is saved by its score on validation patients; test patients are only
used once, after training.

Usage:
    python scripts/train_segmentation.py prepare
    python scripts/train_segmentation.py train --hours 4
    python scripts/train_segmentation.py evaluate
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.prepare_msd import PANCREAS, TUMOUR, WINDOW_MAX, WINDOW_MIN, slice_label, split_patients

SIZE, CROP = 192, 384
VOLUMES = ROOT / "data" / "raw" / "msd" / "extracted"
CACHE = ROOT / "data" / "msd" / "seg"
MODELS = ROOT / "models" / "msd"
RESULTS = ROOT / "results" / "msd"


def fit(plane: np.ndarray, interpolation: int) -> np.ndarray:
    """Orient one RAS slice for display, keep the central CROP pixels and resize."""
    plane = np.rot90(plane)[:, ::-1]
    h, w = plane.shape
    pad_h, pad_w = max(CROP - h, 0), max(CROP - w, 0)
    plane = np.pad(plane, ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)))
    top, left = (plane.shape[0] - CROP) // 2, (plane.shape[1] - CROP) // 2
    patch = np.ascontiguousarray(plane[top:top + CROP, left:left + CROP])
    return cv2.resize(patch, (SIZE, SIZE), interpolation=interpolation)


def load_patient(patient: str):
    """Return (images, masks) for every axial slice of one patient, as uint8."""
    import nibabel as nib

    image = nib.as_closest_canonical(nib.load(VOLUMES / "imagesTr" / f"{patient}.nii.gz"))
    label = nib.as_closest_canonical(nib.load(VOLUMES / "labelsTr" / f"{patient}.nii.gz"))
    voxels = image.get_fdata(dtype=np.float32)
    masks = np.asarray(label.dataobj).astype(np.uint8)
    scaled = (np.clip(voxels, WINDOW_MIN, WINDOW_MAX) - WINDOW_MIN) / (WINDOW_MAX - WINDOW_MIN)
    scaled = np.uint8(scaled * 255)
    depth = range(voxels.shape[2])
    return (np.stack([fit(scaled[:, :, z], cv2.INTER_AREA) for z in depth]),
            np.stack([fit(masks[:, :, z], cv2.INTER_NEAREST) for z in depth]))


def splits() -> dict:
    cases = [p.name[:-len(".nii.gz")] for p in (VOLUMES / "imagesTr").glob("*.nii.gz")]
    return split_patients(cases)


def prepare() -> None:
    """Cache every organ slice, plus up to 10 slices without pancreas per patient."""
    CACHE.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for split in ("train", "val"):
        images, masks = [], []
        for n, patient in enumerate(splits()[split], 1):
            x, y = load_patient(patient)
            organ = np.flatnonzero(y.any(axis=(1, 2)))
            empty = np.flatnonzero(~y.any(axis=(1, 2)))
            keep = np.sort(np.concatenate([organ, rng.choice(empty, min(10, len(empty)), replace=False)]))
            images.append(x[keep])
            masks.append(y[keep])
            print(f"{split} {n} {patient}: {len(keep)} slices", flush=True)
        np.save(CACHE / f"{split}_images.npy", np.concatenate(images))
        np.save(CACHE / f"{split}_masks.npy", np.concatenate(masks))


def build_model(base: int = 16):
    import tensorflow as tf
    from tensorflow.keras import layers

    def block(x, filters):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        return x

    inputs = tf.keras.Input((SIZE, SIZE, 1))
    x, skips = inputs, []
    for level in range(4):
        x = block(x, base * 2 ** level)
        skips.append(x)
        x = layers.MaxPooling2D()(x)
    x = block(x, base * 16)
    for level in reversed(range(4)):
        x = layers.UpSampling2D(interpolation="bilinear")(x)
        x = block(layers.Concatenate()([x, skips[level]]), base * 2 ** level)
    return tf.keras.Model(inputs, layers.Conv2D(3, 1, activation="softmax")(x))


def loss_fn(y_true, y_pred):
    """Cross-entropy plus soft Dice on the pancreas and tumour channels."""
    import tensorflow as tf

    y_true = tf.cast(y_true, tf.int32)
    y_true = tf.reshape(y_true, tf.shape(y_pred)[:3])
    one_hot = tf.one_hot(y_true, 3)
    cross_entropy = -tf.reduce_mean(tf.reduce_sum(one_hot * tf.math.log(y_pred + 1e-7), axis=-1))
    overlap = tf.reduce_sum(one_hot * y_pred, axis=[0, 1, 2])
    total = tf.reduce_sum(one_hot + y_pred, axis=[0, 1, 2])
    dice = (2 * overlap + 1.0) / (total + 1.0)
    return cross_entropy + 1.0 - tf.reduce_mean(dice[1:])


def augment(image: np.ndarray, mask: np.ndarray, rng) -> tuple:
    """Small rotation, scale, shift and brightness changes. No flips."""
    matrix = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), rng.uniform(-12, 12), rng.uniform(0.85, 1.15))
    matrix[:, 2] += rng.uniform(-12, 12, 2)
    image = cv2.warpAffine(image, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(mask, matrix, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    image = np.clip(image.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.uniform(-12, 12), 0, 255)
    return image / 255.0, mask


def dice(truth: np.ndarray, predicted: np.ndarray) -> float:
    total = truth.sum() + predicted.sum()
    return 1.0 if total == 0 else float(2 * np.logical_and(truth, predicted).sum() / total)


def predict(model, images: np.ndarray) -> np.ndarray:
    batches = [model.predict_on_batch(images[i:i + 16, ..., None].astype(np.float32) / 255.0)
               for i in range(0, len(images), 16)]
    return np.concatenate(batches)


def train(hours: float, batch_size: int = 16, per_epoch: int = 3200, resume: bool = False) -> None:
    import tensorflow as tf

    images, masks = np.load(CACHE / "train_images.npy"), np.load(CACHE / "train_masks.npy")
    val_images, val_masks = np.load(CACHE / "val_images.npy"), np.load(CACHE / "val_masks.npy")
    has_tumour = (masks == TUMOUR).any(axis=(1, 2))
    has_organ = masks.any(axis=(1, 2))
    groups = [np.flatnonzero(has_tumour), np.flatnonzero(~has_tumour & has_organ), np.flatnonzero(~has_organ)]
    shares = [0.5, 0.3, 0.2]

    rng = np.random.default_rng(42)
    tf.keras.utils.set_random_seed(42)
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    last, best_path = MODELS / "unet_last.keras", MODELS / "unet_best.keras"
    model = tf.keras.models.load_model(last, compile=False) if resume else build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss_fn)

    history, best, stale, start = [], -1.0, 0, time.time()
    for epoch in range(1, 201):
        epoch_start = time.time()
        order = np.concatenate([rng.choice(g, int(per_epoch * s)) for g, s in zip(groups, shares)])
        rng.shuffle(order)
        losses = []
        for i in range(0, len(order) - batch_size + 1, batch_size):
            pairs = [augment(images[j], masks[j], rng) for j in order[i:i + batch_size]]
            x = np.stack([p[0] for p in pairs])[..., None].astype(np.float32)
            y = np.stack([p[1] for p in pairs])
            losses.append(float(model.train_on_batch(x, y, return_dict=True)["loss"]))

        predicted = predict(model, val_images).argmax(-1)
        organ_dice = dice(val_masks > 0, predicted > 0)
        tumour_dice = dice(val_masks == TUMOUR, predicted == TUMOUR)
        score = (organ_dice + tumour_dice) / 2
        history.append({"epoch": epoch, "loss": float(np.mean(losses)),
                        "val_organ_dice": organ_dice, "val_tumour_dice": tumour_dice})
        (RESULTS / "unet_history.json").write_text(json.dumps(history, indent=2))
        model.save(last)
        improved = score > best + 1e-3
        if improved:
            best, stale = score, 0
            model.save(best_path)
        else:
            stale += 1
        if stale and stale % 4 == 0:
            model.optimizer.learning_rate.assign(float(model.optimizer.learning_rate.numpy()) * 0.5)
        took = time.time() - epoch_start
        print(f"EPOCH {epoch} loss={history[-1]['loss']:.3f} organ={organ_dice:.3f} "
              f"tumour={tumour_dice:.3f} {took / 60:.1f}min{' *' if improved else ''}", flush=True)
        if stale >= 10 or time.time() - start + took > hours * 3600:
            break


def evaluate() -> None:
    """Score the best model on every slice of every test patient."""
    import tensorflow as tf
    from sklearn.metrics import roc_auc_score

    model = tf.keras.models.load_model(MODELS / "unet_best.keras", compile=False)
    patients, labels, scores = [], [], []
    for n, patient in enumerate(splits()["test"], 1):
        images, masks = load_patient(patient)
        probabilities = predict(model, images)
        predicted = probabilities.argmax(-1)
        for z in range(len(images)):
            label = slice_label_small(masks[z])
            if label is not None:
                labels.append(label == "Cancerous")
                scores.append(float(probabilities[z, ..., TUMOUR].sum()))
        patients.append({
            "patient": patient,
            "organ_dice": dice(masks > 0, predicted > 0),
            "tumour_dice": dice(masks == TUMOUR, predicted == TUMOUR),
            "tumour_found": bool(np.logical_and(masks == TUMOUR, predicted == TUMOUR).any()),
        })
        print(f"TEST {n} {patient} organ={patients[-1]['organ_dice']:.3f} "
              f"tumour={patients[-1]['tumour_dice']:.3f}", flush=True)

    summary = {
        "test_patients": len(patients),
        "mean_organ_dice": float(np.mean([p["organ_dice"] for p in patients])),
        "mean_tumour_dice": float(np.mean([p["tumour_dice"] for p in patients])),
        "median_tumour_dice": float(np.median([p["tumour_dice"] for p in patients])),
        "tumours_touched": int(sum(p["tumour_found"] for p in patients)),
        "slice_auc": float(roc_auc_score(labels, scores)),
        "slices": len(labels),
        "patients": patients,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "unet_test_metrics.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", {k: v for k, v in summary.items() if k != "patients"}, flush=True)


def slice_label_small(mask: np.ndarray):
    """slice_label for a resized mask: scale it back so MIN_PIXELS keeps its meaning."""
    scale = CROP // SIZE
    return slice_label(np.repeat(np.repeat(mask, scale, axis=0), scale, axis=1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pancreas and tumour segmentation")
    parser.add_argument("step", choices=["prepare", "train", "evaluate"])
    parser.add_argument("--hours", type=float, default=4.0, help="training time limit")
    parser.add_argument("--resume", action="store_true", help="continue from the last saved model")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare()
    elif args.step == "train":
        train(args.hours, resume=args.resume)
    else:
        evaluate()


if __name__ == "__main__":
    main()
