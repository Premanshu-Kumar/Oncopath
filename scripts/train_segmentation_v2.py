"""
Stronger pancreas and tumour model: a U-Net with an ImageNet-pretrained ResNet50 encoder.

Same data and patient split as train_segmentation.py, at 256 x 256 instead of 192 x 192.
The input is still one grey channel scaled to 0..1; the conversion ResNet50 expects
happens inside the model. The best model is chosen by the mean Dice per validation patient.

Usage:
    python scripts/train_segmentation_v2.py prepare
    python scripts/train_segmentation_v2.py train --hours 8 [--resume]
    python scripts/train_segmentation_v2.py evaluate [--model path]
    python scripts/train_segmentation_v2.py export   # write the file the app serves
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.train_segmentation as v1
from scripts.prepare_msd import PANCREAS, TUMOUR, slice_label
from src.models.segmentation import LiteModel

SIZE = 256
CACHE = ROOT / "data" / "msd" / "seg256"
MODELS = ROOT / "models" / "msd"
RESULTS = ROOT / "results" / "msd"
APP_MODEL = ROOT / "models" / "pancreas_unet.tflite"
BGR_MEANS = [103.939, 116.779, 123.68]


def build_model(weights: str = "imagenet"):
    """ResNet50 up to its fourth stage, with a small decoder back to full size."""
    import tensorflow as tf
    from tensorflow.keras import layers

    inputs = tf.keras.Input((SIZE, SIZE, 1))
    # One grey channel in 0..1 -> three mean-subtracted 0..255 channels
    to_rgb = layers.Conv2D(3, 1, name="to_resnet", trainable=False)
    converted = to_rgb(inputs)
    to_rgb.set_weights([np.full((1, 1, 1, 3), 255.0), -np.array(BGR_MEANS)])
    encoder = tf.keras.applications.ResNet50(include_top=False, weights=None, input_tensor=converted)
    if weights:
        # Keras cannot load its weight file into a graph with an extra layer, so copy by name
        pretrained = tf.keras.applications.ResNet50(include_top=False, weights=weights)
        for layer in pretrained.layers:
            if layer.get_weights():
                encoder.get_layer(layer.name).set_weights(layer.get_weights())

    for layer in encoder.layers:
        # Keep the early filters and all batch statistics as pretrained
        if layer.name.startswith(("conv1", "conv2")) or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    def block(x, filters):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        return x

    x = encoder.get_layer("conv4_block6_out").output
    for name, filters in (("conv3_block4_out", 128), ("conv2_block3_out", 64), ("conv1_relu", 48)):
        x = layers.UpSampling2D(interpolation="bilinear")(x)
        x = block(layers.Concatenate()([x, encoder.get_layer(name).output]), filters)
    x = layers.UpSampling2D(interpolation="bilinear")(x)
    x = block(layers.Concatenate()([x, inputs]), 24)
    return tf.keras.Model(inputs, layers.Conv2D(3, 1, activation="softmax")(x))


def use_v2_size() -> None:
    """Point the helpers shared with train_segmentation.py at this size and cache."""
    v1.SIZE = SIZE
    v1.CACHE = CACHE


def prepare() -> None:
    use_v2_size()
    CACHE.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for split in ("train", "val"):
        images, masks, counts = [], [], []
        for n, patient in enumerate(v1.splits()[split], 1):
            x, y = v1.load_patient(patient)
            organ = np.flatnonzero(y.any(axis=(1, 2)))
            empty = np.flatnonzero(~y.any(axis=(1, 2)))
            extra = 20 if split == "train" else 10
            keep = np.sort(np.concatenate([organ, rng.choice(empty, min(extra, len(empty)), replace=False)]))
            images.append(x[keep])
            masks.append(y[keep])
            counts.append(len(keep))
            print(f"{split} {n} {patient}: {len(keep)} slices", flush=True)
        np.save(CACHE / f"{split}_images.npy", np.concatenate(images))
        np.save(CACHE / f"{split}_masks.npy", np.concatenate(masks))
        np.save(CACHE / f"{split}_counts.npy", np.array(counts))


def patient_scores(predicted: np.ndarray, truth: np.ndarray, counts) -> tuple:
    """Mean organ and tumour Dice over patients stored back to back."""
    organ, tumour, start = [], [], 0
    for count in counts:
        p, t = predicted[start:start + count], truth[start:start + count]
        organ.append(v1.dice(t > 0, p > 0))
        tumour.append(v1.dice(t == TUMOUR, p == TUMOUR))
        start += count
    return float(np.mean(organ)), float(np.mean(tumour))


def predict_classes(model, images: np.ndarray) -> np.ndarray:
    """Predicted class per pixel, without keeping every probability in memory."""
    return np.concatenate([v1.predict(model, images[i:i + 64]).argmax(-1).astype(np.uint8)
                           for i in range(0, len(images), 64)])


def train(hours: float, epochs: int = 36, batch_size: int = 12, per_epoch: int = 2400,
          resume: bool = False) -> None:
    import tensorflow as tf

    use_v2_size()
    images, masks = np.load(CACHE / "train_images.npy"), np.load(CACHE / "train_masks.npy")
    val_images, val_masks = np.load(CACHE / "val_images.npy"), np.load(CACHE / "val_masks.npy")
    val_counts = np.load(CACHE / "val_counts.npy")
    has_tumour = (masks == TUMOUR).any(axis=(1, 2))
    has_organ = masks.any(axis=(1, 2))
    groups = [np.flatnonzero(has_tumour), np.flatnonzero(~has_tumour & has_organ), np.flatnonzero(~has_organ)]
    shares = [0.5, 0.3, 0.2]

    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    last, best_path = MODELS / "unet_v2_last.keras", MODELS / "unet_v2_best.keras"
    history_path = RESULTS / "unet_v2_history.json"
    history = json.loads(history_path.read_text()) if resume else []
    first = len(history) + 1
    best = max([(h["val_organ_dice"] + 2 * h["val_tumour_dice"]) / 3 for h in history], default=-1.0)

    tf.keras.utils.set_random_seed(42 + first)
    rng = np.random.default_rng(42 + first)
    if resume:
        model = tf.keras.models.load_model(last, compile=False)
    else:
        model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-4, clipnorm=1.0), loss=v1.loss_fn)

    start = time.time()
    for epoch in range(first, epochs + 1):
        epoch_start = time.time()
        # Warm up for one epoch, then cosine decay
        rate = 1e-4 if epoch == 1 else 3e-4 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (epoch - 2) / (epochs - 1))))
        model.optimizer.learning_rate.assign(rate)
        order = np.concatenate([rng.choice(g, int(per_epoch * s)) for g, s in zip(groups, shares)])
        rng.shuffle(order)
        losses = []
        for i in range(0, len(order) - batch_size + 1, batch_size):
            pairs = [v1.augment(images[j], masks[j], rng) for j in order[i:i + batch_size]]
            x = np.stack([p[0] for p in pairs])[..., None].astype(np.float32)
            y = np.stack([p[1] for p in pairs])
            losses.append(float(model.train_on_batch(x, y, return_dict=True)["loss"]))

        organ, tumour = patient_scores(predict_classes(model, val_images), val_masks, val_counts)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)),
                        "val_organ_dice": organ, "val_tumour_dice": tumour})
        history_path.write_text(json.dumps(history, indent=2))
        model.save(last)
        score = (organ + 2 * tumour) / 3
        improved = score > best
        if improved:
            best = score
            model.save(best_path)
        took = time.time() - epoch_start
        print(f"EPOCH {epoch} loss={history[-1]['loss']:.3f} organ={organ:.3f} tumour={tumour:.3f} "
              f"{took / 60:.1f}min{' *' if improved else ''}", flush=True)
        if time.time() - start + took > hours * 3600:
            break


def evaluate(split: str = "test", model_path: Path = None) -> dict:
    """Score a saved model on every slice of every patient in one split."""
    import tensorflow as tf
    from sklearn.metrics import roc_auc_score

    model_path = model_path or MODELS / "unet_v2_best.keras"
    if model_path.suffix == ".tflite":
        model = LiteModel(model_path)
    else:
        model = tf.keras.models.load_model(model_path, compile=False)
    size = model.input_shape[1]
    v1.SIZE = size
    patients, labels, areas = [], [], []
    for n, patient in enumerate(v1.splits()[split], 1):
        images, masks = v1.load_patient(patient)
        predicted = predict_classes(model, images)
        for z in range(len(images)):
            label = slice_label(cv2.resize(masks[z], (v1.CROP, v1.CROP), interpolation=cv2.INTER_NEAREST))
            if label is not None:
                labels.append(label == "Cancerous")
                # Tumour area as a share of the image, so different sizes compare
                areas.append(float((predicted[z] == TUMOUR).mean()))
        patients.append({
            "patient": patient,
            "organ_dice": v1.dice(masks > 0, predicted > 0),
            "tumour_dice": v1.dice(masks == TUMOUR, predicted == TUMOUR),
            "tumour_found": bool(np.logical_and(masks == TUMOUR, predicted == TUMOUR).any()),
        })
        print(f"{split} {n} {patient} organ={patients[-1]['organ_dice']:.3f} "
              f"tumour={patients[-1]['tumour_dice']:.3f}", flush=True)

    tumour = [p["tumour_dice"] for p in patients]
    summary = {
        "model": model_path.name,
        "split": split,
        "mean_organ_dice": float(np.mean([p["organ_dice"] for p in patients])),
        "mean_tumour_dice": float(np.mean(tumour)),
        "median_tumour_dice": float(np.median(tumour)),
        "tumour_dice_over_half": int(sum(d > 0.5 for d in tumour)),
        "tumour_dice_zero": int(sum(d == 0 for d in tumour)),
        "slice_auc": float(roc_auc_score(labels, areas)),
        "labels": [bool(v) for v in labels],
        "areas": areas,
        "patients": patients,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{model_path.stem}_{split}.json").write_text(json.dumps(summary))
    print("SUMMARY", {k: v for k, v in summary.items() if k not in ("patients", "labels", "areas")}, flush=True)
    return summary


def export(model_path: Path = None, target: Path = APP_MODEL) -> None:
    """Save a trained model as TensorFlow Lite with 8-bit weights, for low-memory serving."""
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path or MODELS / "unet_v2_best.keras", compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    target.write_bytes(converter.convert())
    print(f"Saved {target} ({target.stat().st_size / 2**20:.0f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="ResNet50 U-Net for pancreas and tumour")
    parser.add_argument("step", choices=["prepare", "train", "evaluate", "export"])
    parser.add_argument("--hours", type=float, default=8.0, help="training time limit")
    parser.add_argument("--resume", action="store_true", help="continue from the last saved model")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--model", type=Path, help="model to evaluate or export")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare()
    elif args.step == "train":
        train(args.hours, resume=args.resume)
    elif args.step == "export":
        export(args.model)
    else:
        evaluate(args.split, args.model)


if __name__ == "__main__":
    main()
