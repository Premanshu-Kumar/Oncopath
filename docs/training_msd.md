# Training on the MSD Pancreas Set

Data: Medical Segmentation Decathlon, Task07 Pancreas (`Task07_Pancreas.tar`, about 12.3 GB).

Every patient in this set has a tumour. The model learns to tell tumour slices from
non-tumour slices of the same patients. It is not a screening or diagnostic model.

## 1. Prepare the slices

```bash
python scripts/prepare_msd.py
```

This writes `data/msd/processed/{train,val,test}/{Normal,Cancerous}` and `data/msd/manifest.csv`,
with whole patients assigned to one split.

## 2. Train

Set separate folders so the old checkpoints and results are kept.

PowerShell:

```powershell
$env:DATA_DIR="data/msd"
$env:MODELS_DIR="models/msd"
$env:RESULTS_DIR="results/msd"
python scripts/train_quick.py --model resnet50
python scripts/evaluate_model.py --model resnet50
```

Linux or Colab:

```bash
export DATA_DIR=data/msd MODELS_DIR=models/msd RESULTS_DIR=results/msd
python scripts/train_quick.py --model resnet50
python scripts/evaluate_model.py --model resnet50
```

A GPU is strongly recommended. On Colab or Kaggle, upload `data/msd` as a zip, clone the
repository, unzip into it and run the Linux commands.

## 3. Use the model

This classifier is not used by the web app.

## First run: not usable (December 2026)

ResNet50, 5 + 5 epochs, patient-level split, 1328 test slices (963 normal, 365 cancerous).

| Measure | Result |
|---|---|
| Test AUC-ROC | 0.49 (0.5 is chance) |
| Linear probe on frozen ResNet50 features, train / test AUC | 0.81 / 0.52 |

**Do not copy this model into the app.** It does not tell tumour slices from other slices.

The probe suggests that more epochs alone will not help: ImageNet features of a whole
abdominal slice fit the training patients but do not carry over to new ones. A likely
reason, not yet tested, is that the pancreas and tumour cover only a small part of the image.

This run also used reversed labels (`Cancerous = 0`), because Keras sorts class folders by
name. That is fixed now. It does not change the AUC, but the class names in this run's
confusion matrix and report are swapped.

### Follow-up: cropping to the pancreas did not help

The same linear probe was rerun on 160 x 160 pixel crops (of the 512 x 512 slice) centred on the
labelled pancreas and tumour, using the same slices and patient split. The regularisation strength
was chosen on the validation set.

| Input | Train AUC | Val AUC | Test AUC (95% CI, resampling patients) | Mean within-patient test AUC |
|---|---|---|---|---|
| Full slice | 0.81 | 0.54 | 0.52 (0.45 - 0.61) | 0.53 |
| Pancreas crop | 0.79 | 0.51 | 0.55 (0.49 - 0.61) | 0.55 |

Both intervals include 0.5, so neither input shows a reliable signal on new patients. This tested
frozen ImageNet features only, not a network fine-tuned on crops. The crops used the dataset's own
outlines, which the app does not have.

One limit of the labels themselves: every "Normal" slice comes from a patient with a tumour, and
some show effects of the disease such as stents or widened ducts.

## Segmentation model (December 2026)

`scripts/train_segmentation.py` trains a small 2D U-Net (about 2 million parameters) to outline
the pancreas and tumour. It uses the same patient split.

```
python scripts/train_segmentation.py prepare
python scripts/train_segmentation.py train --hours 4
python scripts/train_segmentation.py evaluate
```

First run: CPU only, stopped after 28 epochs when the validation score had not improved for 10.
Tested on every slice of the 42 test patients.

| Measure | Result |
|---|---|
| Pancreas and tumour together, mean Dice per patient | 0.69 |
| Tumour, mean / median Dice per patient | 0.24 / 0.15 |
| Patients with tumour Dice above 0.5 | 8 of 42 |
| Patients whose tumour was missed completely | 14 of 42 |
| Slice-level AUC on the same 1328 slices as the classifier | 0.68 (classifier: 0.49) |

Dice runs from 0 (no overlap with the reference outline) to 1 (exact match).

It finds the pancreas reasonably well and the tumour poorly. **It is not fit for any medical use.**
Every test patient has a tumour, so these numbers say nothing about false alarms in healthy people.

## Stronger model (December 2026)

`scripts/train_segmentation_v2.py` trains a U-Net whose encoder is an ImageNet-pretrained ResNet50
(10.9 million parameters), at 256 x 256 instead of 192 x 192. Patient split and data are unchanged.

```
python scripts/train_segmentation_v2.py prepare
python scripts/train_segmentation_v2.py train --hours 8
python scripts/train_segmentation_v2.py evaluate
python scripts/train_segmentation_v2.py export
```

Trained on CPU for 36 epochs. The best epoch was chosen on validation patients, and both models were
then scored the same way.

| Measure | Small U-Net, val | ResNet50 U-Net, val | Small U-Net, test | ResNet50 U-Net, test |
|---|---|---|---|---|
| Pancreas and tumour together, mean Dice | 0.70 | 0.74 | 0.69 | 0.74 |
| Tumour, mean Dice | 0.28 | 0.40 | 0.24 | 0.31 |
| Tumour, median Dice | 0.17 | 0.43 | 0.15 | 0.33 |
| Patients with tumour Dice above 0.5 | 11 | 18 | 8 | 10 |
| Patients whose tumour was missed completely | 13 | 3 | 14 | 11 |
| Slice-level AUC (tumour area) | 0.68 | 0.74 | 0.67 | 0.71 |

Each split has 42 patients. The gain is smaller on test than on validation, partly because
validation picked the epoch. **The model is still not fit for any medical use**, and every patient
has a tumour, so false alarms in healthy people are unmeasured.

### Use in the web app

The app serves the ResNet50 model as TensorFlow Lite with 8-bit weights
(`models/pancreas_unet.tflite`, 11 MB), so that it fits a 512 MB server. Measured on Windows, one
prediction peaked at about 450 MB, against about 620 MB for the full Keras model. The compressed
model scored the same: tumour mean Dice 0.40 on validation and 0.31 on test.

A slice is flagged when at least 13 pixels, at 256 x 256, are labelled tumour. The number gave the
best balance of sensitivity and specificity on validation patients (0.64 and 0.75). On the 1328
labelled test slices it gave sensitivity 0.60 and specificity 0.76. The small U-Net gave 0.49 and
0.82, so the new model finds more tumour slices and also raises more false alarms.
