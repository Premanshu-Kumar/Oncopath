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

### Use in the web app

The app serves the best model (saved without optimiser state) as `models/pancreas_unet.keras`.
A slice is flagged when at least 2 pixels, at 192 x 192, are labelled tumour. The number was chosen
on validation patients (sensitivity 0.49, specificity 0.84). On the 1328 labelled test slices it
gave sensitivity 0.49 and specificity 0.82.
