# 🩺 Medical CT Data Pipeline & Quality Control Architecture

> **Status:** these utilities exist in the code, but the current model was not trained with them. The committed images are not labelled pancreas scans, and 70 are identical between the validation and test sets. The CSVs in `data/splits` list placeholder files that do not exist.

---

## 🔬 Core Components

### 1. Pancreas-Specific Hounsfield Unit (HU) Windowing
- **Window Center (Level)**: $+45\text{ HU}$ (soft-tissue pancreatic attenuation)
- **Window Width**: $350\text{ HU}$
- **Attenuation Dynamic Range**: $[-130\text{ HU}, +220\text{ HU}]$
- **Input requirement**: windowing needs raw HU values; it is not meaningful on 8-bit PNG or JPEG images.
- **Normalization**: Linear rescale into $[0.0, 1.0]$ after HU clamping.
- **CLAHE Enhancement**: Contrast-Limited Adaptive Histogram Equalization with clip limit $2.0$ and $(8, 8)$ tile grid applied to highlight hypodense adenocarcinoma margins.

### 2. Patient-Level Group Stratification (`src/data/split_data.py`)
- Grouped by `patient_id` regex pattern to keep matching patients in one split (this depends on filenames that carry real patient IDs).
- Stratification maintains balanced ratios between **Normal** and **Pancreatic Adenocarcinoma** across all three sets ($70\%$ train, $15\%$ val, $15\%$ test).
- Automated generation of reproducible CSV manifests: `train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv`.

### 3. Augmentation (`src/data/augmentation.py`)
- Keras `ImageDataGenerator` with limited rotation and zoom, shifts, shear, brightness changes and horizontal flips.
- Vertical flips are off by default.

### 4. High-Throughput `tf.data` Parallel Pipeline (`src/data/dataset.py`)
- Asynchronous file ingestion via `tf.io.read_file` and non-blocking decoding.
- Parallel processing mapped using `num_parallel_calls=tf.data.AUTOTUNE`.
- GPU memory feeding with `prefetch(buffer_size=tf.data.AUTOTUNE)`.

---

## 🛠️ Usage Instructions

### Verify Dataset Sanity:
```bash
python scripts/validate_dataset.py --data-dir data/ --output results/dataset_validation_report.json
```

### Regenerate Patient-Level Stratified Splits:
```bash
python -m src.data.split_data --data-dir data/ --output-dir data/splits/
```

### Ingest Data in Training:
```python
from src.data.dataset import create_tf_data_pipeline

pipelines = create_tf_data_pipeline(batch_size=32)
train_ds = pipelines["train"]
val_ds = pipelines["val"]
```
