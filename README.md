# 🔬 Pancreatic Cancer Detection Using Transfer Learning & Explainable AI (XAI)

[![CI/CD Pipeline](https://github.com/Premanshu-Kumar/Pancreatic-Cancer-Detection-Using-Transfer-Learning/actions/workflows/ci.yml/badge.svg)](https://github.com/Premanshu-Kumar/Pancreatic-Cancer-Detection-Using-Transfer-Learning/actions/workflows/ci.yml)
[![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=flat&logo=docker&logoColor=white)](Dockerfile)
[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)

> **An educational project that applies transfer learning and Grad-CAM to image classification, with a FastAPI backend and a Next.js frontend.**

---

> ⚠️ **This model cannot detect pancreatic cancer.** It was not trained on labelled pancreas scans, and the web app's predictions are meaningless. It is not a medical device and must not be used for diagnosis, triage or treatment.

---

## 📌 Current Status

The application pipeline runs end to end. The model and dataset do not work for the stated medical task:

- **Data:** `data/processed` holds hand, chest and head images plus computer-generated patterns. It has no labelled pancreas cancer scans.
- **Preprocessing mismatch:** training used ResNet `preprocess_input`, but the web app scales pixels by `/255`. In a test of 310 images, the app's scaling gave "Cancerous" for every one.
- **Leakage:** 70 images are identical between the validation and test sets, and images were split individually, not by patient.
- **Heatmaps:** when the quantized `.tflite` model is present, the app loads it and returns no Grad-CAM heatmap.
- **Lesion boxes:** they are computed at heatmap resolution and not scaled to the image.

---

## 🏛️ System Architecture

```mermaid
flowchart LR
    IMG["PNG / JPEG upload"] --> SEC["Signature and size check"]
    SEC --> PRE["Resize and /255 scaling"]
    PRE --> MODEL["ResNet50 (Keras or TFLite)"]
    MODEL --> OUT["Probability"]
    MODEL --> CAM["Grad-CAM++ (Keras only)"]
    OUT & CAM --> UI["Next.js interface"]
    OUT --> PDF["PDF report"]
```

---

## 📊 Recorded Results

Only ResNet50 has been trained. These are the figures in [`results/resnet50_test_metrics.json`](results/resnet50_test_metrics.json), from 310 test images at a 0.5 threshold:

| Accuracy | Sensitivity | Specificity | F1-Score | ROC-AUC |
| :---: | :---: | :---: | :---: | :---: |
| 77.1% | 73.5% | 80.6% | 0.763 | 0.889 |

**Do not read these as cancer detection performance.** They come from the unrelated and synthetic images described above, and a later re-run of the saved checkpoint did not reproduce them. See [`results/README.md`](results/README.md).

VGG16, InceptionV3, EfficientNetV2 and ConvNeXt are implemented in code but have no trained weights or results.

---

## ✨ What Is Implemented

- Two-phase transfer learning (frozen backbone, then fine-tuning). The default loss is binary cross-entropy.
- Grad-CAM and Grad-CAM++ for Keras models.
- Upload checks on file signature and size.
- Single-image and batch prediction endpoints.
- PDF report built from the values passed in the request URL. It does not verify that they came from a prediction.
- HU windowing, CLAHE and patient-level splitting utilities in `src/data`. The web app and the recorded training run do not use them.
- Multi-stage Dockerfile running as an unprivileged user, and a GitHub Actions workflow.

---

## 📁 Repository Structure

```
.
├── app/                   # FastAPI application and API routers
├── pancreatic-frontend/   # Next.js interface
├── src/                   # Data, model, training, evaluation and utility code
├── scripts/               # Training, evaluation and dataset CLI tools
├── tests/                 # Pytest suite
├── data/                  # Images and split manifests
├── models/                # Model checkpoints (Git LFS)
├── results/               # Recorded metrics and plots
├── docs/                  # Architecture and data pipeline notes
├── config.py              # Environment-aware configuration
└── Dockerfile
```

---

## ⚡ Quick Start & Installation

### Option 1: Local Development Environment

```bash
# 1. Clone repository
git clone https://github.com/Premanshu-Kumar/Pancreatic-Cancer-Detection-Using-Transfer-Learning.git
cd Pancreatic-Cancer-Detection-Using-Transfer-Learning

# 2. Create virtual environment
python -m venv .venv

# Active virtual environment:
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 3. Install dependencies in editable mode
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e .

# 4. Copy environment configuration
cp .env.example .env

# 5. Launch FastAPI development server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
API documentation is at `http://localhost:8000/docs`.

For the interface, run the frontend in a second terminal:

```powershell
cd pancreatic-frontend
npm install
$env:NEXT_PUBLIC_API_URL="http://localhost:8000"
npm run dev
```

---

### Option 2: Docker & Docker Compose

Deploy the containerized service locally with external volume mounting for persistent checkpoints:

```bash
# Build and run the containerized application
docker compose up --build -d

# Check service logs and healthcheck status
docker compose logs -f
```
Service will be live at `http://localhost:8000` (Healthcheck endpoint: `http://localhost:8000/api/health`).

---

---

### Option 3: Cloud Deployment (Hugging Face Spaces)

This repository is pre-configured for Docker-based deployment on **Hugging Face Spaces**:
1. Create a new Space on [Hugging Face](https://huggingface.co/new-space) and select **Docker** as the SDK.
2. Link this GitHub repository or push directly to the Hugging Face Space Git remote.
3. The multi-stage `Dockerfile` will automatically bind to port `7860` via the `$PORT` environment variable.

---

### Option 4: Cloud Deployment (Render)

This repository includes a native **Render Blueprint (`render.yaml`)** for 1-click deployment:

#### Method A: 1-Click Blueprint (Recommended)
1. Go to the [Render Dashboard](https://dashboard.render.com).
2. Click **New +** > **Blueprint**.
3. Connect your GitHub repository: `Premanshu-Kumar/Pancreatic-Cancer-Detection-Using-Transfer-Learning`.
4. Render will automatically detect [`render.yaml`](render.yaml) and configure the Docker runtime, healthcheck, and port `10000`.
5. Click **Apply** to deploy.

#### Method B: Manual Web Service
1. In [Render Dashboard](https://dashboard.render.com), click **New +** > **Web Service**.
2. Select **Build and deploy from a Git repository** and pick your repo.
3. Choose **Docker** as the environment and specify `./Dockerfile`.
4. Set Health Check Path to `/api/health`.
5. Click **Deploy Web Service**.

---

## 🧪 Testing & Quality Assurance

Run the comprehensive unit, path integrity, and integration test suite:

```bash
# Run the test suite
pytest

# Run with test coverage reporting
pytest --cov=src --cov=app tests/
```

---

## 📡 REST API Reference

The FastAPI service generates interactive OpenAPI documentation accessible at `http://localhost:8000/docs`.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, loaded models and GPU availability |
| `GET` | `/api/models` | List registered backbones (only ResNet50 has weights) |
| `POST` | `/api/predict` | Single image inference |
| `POST` | `/api/predict/batch` | Multiple images, sorted by model score |
| `GET` | `/api/report/download` | PDF report from query parameters |

---

## 📖 Citation

If you reuse this code, please cite:

```bibtex
@software{kumar2026pancreatic,
  author = {Kumar, Premanshu},
  title = {Pancreatic Cancer Detection Using Transfer Learning and Explainable AI},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/Premanshu-Kumar/Pancreatic-Cancer-Detection-Using-Transfer-Learning}}
}
```

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for complete details.
