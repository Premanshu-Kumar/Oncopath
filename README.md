# 🔬 Pancreatic Cancer Detection Using Transfer Learning & Explainable AI (XAI)

[![CI/CD Pipeline](https://github.com/Premanshu-Kumar/Pancreatic-Cancer-Detection-Using-Transfer-Learning/actions/workflows/ci.yml/badge.svg)](https://github.com/Premanshu-Kumar/Pancreatic-Cancer-Detection-Using-Transfer-Learning/actions/workflows/ci.yml)
[![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=flat&logo=docker&logoColor=white)](Dockerfile)
[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)

> **An educational project that outlines the pancreas and tumour-like areas on CT slices, with a FastAPI backend and a Next.js frontend.**

---

> ⚠️ **Not a medical device.** The model misses about 4 in 10 tumour slices. Do not use it for diagnosis, triage or treatment.

---

## 📌 Current Status

- **App model:** a 2D U-Net with a ResNet50 encoder (`models/pancreas_unet.tflite`) trained on the Medical Segmentation Decathlon pancreas set, with patients kept separate between training, validation and test.
- **Input:** one full axial abdominal CT slice in a soft-tissue window, displayed the usual way. Other images give meaningless output.
- **Limit:** every patient in the dataset has a tumour, so the false-alarm rate in healthy people is unknown.

---

## 🏛️ System Architecture

```mermaid
flowchart LR
    IMG["PNG / JPEG upload"] --> SEC["Signature and size check"]
    SEC --> PRE["Central crop, resize to 256 px"]
    PRE --> MODEL["U-Net"]
    MODEL --> OUT["Pancreas and tumour outlines"]
    OUT --> UI["Next.js interface"]
    OUT --> PDF["PDF report"]
```

---

## 📊 Test Results

On the 42 test patients (details in [`docs/training_msd.md`](docs/training_msd.md)):

| Measure | Result |
| :--- | :---: |
| Pancreas and tumour together, mean Dice | 0.74 |
| Tumour, mean Dice | 0.31 |
| Tumour slices flagged by the app | 60% |
| Slices without tumour flagged by mistake | 24% |

The older classifiers in `src/models` are not used by the app. Their recorded figures in
[`results/README.md`](results/README.md) come from unrelated and synthetic images.

---

## ✨ What Is Implemented

- U-Net training and evaluation for pancreas and tumour outlining. The app serves the ResNet50 U-Net from
  `scripts/train_segmentation_v2.py`; `scripts/train_segmentation.py` is the earlier small model.
- Transfer-learning classifiers and Grad-CAM code from the earlier approach (not used by the app).
- Upload checks on file signature and size.
- Single-image and batch prediction endpoints.
- PDF report for a prediction the running server made (kept in memory, lost on restart).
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
| `GET` | `/api/models` | Describe the served model |
| `POST` | `/api/predict` | Single image inference |
| `POST` | `/api/predict/batch` | Multiple images, largest tumour-like area first |
| `GET` | `/api/report/download` | PDF report for a `prediction_id` |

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
