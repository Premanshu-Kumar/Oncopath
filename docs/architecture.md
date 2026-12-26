# 🏛️ Pancreatic Cancer Clinical Decision Support System: System Architecture

> **Comprehensive End-to-End System Architecture Specification**  
> Pancreatic Cancer Detection Using Transfer Learning & Explainable AI (XAI)

---

## 📌 1. High-Level System Architecture

> **Status:** this is an educational project. The model cannot detect pancreatic cancer; see the [README](../README.md#-current-status).

The system is a FastAPI service with a Next.js interface around an image classifier.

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

## 🔬 2. Components

- **Upload checks** (`app/security.py`): file signature and size are checked after the upload is read. DICOM signatures pass the check, but DICOM files cannot be decoded.
- **Inference** (`app/routers/predict.py`): images are resized and divided by 255. This does not match the ResNet `preprocess_input` used in training.
- **Models** (`src/models`): a factory registers several backbones. Only ResNet50 has trained weights.
- **Training** (`src/training`): frozen-backbone phase, then fine-tuning, with binary cross-entropy by default.
- **Explainability** (`src/utils/gradcam.py`): Grad-CAM++ for Keras models. Lesion boxes are not scaled to image coordinates.
- **Reports** (`src/utils/report_generator.py`): PDF built from request parameters, without verification.
- **Not used in inference:** HU windowing, CLAHE and patient-level splitting exist in `src/data` as utilities.

---

## 🚀 3. Containerization & Deployment Architecture

```
                                         [Client Browser]       
                                                │
                                                ▼ Port 8000 / 7860
                                   ┌─────────────────────────┐
                                   │   Docker Container      │
                                   │  ┌───────────────────┐  │
                                   │  │ Uvicorn / FastAPI │  │
                                   │  └─────────┬─────────┘  │
                                   │            │            │
                                   │  ┌─────────▼─────────┐  │
                                   │  │  App Lifespan &   │  │
                                   │  │   Model Cache     │  │
                                   │  └─────────┬─────────┘  │
                                   │            │            │
┌───────────────────────┐          │  ┌─────────▼─────────┐  │
│  Host Mounted Storage │          │  │ TensorFlow Engine │  │
│  • ./models (ro)      ├──────────┼─>│ (CPU / CUDA FP16) │  │
│  • ./data   (ro)      │ (Volume) │  └───────────────────┘  │
│  • ./results (rw)     │          └─────────────────────────┘
└───────────────────────┘
```

- **Multi-Stage Dockerfile**:
  - Stage 1 (`builder`): Compiles wheels, installs C++ dependencies, and caches `requirements.txt`.
  - Stage 2 (`runner`): Minimal `python:3.11-slim` runtime containing only necessary shared object libraries (`libgl1`, `libglib2.0-0`), running under an unprivileged `appuser`.
- **Hugging Face Spaces Compatibility**: Configured to serve on environment `$PORT` (defaults to 8000, easily overrides to 7860).
