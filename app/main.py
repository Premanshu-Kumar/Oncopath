"""
FastAPI Web Application — Cancer Detection System
====================================================
Serves a premium dark-themed web interface for uploading
medical images and receiving cancer classification predictions.
"""

import os
import uuid
import shutil
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

import config
from src.models.segmentation import MODEL_NAME, SIZE, PancreasSegmenter

# =============================================================================
# Global model cache
# =============================================================================
_loaded_models = {}

APP_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = APP_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def model_path() -> Path:
    return config.MODELS_DIR / f"{MODEL_NAME}.tflite"


def get_model():
    """Load the segmentation model on first use. Returns None if it cannot be loaded."""
    if MODEL_NAME not in _loaded_models and model_path().exists():
        try:
            _loaded_models[MODEL_NAME] = PancreasSegmenter(model_path())
        except Exception as e:
            print(f"  ⚠ Could not load {MODEL_NAME}: {e}")
    return _loaded_models.get(MODEL_NAME)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Fast, low-memory startup with on-demand model loading."""
    print("\n🔬 Cancer Detection System — Starting up...")

    if model_path().exists():
        print(f"  ✓ Model available (loaded on first use): {MODEL_NAME}")
    else:
        print(f"  ⚠ Model not found: {model_path()}")

    yield

    # Cleanup uploads and model references on shutdown
    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    _loaded_models.clear()
    print("\n🔬 Cancer Detection System — Shut down.")


# =============================================================================
# FastAPI App
# =============================================================================
app = FastAPI(
    title="Cancer Detection System",
    description="Research demo: pancreas and tumour outlining on CT slices",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files & templates removed for Next.js integration


# =============================================================================
# Routes
# =============================================================================
from datetime import datetime, timezone
from app.schemas import HealthResponse, ModelListResponse, ModelInfo


@app.get("/api/health", response_model=HealthResponse, tags=["system"])
async def api_health():
    """System health check and loaded model diagnostic probe."""
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        has_gpu = len(gpus) > 0
    except Exception:
        has_gpu = False

    return HealthResponse(
        status="healthy",
        version="2.0.0",
        loaded_models=[MODEL_NAME] if model_path().exists() else [],
        gpu_available=has_gpu,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/api/models", response_model=ModelListResponse, tags=["models"])
async def api_models():
    """Describe the model the app serves."""
    model = ModelInfo(
        name=MODEL_NAME,
        display_name="Pancreas U-Net",
        input_shape=[SIZE, SIZE, 1],
        is_loaded=model_path().exists(),
        description="ResNet50 U-Net that outlines the pancreas and tumour-like areas",
    )
    return ModelListResponse(default_model=MODEL_NAME, total_models=1, models=[model])


# Import and include the prediction and report routers
from app.routers.predict import router as predict_api_router
from app.routers.report import router as report_router

app.include_router(predict_api_router)
app.include_router(report_router)

# Mount Next.js static build if it exists
from fastapi.staticfiles import StaticFiles
frontend_build_path = APP_DIR.parent / "pancreatic-frontend" / "out"
if frontend_build_path.exists():
    app.mount("/", StaticFiles(directory=str(frontend_build_path), html=True), name="frontend")


# =============================================================================
# CLI entry point
# =============================================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=config.APP_HOST,
        port=config.APP_PORT,
        reload=True,
    )
