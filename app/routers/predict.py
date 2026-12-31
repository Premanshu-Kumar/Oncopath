"""
Prediction API Router
=====================
Outlines the pancreas and any tumour-like area on uploaded CT slices.
"""

import base64
import io
import sys
import time
import uuid
from pathlib import Path
from typing import List

import numpy as np
from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from app import prediction_store
from app.schemas import PredictionResponse, BoundingBox, BatchPredictionResponse, BatchPredictionItem
from app.security import validate_image_payload
from src.models.segmentation import MODEL_NAME, overlay, tumour_boxes

router = APIRouter(prefix="/api/predict", tags=["prediction"])


def _get_model():
    from app.main import get_model

    model = get_model()
    if model is None:
        raise HTTPException(status_code=404, detail="Model weights not found. Please train the model first.")
    return model


def _read_image(contents: bytes, filename: str) -> np.ndarray:
    validate_image_payload(contents, filename=filename)
    try:
        return np.array(Image.open(io.BytesIO(contents)).convert("RGB"))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")


@router.post("", response_model=PredictionResponse)
async def api_predict_image(file: UploadFile = File(..., description="Abdominal CT slice image (PNG/JPEG)")):
    """Outline one CT slice."""
    start = time.perf_counter()
    image = _read_image(await file.read(), file.filename)
    result = _get_model().predict(image)

    buffered = io.BytesIO()
    Image.fromarray(overlay(image, result["mask"])).save(buffered, format="PNG")

    prediction_id = str(uuid.uuid4())
    prediction_store.save(prediction_id, {
        "pancreas_found": result["pancreas_found"],
        "tumour_found": result["tumour_found"],
        "model_name": MODEL_NAME,
    })

    return PredictionResponse(
        prediction_id=prediction_id,
        pancreas_found=result["pancreas_found"],
        tumour_found=result["tumour_found"],
        model_used=MODEL_NAME,
        inference_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
        bounding_boxes=[BoundingBox(x=x, y=y, width=w, height=h)
                        for x, y, w, h in tumour_boxes(result["mask"])],
        overlay_base64=base64.b64encode(buffered.getvalue()).decode("utf-8"),
    )


@router.post("/batch", response_model=BatchPredictionResponse)
async def api_predict_batch(files: List[UploadFile] = File(..., description="CT slices to analyze")):
    """Outline several slices, listing those with the largest tumour-like area first."""
    model = _get_model()
    slices = []
    for index, f in enumerate(files, 1):
        try:
            result = model.predict(_read_image(await f.read(), f.filename))
        except HTTPException:
            continue
        slices.append({
            "slice_index": index,
            "filename": f.filename or f"slice_{index}.png",
            "pancreas_found": result["pancreas_found"],
            "tumour_found": result["tumour_found"],
            "tumour_pixels": result["tumour_pixels"],
        })

    slices.sort(key=lambda s: s["tumour_pixels"], reverse=True)
    return BatchPredictionResponse(
        batch_id=str(uuid.uuid4()),
        total_slices=len(slices),
        flagged_count=sum(s["tumour_found"] for s in slices),
        slices=[BatchPredictionItem(rank=rank, **s) for rank, s in enumerate(slices, 1)],
    )
