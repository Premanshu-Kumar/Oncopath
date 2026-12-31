"""
Pydantic v2 Schemas for FastAPI Endpoints
=========================================
Strict validation for health, models, prediction inputs, and diagnostic outputs.
"""

from typing import List, Optional, Dict, Any, Tuple
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """System health and runtime status schema."""
    status: str = Field(default="healthy", description="API operational health status")
    version: str = Field(default="2.0.0", description="Application semantic version")
    loaded_models: List[str] = Field(default_factory=list, description="Currently loaded model backbones")
    gpu_available: bool = Field(default=False, description="Whether GPU accelerator is detected")
    timestamp: str = Field(description="ISO 8601 timestamp of health probe")


class ModelInfo(BaseModel):
    """Metadata schema for available vision backbones."""
    name: str = Field(description="Architecture identifier")
    display_name: str = Field(description="Human readable clinical name")
    input_shape: List[int] = Field(description="Expected input tensor dimensions [H, W, C]")
    is_loaded: bool = Field(description="Whether weights are cached in memory")
    description: str = Field(description="Model clinical purpose and architecture notes")


class ModelListResponse(BaseModel):
    """Available models collection response."""
    default_model: str = Field(description="Default backbone used for classification")
    total_models: int = Field(description="Total registered model architectures")
    models: List[ModelInfo] = Field(description="List of available architectures")


class BoundingBox(BaseModel):
    """Lesion bounding box coordinates [x, y, width, height]."""
    x: int
    y: int
    width: int
    height: int


class PredictionResponse(BaseModel):
    """Outlines for one CT slice. Unvalidated research output."""
    prediction_id: str = Field(description="Unique UUID for this inference request")
    pancreas_found: bool = Field(description="The model outlined some pancreas")
    tumour_found: bool = Field(description="The model outlined a tumour-like area")
    model_used: str = Field(description="Model used for inference")
    inference_time_ms: float = Field(description="Inference execution duration in milliseconds")
    bounding_boxes: List[BoundingBox] = Field(default_factory=list, description="Boxes around tumour-like areas")
    overlay_base64: str = Field(description="PNG of the slice with the outlines drawn on it")


class BatchPredictionItem(BaseModel):
    """One slice of a batch."""
    slice_index: int
    filename: str
    pancreas_found: bool
    tumour_found: bool
    tumour_pixels: int
    rank: int


class BatchPredictionResponse(BaseModel):
    """Batch results, largest tumour-like area first."""
    batch_id: str
    total_slices: int
    flagged_count: int
    slices: List[BatchPredictionItem]
