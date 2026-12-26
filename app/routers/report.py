"""
Diagnostic Report API Router
============================
Provides 1-click clinical PDF diagnostic report downloads for patients and physicians.
"""

from pathlib import Path
from typing import Optional
from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import Response

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from app import prediction_store
from src.utils.report_generator import generate_diagnostic_pdf

router = APIRouter(prefix="/api/report", tags=["report"])


@router.get("/download")
async def download_diagnostic_pdf(
    prediction_id: str = Query(..., description="ID returned by /api/predict"),
    patient_id: str = Query(default="PATIENT-001", pattern=r"^[A-Za-z0-9_-]{1,64}$"),
):
    """
    Generate a PDF report for a prediction this server made.
    """
    result = prediction_store.get(prediction_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Prediction not found. Run the analysis again.")

    pdf_bytes = generate_diagnostic_pdf(patient_id=patient_id, **result)

    filename = f"Research_Report_{patient_id}_{result['model_name']}.pdf"
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    return Response(content=pdf_bytes, media_type="application/pdf", headers=headers)
