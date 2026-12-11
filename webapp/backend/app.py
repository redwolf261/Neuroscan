"""
FastAPI Backend Application for NeuroScan 3D Web Frontend.
"""

import os
import io
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import nibabel as nib
from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from inference_engine import NeuroScanEngine

app = FastAPI(title="NeuroScan 3D - Clinical AI Segmentation", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize engine globally
engine = NeuroScanEngine()

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    with open(index_file, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/api/status")
async def get_status():
    import torch
    return {
        "status": "online",
        "device": engine.device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "model_loaded": engine.model is not None,
        "mrd_loaded": engine.mrd_weights is not None,
        "active_subject": engine.loaded_subject,
        "has_active_volume": engine.current_volume is not None
    }


@app.get("/api/demo_cases")
async def get_demo_cases():
    return engine.list_demo_cases()


@app.post("/api/predict/demo/{subject_id}")
async def predict_demo(subject_id: str):
    try:
        stats = engine.load_demo_subject(subject_id)
        return {"success": True, "stats": stats}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict/upload")
async def predict_upload(files: List[UploadFile] = File(...)):
    """Accepts 1 to 4 .nii / .nii.gz files for multimodal inference."""
    try:
        file_dict = {}
        for upload in files:
            contents = await upload.read()
            file_dict[upload.filename] = contents

        if not file_dict:
            raise HTTPException(status_code=400, detail="No valid NIfTI files received")

        stats = engine.load_uploaded_files(file_dict)
        return {"success": True, "stats": stats}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/slice")
async def get_slice(
    slice_idx: int = Query(64, ge=0),
    plane: str = Query("axial", pattern="^(axial|coronal|sagittal)$"),
    modality: str = Query("t1c", pattern="^(t1c|t1n|t2f|t2w)$"),
    model_mode: str = Query("b3", pattern="^(b0|b3|gt)$"),
    layers: Optional[str] = Query("ET,TC,WT"),
    opacity: float = Query(0.55, ge=0.0, le=1.0),
    brightness: float = Query(1.0, ge=0.2, le=2.0),
    contrast: float = Query(1.0, ge=0.2, le=2.0)
):
    try:
        active_layers = [l.strip() for l in layers.split(",") if l.strip()] if layers else []
        b64_img = engine.get_slice_image(
            slice_idx=slice_idx,
            plane=plane,
            modality=modality,
            model_mode=model_mode,
            layers=active_layers,
            opacity=opacity,
            brightness=brightness,
            contrast=contrast
        )
        return {"success": True, "image": b64_img, "slice_idx": slice_idx, "plane": plane}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/export")
async def export_prediction(model_mode: str = Query("b3")):
    """Exports predicted segmentation volume as compressed NIfTI (.nii.gz)."""
    if engine.current_volume is None:
        raise HTTPException(status_code=400, detail="No active volume")

    pred_vol = engine.current_pred_b3 if model_mode == "b3" else engine.current_pred_b0
    if pred_vol is None:
        raise HTTPException(status_code=400, detail="No prediction computed")

    # Construct discrete multi-class label volume:
    # 0 = BG, 1 = Necrotic/Non-enhancing (TC and not ET), 2 = Edema (WT and not TC), 3 = Enhancing Tumor (ET)
    et = (pred_vol[0] > 0.5)
    tc = (pred_vol[1] > 0.5)
    wt = (pred_vol[2] > 0.5)

    discrete_label = np.zeros(pred_vol.shape[1:], dtype=np.uint8)
    discrete_label[wt] = 2   # Edema
    discrete_label[tc] = 1   # Necrotic / Non-enhancing
    discrete_label[et] = 3   # Enhancing tumor

    # Create NIfTI
    nii = nib.Nifti1Image(discrete_label, affine=np.eye(4))
    buf = io.BytesIO()
    
    # Save to tempfile and stream bytes
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tmp:
        tmp_name = tmp.name
    
    nib.save(nii, tmp_name)
    with open(tmp_name, "rb") as f:
        data = f.read()
    os.unlink(tmp_name)

    filename = f"neuroscan_{engine.loaded_subject or 'scan'}_{model_mode}_seg.nii.gz"
    return Response(
        content=data,
        media_type="application/gzip",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )
