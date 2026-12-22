"""Standalone FastAPI Playground Server for Testing Pretrained Open-Source UAV/SAR Models.

Run:
    python server.py --port 8767
Open:
    http://127.0.0.1:8767
"""
from __future__ import annotations

import argparse
import base64
import binascii
import io
import sys
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from detector import MODEL_CATALOG, SEADRONESSEE_ONNX, VISDRONE_ONNX, detect_with_model

WEB_DIR = BASE_DIR / "web"
DEMO_IMG = PROJECT_ROOT / "assets" / "scenes" / "flood_aerial_rgb.png"
DEMO_VID = PROJECT_ROOT / "assets" / "scenes" / "flood_uav_demo.mp4"

app = FastAPI(
    title="StormSlice-5G — Open-Source Pretrained UAV/SAR Model Sandbox",
    version="1.0.0",
)


class DetectRequest(BaseModel):
    imageDataUrl: str | None = None
    modelId: str = Field(default="opensource_sar_fusion")
    conf: float = Field(default=0.25, ge=0.05, le=0.95)
    filterWatermark: bool = True
    privacyMask: bool = False


class CompareRequest(BaseModel):
    imageDataUrl: str | None = None
    conf: float = Field(default=0.25, ge=0.05, le=0.95)
    filterWatermark: bool = True
    privacyMask: bool = False


def _load_image(data_url: str | None) -> Image.Image:
    if not data_url:
        if DEMO_IMG.is_file():
            return Image.open(DEMO_IMG).convert("RGB")
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh mẫu mặc định")
    raw_b64 = data_url.split(",", 1)[-1]
    try:
        raw = base64.b64decode(raw_b64, validate=True)
        with Image.open(io.BytesIO(raw)) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    except (binascii.Error, ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Ảnh tải lên không hợp lệ: {exc}") from exc


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return {
        "ok": True,
        "visdroneReady": VISDRONE_ONNX.is_file(),
        "seadronesseeReady": SEADRONESSEE_ONNX.is_file(),
        "models": MODEL_CATALOG,
    }


@app.post("/api/detect")
def api_detect(req: DetectRequest) -> dict[str, Any]:
    im = _load_image(req.imageDataUrl)
    try:
        return detect_with_model(
            im,
            model_id=req.modelId,
            conf=req.conf,
            filter_watermark=req.filterWatermark,
            privacy_mask=req.privacyMask,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/compare")
def api_compare(req: CompareRequest) -> dict[str, Any]:
    im = _load_image(req.imageDataUrl)
    results = []
    for mid in ("opensource_sar_fusion", "visdrone_yolo26s", "seadronessee_yolov8s", "stormslice_sahi"):
        try:
            results.append(
                detect_with_model(
                    im,
                    model_id=mid,
                    conf=req.conf,
                    filter_watermark=req.filterWatermark,
                    privacy_mask=req.privacyMask,
                )
            )
        except Exception as exc:
            results.append({"modelId": mid, "modelTitle": MODEL_CATALOG[mid]["title"], "error": str(exc)})
    return {"ok": True, "results": results}


@app.get("/api/demo-video")
def api_demo_video() -> FileResponse:
    if not DEMO_VID.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy video mẫu")
    return FileResponse(DEMO_VID, media_type="video/mp4", filename="flood_uav_demo.mp4")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


def main() -> None:
    parser = argparse.ArgumentParser(description="Open-Source Pretrained UAV/SAR Model Sandbox")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    print(f"[StormSlice Pretrained Sandbox] Open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
