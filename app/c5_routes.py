"""SS-TXT-2 snapshot receiver & Adaptive Transmission Regulator routes."""
import io
import json
import threading
import time
import zlib
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from core.semantic_scene_v2 import validate, LIMIT

router = APIRouter(tags=["C5 Semantic Scene"])
ROOT = Path(__file__).resolve().parents[1]
SCENES_DIR = ROOT / "AnhMau"
_SCAN_CACHE: dict[tuple[str, bool], dict[str, Any]] = {}
_SCAN_LOCK = threading.Lock()
_FLOODNET_MODEL = None
_YOLO_DETECTOR = None


def _get_scene_analysis(image_name: str, detection_guided: bool) -> dict[str, Any]:
    """Run YOLO + FloodNet (+ optional detection-guided refinement) once per image and cache in RAM."""
    global _FLOODNET_MODEL, _YOLO_DETECTOR
    safe_name = Path(image_name).name
    target = (SCENES_DIR / safe_name).resolve()
    if not target.is_file() or target.parent != SCENES_DIR.resolve():
        raise HTTPException(404, f"Không tìm thấy ảnh mẫu: {safe_name}")
    key = (safe_name, bool(detection_guided))
    with _SCAN_LOCK:
        cached = _SCAN_CACHE.get(key)
        if cached is not None:
            return cached

    import numpy as np
    from PIL import Image, ImageOps
    from core.c5_ai_pipeline import Detector
    from core.c5_floodnet import FloodNetTerrain, MODEL_DIR
    from core.c5_water_refine import detection_guided_seeds, refine_water

    with Image.open(target) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    h, w = rgb.shape[:2]
    s = min(1.0, 1280.0 / max(h, w))
    if s < 1.0:
        rgb = np.asarray(Image.fromarray(rgb).resize((round(w * s), round(h * s)), Image.Resampling.BILINEAR))

    jbuf = io.BytesIO()
    Image.fromarray(rgb).save(jbuf, format="JPEG", quality=90)
    orig_jpeg = jbuf.getvalue()

    with _SCAN_LOCK:
        if _YOLO_DETECTOR is None:
            _YOLO_DETECTOR = Detector("sar_sahi_fusion")
        if _FLOODNET_MODEL is None:
            _FLOODNET_MODEL = FloodNetTerrain(MODEL_DIR / "model.onnx", 0.60, 2)
        det = _YOLO_DETECTOR.predict(rgb)
        baseline = _FLOODNET_MODEL.predict(rgb)

    mask = baseline
    source = "floodnet"
    if detection_guided:
        g = detection_guided_seeds(rgb.shape, baseline, det)
        if g is not None:
            mask, _ = refine_water(rgb, baseline, g[0], g[1], radius=2.1, margin=0.25)
            source = "detection-guided"

    entry = {
        "name": safe_name,
        "rgb": rgb,
        "orig_jpeg": orig_jpeg,
        "detections": det,
        "mask": mask,
        "terrain_source": source,
    }
    with _SCAN_LOCK:
        _SCAN_CACHE[key] = entry
    return entry


class RegulateRequest(BaseModel):
    image: str = Field(default="Bao-Lu-Thanh-Hoa.jpg")
    uplinkMbps: float = Field(default=5.0, ge=0.0, le=100.0)
    rttMs: float = Field(default=25.0, ge=0.0, le=5000.0)
    packetLossPct: float = Field(default=0.0, ge=0.0, le=100.0)
    forcedTier: str | None = Field(default=None)
    detectionGuided: bool = Field(default=True)
    resetQueue: bool = Field(default=False)


@router.get("/api/transmit/scenes")
def list_transmit_scenes():
    if not SCENES_DIR.is_dir():
        return {"scenes": []}
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    scenes = [
        {"name": p.name, "bytes": p.stat().st_size}
        for p in sorted(SCENES_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in exts
    ]
    return {"scenes": scenes}


@router.post("/api/transmit/regulate")
def regulate_transmission(req: RegulateRequest, request: Request):
    from core.adaptive_transmitter import regulate_scene

    entry = _get_scene_analysis(req.image, req.detectionGuided)
    seq = int(getattr(request.app.state, "c5_reg_seq", 0)) + 1
    request.app.state.c5_reg_seq = seq
    queue = getattr(request.app.state, "c5_offline_queue", None)
    if queue is None or req.resetQueue:
        queue = []
        request.app.state.c5_offline_queue = queue

    res = regulate_scene(
        entry["rgb"],
        entry["orig_jpeg"],
        entry["detections"],
        entry["mask"],
        uplink_mbps=req.uplinkMbps,
        rtt_ms=req.rttMs,
        packet_loss_pct=req.packetLossPct,
        forced_tier=req.forcedTier,
        terrain_source=entry["terrain_source"],
        seq=seq,
    )

    flushed_count = 0
    tier = res["decision"]["tier"]
    if tier == "C6":
        queue.append({"seq": seq, "ts": res["timestampMs"], "bufferedBytes": res.get("bufferedBytes", 0), "objects": res.get("objects", 0)})
        if len(queue) > 50:
            del queue[:-50]
    elif queue:
        flushed_count = len(queue)
        queue.clear()

    if tier == "C5" and res.get("packet") is not None:
        request.app.state.c5_latest = {
            "packet": res["packet"],
            "receivedBytes": res["wireBytes"],
            "jsonBytes": res["jsonBytes"],
            "contentEncoding": res["contentEncoding"],
            "receivedAt": res["timestampMs"],
            "terrainSource": entry["terrain_source"],
        }

    res["image"] = entry["name"]
    res["offlineQueueSize"] = len(queue)
    res["flushedCount"] = flushed_count
    return res

@router.post("/api/scene")
async def ingest(request: Request):
    raw = bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw) > LIMIT:
            raise HTTPException(413, "Payload > 1200 bytes")
    encoding = request.headers.get("Content-Encoding", "").strip().lower()
    if encoding == "gzip":
        try:
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            payload = decomp.decompress(bytes(raw), LIMIT + 1)
            if len(payload) > LIMIT or decomp.unconsumed_tail:
                raise HTTPException(413, "Decompressed payload > 1200 bytes")
            tail = decomp.flush(LIMIT + 1 - len(payload))
            payload += tail
            if len(payload) > LIMIT or not decomp.eof:
                raise HTTPException(413, "Decompressed payload > 1200 bytes")
        except zlib.error as exc:
            raise HTTPException(422, f"Invalid gzip payload: {exc}") from exc
        used_encoding = "gzip"
    elif encoding in ("", "identity"):
        payload = bytes(raw)
        used_encoding = "identity"
    else:
        raise HTTPException(415, f"Unsupported Content-Encoding: {encoding}")
    try:
        packet = validate(json.loads(payload))
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise HTTPException(422, str(exc)) from exc
    source=request.headers.get("X-C5-Terrain-Source","unknown")
    if source not in {"floodnet","floodnet-tta","operator-assisted","detection-guided","unknown"}: source="unknown"
    request.app.state.c5_latest = {
        "packet": packet, "receivedBytes": len(raw), "jsonBytes": len(payload),
        "contentEncoding": used_encoding,
        "receivedAt": int(time.time() * 1000),
        "terrainSource": source,  # sender-declared, not independently verified
    }
    return {"ok": True, "seq": packet["s"], "receivedBytes": len(raw), "jsonBytes": len(payload), "contentEncoding": used_encoding}

@router.get("/api/scene")
def current(request: Request):
    return JSONResponse(
        getattr(request.app.state, "c5_latest", {"packet": None}),
        headers={"Cache-Control": "no-store"},
    )
