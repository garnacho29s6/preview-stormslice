"""Standalone Android Field Test & UAV Video Verification Server for StormSlice-5G.

Connects to an Android phone (via USB `adb reverse`, Wi-Fi HTTPS browser `/mobile`, or
Android IP Webcam stream) OR processes sample UAV `.mp4` videos through the shared
YOLO11 ONNX pipeline to measure:
- Real-time human/boat/vehicle detection (with ND 13/2023 privacy masking)
- Real phone IP, GPS coordinates, accuracy, compass heading, and tilt angle
- Hybrid UAV-to-person slant/ground distance (meters) + projected WGS-84 target coordinates + CEP
- Coordinate cross-checking against a user-defined Reference Ground-Truth pin & CAMARA Location Verify
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import csv
import io
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from PIL import Image
from pydantic import BaseModel, Field

HARNESS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = HARNESS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

from android_bridge import (
    ensure_self_signed_cert,
    get_laptop_lan_ips,
    list_adb_devices,
    setup_adb_reverse,
)
from localization import PhoneUavState, localize_detected_targets, uav_state_to_dict

from core.camara_gateway import CamaraGateway, LocationAreaCircle, LocationVerifyRequest, haversine_m
from core.edge_vision_codec import list_available_model_profiles, process_edge_vision_pipeline

WEB_DIR = HARNESS_DIR / "web"
LOG_DIR = HARNESS_DIR / "logs"
SAMPLE_VIDEO_DIR = HARNESS_DIR / "sample_videos"
BUILTIN_DEMO_VIDEO = PROJECT_ROOT / "assets" / "scenes" / "flood_uav_demo.mp4"
FIELD_LOG_PATH = LOG_DIR / "field_test_log.jsonl"

app = FastAPI(
    title="StormSlice-5G — Android Phone & UAV Video Field Test Harness",
    version="1.0.0",
    description="Thư mục kiểm thử kết nối điện thoại Android (Camera + IP + GPS + La bàn) và Video mẫu UAV.",
)

camara_gw = CamaraGateway()

# Shared runtime state
_runtime: dict[str, Any] = {
    "port": 8766,
    "https": False,
    "frame_seq": 0,
    "model_profile": "sar_uav_3class",
    "privacy_mask_enabled": True,
    "altitude_m": 18.0,
    "gimbal_pitch_deg": -35.0,
    "heading_deg": 0.0,
    "hfov_deg": 74.0,
    "vfov_deg": 46.0,
    "override_altitude": False,
    "override_pitch": False,
    "override_heading": False,
    "fallback_lat": 22.5835,   # Default Lao Cai UAV demo anchor when testing offline video without GPS
    "fallback_lon": 103.9130,
    "reference_coord": None,   # {"lat": float, "lon": float, "label": str}
    "last_packet": None,
    "last_phone_meta": None,
    "ipcam_running": False,
    "ipcam_url": None,
    "ipcam_error": None,
}
_recent_logs: deque[dict[str, Any]] = deque(maxlen=400)
_console_clients: set[WebSocket] = set()
_main_loop: asyncio.AbstractEventLoop | None = None
_ipcam_stop_evt = threading.Event()
_ipcam_thread: threading.Thread | None = None


@app.on_event("startup")
async def _capture_loop() -> None:
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_VIDEO_DIR.mkdir(parents=True, exist_ok=True)


def _decode_data_url(data_url: str, max_bytes: int = 5 * 1024 * 1024) -> bytes:
    raw_b64 = data_url.split(",", 1)[-1]
    try:
        raw = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Dữ liệu ảnh Base64 không hợp lệ") from exc
    if not raw or len(raw) > max_bytes:
        raise HTTPException(status_code=400, detail="Kích thước khung hình không hợp lệ")
    return raw


async def _broadcast_console(payload: dict[str, Any]) -> None:
    dead: list[WebSocket] = []
    for ws in list(_console_clients):
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _console_clients.discard(ws)


def _broadcast_from_thread(payload: dict[str, Any]) -> None:
    if _main_loop and _main_loop.is_running():
        asyncio.run_coroutine_threadsafe(_broadcast_console(payload), _main_loop)


def _append_log_records(packet: dict[str, Any]) -> None:
    uav = packet["uav"]
    ts_iso = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(packet["timestamp"]))
    targets = packet.get("targets") or []
    entries = targets if targets else [None]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for t in entries:
        rec = {
            "timestamp": ts_iso,
            "frameSeq": packet["frameSeq"],
            "source": packet["source"],
            "phoneIp": uav["phone_ip"],
            "deviceName": uav["device_name"],
            "uavLat": uav["lat"],
            "uavLon": uav["lon"],
            "gpsSource": uav["gps_source"],
            "altitudeM": uav["altitude_m"],
            "pitchDeg": uav["gimbal_pitch_deg"],
            "headingDeg": uav["heading_deg"],
            "targetId": t["id"] if t else "",
            "classes": "+".join(t.get("yolo_classes") or []) if t else "NONE",
            "confidence": t["confidence"] if t else 0.0,
            "slantDistanceM": t.get("slant_distance_m") if t else None,
            "groundDistanceM": t.get("ground_distance_m") if t else None,
            "visualDistanceM": t.get("visual_distance_m") if t else None,
            "estLat": t.get("lat") if t else None,
            "estLon": t.get("lon") if t else None,
            "cepMeters": t.get("cep_meters") if t else None,
            "refErrorM": t.get("ref_coord_error_m") if t else None,
            "distanceMethod": t.get("distance_method") if t else "",
            "camaraVerified": packet["camaraLocationCheck"].get("verificationResult") if packet.get("camaraLocationCheck") else "N/A",
            "yoloMs": packet["vision"]["yoloInferenceMs"],
            "roiKb": packet["vision"]["semanticTotalKb"],
        }
        _recent_logs.append(rec)
        try:
            with FIELD_LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass


def _process_and_localize(
    *,
    frame_bytes: bytes,
    source: str,
    uav: PhoneUavState,
    model_profile: str,
    privacy_mask_enabled: bool,
    view_mode: str = "rgb",
) -> dict[str, Any]:
    _runtime["frame_seq"] += 1
    seq = int(_runtime["frame_seq"])

    vision = process_edge_vision_pipeline(
        operating_mode="FULL_5G_QOD",
        packet_loss_pct=0.2,
        privacy_mask_enabled=privacy_mask_enabled,
        view_mode=view_mode,
        custom_image_bytes=frame_bytes,
        model_profile=model_profile,
        source_kind=source,
        roi_quality=72,
        frame_seq=seq,
    )
    res_parts = str(vision.get("resolution", "640x360")).split("x")
    fw, fh = int(res_parts[0]), int(res_parts[1])

    ref_dict = _runtime.get("reference_coord")
    ref_tuple = (float(ref_dict["lat"]), float(ref_dict["lon"])) if ref_dict else None

    targets = localize_detected_targets(
        vision["targets"],
        frame_w=fw,
        frame_h=fh,
        uav=uav,
        ref_coord=ref_tuple,
    )
    vision["targets"] = targets

    # Cross-check UAV position against Reference Point & CAMARA Location Verification
    camara_check = None
    uav_to_ref_m = None
    if uav.lat is not None and uav.lon is not None:
        if ref_tuple is not None:
            uav_to_ref_m = round(haversine_m(uav.lat, uav.lon, ref_tuple[0], ref_tuple[1]), 2)
        camara_check = camara_gw.verify_location(
            LocationVerifyRequest(
                area=LocationAreaCircle(
                    center={"latitude": float(uav.lat), "longitude": float(uav.lon)},
                    radius=15000.0,
                )
            )
        )

    packet = {
        "type": "field_frame",
        "frameSeq": seq,
        "timestamp": time.time(),
        "source": source,
        "uav": uav_state_to_dict(uav),
        "referenceCoord": ref_dict,
        "uavToRefMeters": uav_to_ref_m,
        "camaraLocationCheck": camara_check,
        "targets": targets,
        "vision": vision,
    }
    _runtime["last_packet"] = packet
    if source.startswith("ANDROID"):
        _runtime["last_phone_meta"] = {
            "phoneIp": uav.phone_ip,
            "deviceName": uav.device_name,
            "lastSeen": int(time.time()),
            "lat": uav.lat,
            "lon": uav.lon,
            "gpsSource": uav.gps_source,
            "gpsAccuracyM": uav.gps_accuracy_m,
            "headingDeg": uav.heading_deg,
            "pitchDeg": uav.gimbal_pitch_deg,
        }
    _append_log_records(packet)
    return packet


# ==================== MODELS ====================


class IngestFrameRequest(BaseModel):
    imageDataUrl: str
    source: str = Field(default="ANDROID_BROWSER", description="ANDROID_BROWSER | VIDEO_REPLAY | IMAGE_TEST")
    deviceName: str = Field(default="Android Phone")
    phoneIpHint: str | None = None
    lat: float | None = None
    lon: float | None = None
    gpsAccuracyM: float = Field(default=6.0, ge=0.5, le=500.0)
    gpsSource: str = Field(default="BROWSER_GPS")
    altitudeM: float | None = None
    pitchDeg: float | None = None
    headingDeg: float | None = None
    hfovDeg: float | None = None
    vfovDeg: float | None = None
    modelProfile: str | None = None
    privacyMaskEnabled: bool | None = None
    viewMode: str = Field(default="rgb")


class ReferenceCoordRequest(BaseModel):
    lat: float | None = None
    lon: float | None = None
    label: str = Field(default="Điểm đối chiếu thực tế (Ground Truth)")


class UavConfigRequest(BaseModel):
    altitudeM: float | None = Field(default=None, ge=0.5, le=500.0)
    pitchDeg: float | None = Field(default=None, ge=-89.0, le=10.0)
    headingDeg: float | None = Field(default=None, ge=0.0, le=360.0)
    hfovDeg: float | None = Field(default=None, ge=25.0, le=120.0)
    vfovDeg: float | None = Field(default=None, ge=15.0, le=90.0)
    overrideAltitude: bool | None = None
    overridePitch: bool | None = None
    overrideHeading: bool | None = None
    fallbackLat: float | None = None
    fallbackLon: float | None = None
    modelProfile: str | None = None
    privacyMaskEnabled: bool | None = None


class IpCamStartRequest(BaseModel):
    streamUrl: str = Field(..., description="Ví dụ: http://192.168.1.45:8080/video hoặc rtsp://...")
    phoneIp: str | None = None
    deviceName: str = Field(default="Android IP Webcam")
    lat: float | None = None
    lon: float | None = None
    fps: float = Field(default=2.0, ge=0.2, le=8.0)


# ==================== API ROUTES ====================


@app.get("/api/info")
def api_info(request: Request) -> dict[str, Any]:
    lan_ips = get_laptop_lan_ips()
    port = int(_runtime["port"])
    scheme = "https" if _runtime["https"] else "http"
    primary_ip = lan_ips[0]
    adb_info = list_adb_devices()

    sample_videos: list[dict[str, Any]] = []
    if BUILTIN_DEMO_VIDEO.is_file():
        sample_videos.append({
            "name": "flood_uav_demo.mp4",
            "label": "Video UAV Bão Lũ Mẫu (Built-in)",
            "url": "/api/sample-video/flood_uav_demo.mp4",
            "sizeMb": round(BUILTIN_DEMO_VIDEO.stat().st_size / 1e6, 2),
        })
    if SAMPLE_VIDEO_DIR.is_dir():
        for p in sorted(SAMPLE_VIDEO_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".webm"}:
                sample_videos.append({
                    "name": p.name,
                    "label": f"Video mẫu: {p.name}",
                    "url": f"/api/sample-video/{p.name}",
                    "sizeMb": round(p.stat().st_size / 1e6, 2),
                })

    return {
        "ok": True,
        "scheme": scheme,
        "port": port,
        "lanIps": lan_ips,
        "consoleUrl": f"{scheme}://127.0.0.1:{port}/",
        "mobileWifiUrl": f"{scheme}://{primary_ip}:{port}/mobile",
        "mobileUsbUrl": f"http://127.0.0.1:{port}/mobile",
        "requesterIp": request.client.host if request.client else "unknown",
        "adb": adb_info,
        "availableModelProfiles": list_available_model_profiles(),
        "sampleVideos": sample_videos,
        "config": {
            "modelProfile": _runtime["model_profile"],
            "privacyMaskEnabled": _runtime["privacy_mask_enabled"],
            "altitudeM": _runtime["altitude_m"],
            "pitchDeg": _runtime["gimbal_pitch_deg"],
            "headingDeg": _runtime["heading_deg"],
            "hfovDeg": _runtime["hfov_deg"],
            "vfovDeg": _runtime["vfov_deg"],
            "overrideAltitude": _runtime["override_altitude"],
            "overridePitch": _runtime["override_pitch"],
            "overrideHeading": _runtime["override_heading"],
            "fallbackLat": _runtime["fallback_lat"],
            "fallbackLon": _runtime["fallback_lon"],
        },
        "referenceCoord": _runtime["reference_coord"],
        "lastPhoneMeta": _runtime["last_phone_meta"],
        "ipcam": {
            "running": _runtime["ipcam_running"],
            "url": _runtime["ipcam_url"],
            "error": _runtime["ipcam_error"],
        },
        "logCount": len(_recent_logs),
    }


@app.post("/api/adb/reverse")
def api_adb_reverse(serial: str | None = None) -> dict[str, Any]:
    return setup_adb_reverse(port=int(_runtime["port"]), serial=serial)


@app.post("/api/uav-config")
def api_update_config(req: UavConfigRequest) -> dict[str, Any]:
    mapping = {
        "altitudeM": "altitude_m",
        "pitchDeg": "gimbal_pitch_deg",
        "headingDeg": "heading_deg",
        "hfovDeg": "hfov_deg",
        "vfovDeg": "vfov_deg",
        "overrideAltitude": "override_altitude",
        "overridePitch": "override_pitch",
        "overrideHeading": "override_heading",
        "fallbackLat": "fallback_lat",
        "fallbackLon": "fallback_lon",
        "modelProfile": "model_profile",
        "privacyMaskEnabled": "privacy_mask_enabled",
    }
    data = req.model_dump(exclude_none=True)
    for k, target_k in mapping.items():
        if k in data:
            _runtime[target_k] = data[k]
    return {"ok": True, "config": {k: _runtime[v] for k, v in mapping.items()}}


@app.post("/api/reference")
def api_set_reference(req: ReferenceCoordRequest) -> dict[str, Any]:
    if req.lat is None or req.lon is None:
        _runtime["reference_coord"] = None
    else:
        _runtime["reference_coord"] = {"lat": round(req.lat, 6), "lon": round(req.lon, 6), "label": req.label}
    return {"ok": True, "referenceCoord": _runtime["reference_coord"]}


@app.post("/api/ingest/frame")
async def api_ingest_frame(req: IngestFrameRequest, request: Request) -> dict[str, Any]:
    raw_bytes = _decode_data_url(req.imageDataUrl)
    client_ip = request.client.host if request.client else "unknown"
    phone_ip = req.phoneIpHint or client_ip

    # If phone connected via USB adb reverse (127.0.0.1), try enriching with real ADB Wi-Fi/Cellular IP & GPS
    lat, lon = req.lat, req.lon
    gps_src = req.gpsSource
    gps_acc = float(req.gpsAccuracyM)

    if req.source.startswith("ANDROID") and (phone_ip in ("127.0.0.1", "::1") or lat is None):
        adb_info = list_adb_devices()
        online = [d for d in adb_info.get("devices", []) if d.get("state") == "device"]
        if online:
            dev = online[0]
            if phone_ip in ("127.0.0.1", "::1") and dev.get("primaryIp"):
                phone_ip = f"{dev['primaryIp']} (USB-ADB)"
            if (lat is None or lon is None) and dev.get("adbGpsFix"):
                lat = float(dev["adbGpsFix"]["lat"])
                lon = float(dev["adbGpsFix"]["lon"])
                gps_acc = float(dev["adbGpsFix"].get("accuracyM", 10.0))
                gps_src = "ADB_GPS"

    # For offline video replay without live GPS, use configured fallback UAV anchor so map cross-check works
    if (lat is None or lon is None) and req.source != "ANDROID_BROWSER":
        lat = float(_runtime["fallback_lat"])
        lon = float(_runtime["fallback_lon"])
        gps_src = "VIDEO_DEMO_GPS"
    elif lat is None or lon is None:
        gps_src = "NO_GPS_FIX"

    alt_m = float(_runtime["altitude_m"]) if (_runtime["override_altitude"] or req.altitudeM is None) else float(req.altitudeM)
    pitch_deg = float(_runtime["gimbal_pitch_deg"]) if (_runtime["override_pitch"] or req.pitchDeg is None) else float(req.pitchDeg)
    heading_deg = float(_runtime["heading_deg"]) if (_runtime["override_heading"] or req.headingDeg is None) else float(req.headingDeg)

    uav = PhoneUavState(
        phone_ip=phone_ip,
        device_name=req.deviceName,
        lat=lat,
        lon=lon,
        altitude_m=alt_m,
        gimbal_pitch_deg=pitch_deg,
        heading_deg=heading_deg,
        hfov_deg=float(req.hfovDeg or _runtime["hfov_deg"]),
        vfov_deg=float(req.vfovDeg or _runtime["vfov_deg"]),
        gps_accuracy_m=gps_acc,
        gps_source=gps_src,
    )

    try:
        packet = _process_and_localize(
            frame_bytes=raw_bytes,
            source=req.source,
            uav=uav,
            model_profile=req.modelProfile or str(_runtime["model_profile"]),
            privacy_mask_enabled=(
                bool(_runtime["privacy_mask_enabled"])
                if req.privacyMaskEnabled is None
                else bool(req.privacyMaskEnabled)
            ),
            view_mode=req.viewMode,
        )
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi xử lý khung hình: {exc}") from exc

    await _broadcast_console(packet)

    # Return compact response for mobile client (strip large imageDataUrl when sent from Android browser)
    if req.source == "ANDROID_BROWSER":
        return {
            "ok": True,
            "frameSeq": packet["frameSeq"],
            "phoneIp": uav.phone_ip,
            "uav": packet["uav"],
            "yoloMs": packet["vision"]["yoloInferenceMs"],
            "roiKb": packet["vision"]["semanticTotalKb"],
            "resolution": packet["vision"]["resolution"],
            "targetCount": len(packet["targets"]),
            "targets": [
                {
                    "id": t["id"],
                    "classes": t["yolo_classes"],
                    "bbox": t["bbox"],
                    "confidence": t["confidence"],
                    "slantDistanceM": t["slant_distance_m"],
                    "groundDistanceM": t["ground_distance_m"],
                    "lat": t["lat"],
                    "lon": t["lon"],
                    "cepMeters": t["cep_meters"],
                    "refErrorM": t["ref_coord_error_m"],
                }
                for t in packet["targets"]
            ],
        }
    return packet


# ==================== IP WEBCAM / RTSP STREAM WORKER ====================


def _ipcam_worker(stream_url: str, phone_ip: str, device_name: str, lat: float | None, lon: float | None, fps: float) -> None:
    _runtime["ipcam_running"] = True
    _runtime["ipcam_url"] = stream_url
    _runtime["ipcam_error"] = None
    cap = cv2.VideoCapture(stream_url)
    interval = max(0.15, 1.0 / max(0.2, fps))
    try:
        if not cap.isOpened():
            _runtime["ipcam_error"] = f"Không mở được luồng camera từ {stream_url}"
            return
        while not _ipcam_stop_evt.is_set():
            t0 = time.perf_counter()
            ok, bgr = cap.read()
            if not ok or bgr is None:
                _runtime["ipcam_error"] = "Mất khung hình từ luồng IP Webcam"
                time.sleep(0.5)
                continue
            ok_jpg, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok_jpg:
                continue
            use_lat = lat if lat is not None else float(_runtime["fallback_lat"])
            use_lon = lon if lon is not None else float(_runtime["fallback_lon"])
            uav = PhoneUavState(
                phone_ip=phone_ip,
                device_name=device_name,
                lat=use_lat,
                lon=use_lon,
                altitude_m=float(_runtime["altitude_m"]),
                gimbal_pitch_deg=float(_runtime["gimbal_pitch_deg"]),
                heading_deg=float(_runtime["heading_deg"]),
                hfov_deg=float(_runtime["hfov_deg"]),
                vfov_deg=float(_runtime["vfov_deg"]),
                gps_source="IPCAM_GPS" if lat is not None else "FALLBACK_GPS",
            )
            packet = _process_and_localize(
                frame_bytes=buf.tobytes(),
                source="ANDROID_IPCAM",
                uav=uav,
                model_profile=str(_runtime["model_profile"]),
                privacy_mask_enabled=bool(_runtime["privacy_mask_enabled"]),
            )
            _broadcast_from_thread(packet)
            dt = time.perf_counter() - t0
            if dt < interval:
                _ipcam_stop_evt.wait(interval - dt)
    except Exception as exc:
        _runtime["ipcam_error"] = str(exc)
    finally:
        cap.release()
        _runtime["ipcam_running"] = False


@app.post("/api/ipcam/start")
def api_ipcam_start(req: IpCamStartRequest) -> dict[str, Any]:
    global _ipcam_thread
    api_ipcam_stop()
    _ipcam_stop_evt.clear()
    # Extract IP from URL if phoneIp omitted
    ip_guess = req.phoneIp or req.streamUrl.split("://")[-1].split("/")[0].split(":")[0]
    _ipcam_thread = threading.Thread(
        target=_ipcam_worker,
        args=(req.streamUrl, ip_guess, req.deviceName, req.lat, req.lon, req.fps),
        daemon=True,
    )
    _ipcam_thread.start()
    return {"ok": True, "streamUrl": req.streamUrl, "phoneIp": ip_guess}


@app.post("/api/ipcam/stop")
def api_ipcam_stop() -> dict[str, Any]:
    _ipcam_stop_evt.set()
    if _ipcam_thread and _ipcam_thread.is_alive():
        _ipcam_thread.join(timeout=2.0)
    _runtime["ipcam_running"] = False
    return {"ok": True, "running": False}


# ==================== SAMPLE VIDEOS & LOGS ====================


@app.get("/api/sample-video/{filename}")
def api_get_sample_video(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    if safe_name == "flood_uav_demo.mp4" and BUILTIN_DEMO_VIDEO.is_file():
        return FileResponse(BUILTIN_DEMO_VIDEO, media_type="video/mp4", filename=safe_name)
    cand = SAMPLE_VIDEO_DIR / safe_name
    if cand.is_file():
        return FileResponse(cand, media_type="video/mp4", filename=safe_name)
    raise HTTPException(status_code=404, detail="Không tìm thấy video mẫu")


@app.get("/api/logs/recent")
def api_recent_logs(limit: int = 80) -> dict[str, Any]:
    rows = list(_recent_logs)[-max(1, min(400, limit)):]
    return {"count": len(_recent_logs), "rows": list(reversed(rows))}


@app.get("/api/logs/export.csv")
def api_export_logs_csv() -> PlainTextResponse:
    rows = list(_recent_logs)
    out = io.StringIO()
    fields = [
        "timestamp", "frameSeq", "source", "phoneIp", "deviceName",
        "uavLat", "uavLon", "gpsSource", "altitudeM", "pitchDeg", "headingDeg",
        "targetId", "classes", "confidence", "slantDistanceM", "groundDistanceM",
        "visualDistanceM", "estLat", "estLon", "cepMeters", "refErrorM",
        "distanceMethod", "camaraVerified", "yoloMs", "roiKb",
    ]
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return PlainTextResponse(
        content="\ufeff" + out.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="StormSlice_Android_FieldTest_Log.csv"'},
    )


@app.post("/api/logs/clear")
def api_clear_logs() -> dict[str, Any]:
    _recent_logs.clear()
    return {"ok": True, "count": 0}


# ==================== WEBSOCKET & PAGES ====================


@app.websocket("/ws/console")
async def ws_console(ws: WebSocket) -> None:
    await ws.accept()
    _console_clients.add(ws)
    try:
        if _runtime["last_packet"] is not None:
            await ws.send_json(_runtime["last_packet"])
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        _console_clients.discard(ws)


@app.get("/", include_in_schema=False)
def serve_console() -> FileResponse:
    return FileResponse(WEB_DIR / "console.html")


@app.get("/mobile", include_in_schema=False)
def serve_mobile() -> FileResponse:
    return FileResponse(WEB_DIR / "mobile.html")


def main() -> None:
    parser = argparse.ArgumentParser(description="StormSlice-5G Android & UAV Video Field Test Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--https", action="store_true", help="Enable auto self-signed HTTPS for Wi-Fi Android Camera+GPS")
    args = parser.parse_args()

    _runtime["port"] = args.port
    _runtime["https"] = bool(args.https)
    lan_ips = get_laptop_lan_ips()
    primary_ip = lan_ips[0]

    ssl_kwargs: dict[str, Any] = {}
    if args.https:
        certs = ensure_self_signed_cert(lan_ips)
        if certs:
            ssl_kwargs["ssl_certfile"] = str(certs[0])
            ssl_kwargs["ssl_keyfile"] = str(certs[1])
            print(f"[StormSlice Android Test] HTTPS enabled with SAN for: {lan_ips}")
        else:
            print("[StormSlice Android Test] WARNING: OpenSSL not found, falling back to HTTP.")
            _runtime["https"] = False

    scheme = "https" if _runtime["https"] else "http"
    print("=" * 74)
    print(f"  LAPTOP CONSOLE : {scheme}://127.0.0.1:{args.port}/")
    print(f"  ANDROID WI-FI  : {scheme}://{primary_ip}:{args.port}/mobile")
    print(f"  ANDROID USB    : http://127.0.0.1:{args.port}/mobile  (sau khi chạy adb reverse)")
    print("=" * 74)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info", **ssl_kwargs)


if __name__ == "__main__":
    main()
