"""FastAPI + Uvicorn + WebSocket Production Server for StormSlice-5G v2.3.

Provides:
- Interactive OpenAPI 3.1 / Swagger UI at /docs for GSMA CAMARA v0.11 QoD
  (with live UDP 3GPP TS 29.244 PFCP wire enforcement + optional Open5GS/tc sync),
  Location Verification v1.0, and Device Status v0.6.
- Real full-duplex WebSocket (/ws/telemetry) streaming live 120-TTI 3GPP PHY/MAC frames.
- Unified Edge Vision AI pipeline supporting Demo Scene, Image Upload, Live Camera (Webcam/Phone),
  and Video Replay (UAV Flood Video) via /api/simulate and /api/vision/frame.
- Joint Network-AI Adaptive Controller (C1..C6), Link-Drop Pre-Drop Summary Report,
  C5 Text-Only Scene Codec (<1.2 KB -> Thermal/2.5D Reconstruction), and C6 Store-and-Forward Queue.
- Quantitative Benchmarks: Classic 4-Scenario, C1..C6 Adaptation, B1..B4 Ablation,
  4G vs 5G vs Wi-Fi Comparison, and FFmpeg H.264 PSNR vs WebP ROI.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from core.adaptive_controller import (
    LinkTelemetrySample,
    MissionSessionTracker,
    NetworkStateEstimator,
    get_tier_profile,
    list_tier_profiles,
)
from core.camara_gateway import (
    BTS_LAT,
    BTS_LON,
    CamaraGateway,
    CreateQoDSessionRequest,
    DeviceStatusRequest,
    LocationVerifyRequest,
)
from core.edge_vision_codec import (
    get_active_model_info,
    get_default_pipeline_profile,
    get_pipeline_default_model_info,
    list_available_model_profiles,
    process_edge_vision_pipeline,
    reload_yolo_session,
    reset_video_trackers,
)
from core.ffmpeg_codec_bench import run_ffmpeg_codec_benchmark
from core.geo_projector import UavTelemetry
from core.nr_phy_mac import (
    PRESET_SCENARIOS,
    SimulationInput,
    metrics_to_dict,
    run_b1_b4_ablation_benchmark,
    run_c1_c6_adaptation_benchmark,
    run_monte_carlo_benchmark,
    run_radio_tech_comparison_benchmark,
    simulate_step,
)
from core.open5gs_live_bridge import apply_live_tc_profile, get_live_5g_lab_status, run_live_gtpu_probe
from app.live_routes import router as live_router, engine as live_engine
from app.c5_routes import router as c5_router

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
DEMO_VIDEO_PATH = ROOT / "assets" / "scenes" / "flood_uav_demo.mp4"

app = FastAPI(
    title="StormSlice-5G v2.3 — GSMA CAMARA QoD, Adaptive C1–C6 Edge AI & 5G SAR Orchestrator",
    version="2.3.0",
    description=(
        "PoC cuộc thi REV WIC 2026: Điều phối liên tầng 5G SA (GSMA CAMARA QoD + Open5GS/UERANSIM + UDP PFCP) "
        "và AI biên thích ứng 6 cấp C1–C6 (YOLO11n/SAR ONNX + Adaptive WebP ROI + C5 Text→Thermal/2.5D Reconstruction "
        "+ Pre-Drop Summary Report + NĐ 13/2023) cho UAV tìm kiếm cứu hộ bão lũ."
    ),
)

gateway = CamaraGateway()
network_estimator = NetworkStateEstimator()
mission_tracker = MissionSessionTracker()
_custom_scene_bytes: bytes | None = None
_cached_semantic_kb: float = 20.24
_frame_seq: int = 0


class UavTelemetryInput(BaseModel):
    uav_lat: float = Field(default=22.5835)
    uav_lon: float = Field(default=103.9130)
    altitude_m: float = Field(default=60.0, ge=5.0, le=500.0)
    gimbal_pitch_deg: float = Field(default=-45.0, ge=-89.0, le=-10.0)
    heading_deg: float = Field(default=35.0, ge=0.0, le=360.0)
    hfov_deg: float = Field(default=78.0, ge=20.0, le=120.0)
    vfov_deg: float = Field(default=49.0, ge=15.0, le=90.0)


class SimulateRequest(BaseModel):
    roaming_ues: int = Field(default=650, ge=20, le=1500)
    distance_km: float = Field(default=2.1, ge=0.3, le=11.0)
    rain_mm_h: float = Field(default=85.0, ge=0.0, le=180.0)
    qod_enabled: bool = False
    semantic_fallback_enabled: bool = True
    privacy_mask_enabled: bool = True
    carrier_band: str = Field(default="n78_3700")
    view_mode: str = Field(default="rgb")
    model_profile: str = Field(default_factory=get_default_pipeline_profile)
    forced_tier: str | None = Field(default=None, description="Optional explicit tier override: C1..C6")
    include_vision: bool = True
    seed: int = Field(default=2026)


def _decode_image_data_url(image_data_url: str, max_bytes: int = 10 * 1024 * 1024) -> bytes:
    raw_b64 = image_data_url.split(",", 1)[-1]
    if len(raw_b64) > ((max_bytes + 2) // 3) * 4:
        raise HTTPException(status_code=413, detail="Ảnh tải lên vượt quá 10 MB")
    try:
        raw = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Dữ liệu ảnh Base64 không hợp lệ") from exc
    if not raw:
        raise HTTPException(status_code=400, detail="Ảnh tải lên trống")
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail="Ảnh tải lên vượt quá 10 MB")
    return raw


@app.get("/api/health", tags=["System"])
def health() -> dict[str, Any]:
    model_info = get_active_model_info()
    pipeline_profile = get_default_pipeline_profile()
    pipeline_model = get_pipeline_default_model_info()
    return {
        "ok": True,
        "service": "StormSlice-5G FastAPI Orchestrator",
        "version": "2.3.0",
        "aiEngine": pipeline_model.get("modelName", model_info.get("modelName", "YOLO11n ONNX Runtime + OpenCV")),
        "defaultPipelineProfile": pipeline_profile,
        "defaultPipelineModel": pipeline_model,
        "activeModel": model_info,
        "availableModelProfiles": list_available_model_profiles(),
        "adaptiveTiers": list_tier_profiles(),
        "demoVideoAvailable": DEMO_VIDEO_PATH.is_file(),
        "btsCoordinates": {"lat": BTS_LAT, "lon": BTS_LON, "site": "Bát Xát, Lào Cai (Mobile COW 5G SA)"},
    }


@app.get("/api/demo-video", tags=["Edge Vision AI"])
def get_demo_video() -> FileResponse:
    if not DEMO_VIDEO_PATH.is_file():
        raise HTTPException(status_code=404, detail="Chưa khởi tạo video UAV mẫu")
    return FileResponse(DEMO_VIDEO_PATH, media_type="video/mp4", filename="flood_uav_demo.mp4")


@app.post("/api/model/reload", tags=["Edge Vision AI"])
def api_reload_model() -> dict[str, Any]:
    """Hot-reload ONNX weights after importing a custom Colab Pro YOLO11-SAR pack."""
    return {"reloaded": True, "activeModel": reload_yolo_session()}


@app.get("/api/presets", tags=["Simulation"])
def get_presets() -> dict[str, Any]:
    return {"presets": PRESET_SCENARIOS, "adaptiveTiers": list_tier_profiles()}


@app.get("/api/adaptive/tiers", tags=["Adaptive Controller"])
def get_adaptive_tiers() -> dict[str, Any]:
    return {"tiers": list_tier_profiles()}


@app.post("/api/simulate", tags=["Simulation"])
def api_simulate(req: SimulateRequest) -> dict[str, Any]:
    global _cached_semantic_kb, _frame_seq
    _frame_seq += 1

    inp = SimulationInput(
        roaming_ues=req.roaming_ues,
        distance_km=req.distance_km,
        rain_mm_h=req.rain_mm_h,
        qod_enabled=req.qod_enabled,
        semantic_fallback_enabled=req.semantic_fallback_enabled,
        privacy_mask_enabled=req.privacy_mask_enabled,
        carrier_band=req.carrier_band,
        semantic_payload_kb=_cached_semantic_kb,
        seed=req.seed,
    )
    metrics = simulate_step(inp)

    # Determine effective tier & feed network health estimator
    forced = req.forced_tier.upper() if req.forced_tier and req.forced_tier.upper() in ("C1", "C2", "C3", "C4", "C5", "C6") else None
    rat = (
        "OFFLINE"
        if metrics.operating_mode == "OFFLINE_STORE_FORWARD"
        else ("4G_LTE" if forced == "C4" else ("5G_N28" if metrics.operating_mode == "SEMANTIC_700MHZ" else "5G_SA"))
    )
    eff_rsrp = metrics.rsrp_n28_dbm if rat in ("5G_N28", "OFFLINE") else metrics.rsrp_cband_dbm
    if forced == "C5":
        eff_rsrp = -115.2
    sample = LinkTelemetrySample(
        ts=float(req.seed),
        rsrp_dbm=eff_rsrp,
        rtt_ms=295.0 if forced == "C5" else (168.0 if forced == "C4" else metrics.e2e_latency_ms),
        packet_loss_pct=14.5 if forced == "C5" else (6.8 if forced == "C4" else metrics.packet_loss_pct),
        uplink_mbps=0.072 if forced == "C5" else (0.32 if forced == "C4" else metrics.sar_uplink_mbps),
        rat=rat,
        prb_util_pct=metrics.cell_prb_util_pct,
    )
    adaptive_state = network_estimator.observe(sample, forced_tier=forced)
    tier_id = adaptive_state["tier"]
    tier_prof = get_tier_profile(tier_id)

    # Adjust displayed metrics cleanly when explicitly simulating C4 or C5
    metrics_dict = metrics_to_dict(metrics)
    if forced == "C4":
        metrics_dict.update({
            "active_band": "4G LTE Band 3 (1800 MHz — 20MHz FDD, Không QoD)",
            "operating_mode": "C4_4G_ROI_META",
            "payload_mode": "ROI_Q30_METADATA_4G",
            "sar_uplink_mbps": 0.32,
            "e2e_latency_ms": 168.0,
            "p95_latency_ms": 248.0,
            "packet_loss_pct": 6.8,
            "ai_survivor_recall_pct": 90.5,
            "deadline_success_rate_pct": 91.2,
            "citizen_sos_delivery_pct": 91.6,
            "adaptive_tier": "C4",
            "summary_vi": "C4 — Chỉ còn 4G LTE nghẽn (không có 5G SA QoD): AI biên hạ chất lượng ROI WebP Q30 + Metadata giữ nhận diện 90.5%.",
        })
    elif forced == "C5":
        metrics_dict.update({
            "active_band": "700 MHz / 4G Rìa sóng cực yếu (<80 kbps)",
            "operating_mode": "C5_TEXT_VISUAL",
            "payload_mode": "TEXT_ONLY_SCENE_RECON (<1.0 KB)",
            "sar_uplink_mbps": 0.072,
            "required_uplink_mbps": 0.01,
            "e2e_latency_ms": 295.0,
            "p95_latency_ms": 430.0,
            "packet_loss_pct": 14.5,
            "ai_survivor_recall_pct": 88.2,
            "deadline_success_rate_pct": 88.4,
            "citizen_sos_delivery_pct": 86.4,
            "bandwidth_saving_pct": 99.98,
            "adaptive_tier": "C5",
            "summary_vi": "C5 — Mạng cực yếu (<80 kbps, nguy cơ sập sóng): AI quét & chỉ truyền gói TEXT <1 KB để Dashboard dựng lại video dạng nhiệt/2.5D + chốt Pre-Drop Report!",
        })
    else:
        metrics_dict["adaptive_tier"] = tier_id
    if forced in ("C4", "C5"):
        # Honest labelling: these headline numbers are fixed scenario presets, not PHY/MAC or live measurements.
        metrics_dict["metrics_source"] = "SCENARIO_PRESET_FORCED_TIER"
    vision_payload = None
    mission_state = None
    predrop_report = mission_tracker.last_predrop_report

    if req.include_vision:
        eff_op_mode = metrics_dict["operating_mode"]
        roi_q = tier_prof.roi_quality if forced in ("C1", "C2", "C3", "C4", "C6") else 72
        roi_sz = (tier_prof.roi_max_w, tier_prof.roi_max_h) if forced in ("C1", "C2", "C3", "C4", "C6") and tier_prof.roi_max_w > 0 else (280, 200)
        text_only = bool(forced == "C5")

        vision_payload = process_edge_vision_pipeline(
            operating_mode=eff_op_mode,
            packet_loss_pct=float(metrics_dict["packet_loss_pct"]),
            privacy_mask_enabled=req.privacy_mask_enabled,
            view_mode=req.view_mode,
            custom_image_bytes=_custom_scene_bytes,
            model_profile=req.model_profile,
            roi_quality=roi_q,
            roi_max_size=roi_sz,
            adaptive_tier=tier_id,
            text_only_mode=text_only,
            frame_seq=_frame_seq,
        )
        real_kb = float(vision_payload["semanticTotalKb"])
        if not text_only:
            _cached_semantic_kb = real_kb
        if metrics.operating_mode == "SEMANTIC_700MHZ" and metrics.sar_uplink_mbps > 0 and forced is None:
            inp.semantic_payload_kb = real_kb
            metrics = simulate_step(inp)
            metrics_dict = metrics_to_dict(metrics)
            metrics_dict["adaptive_tier"] = tier_id
        if forced == "C5" and vision_payload.get("textScene"):
            metrics_dict["data_consumption_mb_min"] = round((vision_payload["textScene"]["wireKb"] * 60.0) / 1024.0, 3)

        mission_state = mission_tracker.record_frame(
            targets=vision_payload["targets"],
            tier_id=tier_id,
            source_type=vision_payload["sourceType"],
            network_snapshot={"tier": tier_id, "uplinkMbps": metrics_dict["sar_uplink_mbps"], "lossPct": metrics_dict["packet_loss_pct"]},
        )
        if adaptive_state["triggerPreDropReport"] or forced in ("C5", "C6"):
            predrop_report = mission_tracker.build_predrop_summary_report(
                reason=f"{adaptive_state['linkDropRisk']}_{tier_id}",
                last_link_state={
                    "tier": tier_id,
                    "rsrpDbm": eff_rsrp,
                    "uplinkMbps": metrics_dict["sar_uplink_mbps"],
                    "packetLossPct": metrics_dict["packet_loss_pct"],
                },
            )

    # Publish the final simulation snapshot (including forced C4/C5 overrides).
    live_engine.set_lab(metrics_dict)
    return {
        "input": asdict(inp),
        "metrics": metrics_dict,
        "adaptiveState": adaptive_state,
        "vision": vision_payload,
        "missionState": mission_state,
        "preDropReport": predrop_report,
        "offlineQueueSize": len(mission_tracker.get_offline_queue()),
        "activeQoDSessions": len(gateway.list_sessions()),
        "bts": {"lat": BTS_LAT, "lon": BTS_LON},
    }


@app.websocket("/ws/telemetry")
async def websocket_telemetry(ws: WebSocket) -> None:
    """Full-duplex WebSocket streaming live 120-TTI 3GPP PHY/MAC telemetry to the tactical console."""
    await ws.accept()
    params: dict[str, Any] = {
        "roaming_ues": 650,
        "distance_km": 2.1,
        "rain_mm_h": 85.0,
        "qod_enabled": False,
        "semantic_fallback_enabled": False,
        "privacy_mask_enabled": True,
        "carrier_band": "n78_3700",
    }
    seed = 2026
    try:
        while True:
            try:
                incoming = await asyncio.wait_for(ws.receive_json(), timeout=1.2)
                if isinstance(incoming, dict):
                    params.update(incoming)
            except asyncio.TimeoutError:
                pass

            seed += 1
            inp = SimulationInput(
                roaming_ues=int(params.get("roaming_ues", 650)),
                distance_km=float(params.get("distance_km", 2.1)),
                rain_mm_h=float(params.get("rain_mm_h", 85.0)),
                qod_enabled=bool(params.get("qod_enabled", False)),
                semantic_fallback_enabled=bool(params.get("semantic_fallback_enabled", True)),
                privacy_mask_enabled=bool(params.get("privacy_mask_enabled", True)),
                carrier_band=str(params.get("carrier_band", "n78_3700")),
                semantic_payload_kb=_cached_semantic_kb,
                seed=seed,
            )
            m = simulate_step(inp)
            await ws.send_json({
                "type": "telemetry",
                "seed": seed,
                "metrics": metrics_to_dict(m),
                "activeQoDSessions": len(gateway.list_sessions()),
                "offlineQueueSize": len(mission_tracker.get_offline_queue()),
            })
    except WebSocketDisconnect:
        return


class UploadSceneRequest(BaseModel):
    filename: str = "custom_flood_scene.jpg"
    imageDataUrl: str
    operating_mode: str = "FULL_5G_QOD"
    packet_loss_pct: float = 0.2
    privacy_mask_enabled: bool = True
    view_mode: str = "rgb"
    model_profile: str = Field(default_factory=get_default_pipeline_profile)


class LiveFrameRequest(BaseModel):
    imageDataUrl: str
    source_kind: str = Field(default="LIVE_CAMERA", description="LIVE_CAMERA | VIDEO_REPLAY | USER_UPLOADED_IMAGE")
    tier_id: str = Field(default="C2", description="C1..C6")
    operating_mode: str = Field(default="FULL_5G_QOD")
    packet_loss_pct: float = Field(default=0.2, ge=0.0, le=100.0)
    privacy_mask_enabled: bool = True
    view_mode: str = Field(default="rgb")
    model_profile: str = Field(default_factory=get_default_pipeline_profile)
    reset_tracker: bool = False
    uav_telemetry: UavTelemetryInput | None = None


@app.post("/api/vision/upload", tags=["Edge Vision AI"])
def upload_custom_scene(req: UploadSceneRequest) -> dict[str, Any]:
    global _custom_scene_bytes, _cached_semantic_kb
    raw = _decode_image_data_url(req.imageDataUrl)
    try:
        vision = process_edge_vision_pipeline(
            operating_mode=req.operating_mode,
            packet_loss_pct=req.packet_loss_pct,
            privacy_mask_enabled=req.privacy_mask_enabled,
            view_mode=req.view_mode,
            custom_image_bytes=raw,
            model_profile=req.model_profile,
            source_kind="USER_UPLOADED_IMAGE",
        )
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Ảnh không đọc được hoặc vượt giới hạn 40 megapixel") from exc
    _custom_scene_bytes = raw
    _cached_semantic_kb = float(vision["semanticTotalKb"])
    return {"uploaded": True, "filename": req.filename, "vision": vision}


@app.post("/api/vision/frame", tags=["Edge Vision AI"])
def process_live_or_video_frame(req: LiveFrameRequest) -> dict[str, Any]:
    """Unified Edge AI pipeline endpoint for Live Camera (Webcam/Phone) and UAV Flood Video Replay."""
    global _frame_seq
    _frame_seq += 1
    raw = _decode_image_data_url(req.imageDataUrl, max_bytes=4 * 1024 * 1024)
    tier_prof = get_tier_profile(req.tier_id)
    telem = UavTelemetry(**req.uav_telemetry.model_dump()) if req.uav_telemetry else None

    try:
        vision = process_edge_vision_pipeline(
            operating_mode=tier_prof.operating_mode if req.tier_id.upper() in ("C3", "C4", "C5", "C6") else req.operating_mode,
            packet_loss_pct=req.packet_loss_pct,
            privacy_mask_enabled=req.privacy_mask_enabled,
            view_mode=req.view_mode,
            custom_image_bytes=raw,
            model_profile=req.model_profile,
            source_kind=req.source_kind,
            roi_quality=tier_prof.roi_quality if tier_prof.roi_quality > 0 else 72,
            roi_max_size=(tier_prof.roi_max_w, tier_prof.roi_max_h) if tier_prof.roi_max_w > 0 else (280, 200),
            adaptive_tier=tier_prof.tier_id,
            text_only_mode=tier_prof.text_only,
            uav_telemetry=telem,
            frame_seq=_frame_seq,
            reset_tracker=req.reset_tracker,
        )
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Không giải mã được khung hình đầu vào") from exc

    mstate = mission_tracker.record_frame(
        targets=vision["targets"],
        tier_id=tier_prof.tier_id,
        source_type=req.source_kind,
        network_snapshot={"tier": tier_prof.tier_id, "lossPct": req.packet_loss_pct},
    )
    predrop = (
        mission_tracker.build_predrop_summary_report(
            reason=f"LIVE_STREAM_{tier_prof.tier_id}",
            last_link_state={"tier": tier_prof.tier_id, "packetLossPct": req.packet_loss_pct},
        )
        if tier_prof.tier_id in ("C5", "C6")
        else mission_tracker.last_predrop_report
    )
    return {
        "ok": True,
        "frameSeq": _frame_seq,
        "adaptiveProfile": asdict(tier_prof),
        "vision": vision,
        "missionState": mstate,
        "preDropReport": predrop,
        "offlineQueueSize": len(mission_tracker.get_offline_queue()),
    }


@app.delete("/api/vision/upload", tags=["Edge Vision AI"])
def reset_scene() -> dict[str, Any]:
    global _custom_scene_bytes, _cached_semantic_kb
    _custom_scene_bytes = None
    _cached_semantic_kb = 20.24
    reset_video_trackers()
    return {"reset": True}


# ==================== MISSION TRACKER & PRE-DROP REPORT ====================


@app.post("/api/mission/predrop-report", tags=["Adaptive Controller"])
def generate_predrop_report() -> dict[str, Any]:
    """Trigger immediate AI Pre-Drop Summary Report covering findings from mission start to now."""
    return {
        "report": mission_tracker.build_predrop_summary_report(
            reason="MANUAL_OR_LINK_DROP_TRIGGER",
            last_link_state={"activeQoDSessions": len(gateway.list_sessions())},
        )
    }


@app.get("/api/mission/offline-queue", tags=["Adaptive Controller"])
def get_offline_queue() -> dict[str, Any]:
    q = mission_tracker.get_offline_queue()
    return {"count": len(q), "packets": q[-20:]}


@app.post("/api/mission/flush-offline", tags=["Adaptive Controller"])
def flush_offline_queue() -> dict[str, Any]:
    return mission_tracker.flush_offline_queue()


@app.post("/api/mission/reset", tags=["Adaptive Controller"])
def reset_mission() -> dict[str, Any]:
    mission_tracker.reset()
    network_estimator.reset()
    reset_video_trackers()
    return {"reset": True}


# ==================== QUANTITATIVE BENCHMARKS ====================


@app.get("/api/benchmark", tags=["Benchmark"])
def api_benchmark(runs: int = 30) -> dict[str, Any]:
    runs = max(5, min(100, runs))
    return {
        "benchmark": run_monte_carlo_benchmark(runs=runs, semantic_payload_kb=_cached_semantic_kb),
        "c1C6": run_c1_c6_adaptation_benchmark(runs=runs, roi_kb_c2=_cached_semantic_kb),
        "b1B4": run_b1_b4_ablation_benchmark(runs=runs, roi_kb=_cached_semantic_kb),
        "radioTech": run_radio_tech_comparison_benchmark(runs=runs, roi_kb=_cached_semantic_kb),
    }


@app.get("/api/ffmpeg/benchmark", tags=["Benchmark"])
def api_ffmpeg_benchmark() -> dict[str, Any]:
    return run_ffmpeg_codec_benchmark()


# ==================== LIVE OPEN5GS 5G SA LAB ====================


class Open5GSProbeRequest(BaseModel):
    mode: str = Field(
        default="qod_cband",
        description="c1_5g_stable | qod_cband | fallback_700mhz | c4_lte_4g | c5_extreme_weak | c6_offline | congested | wifi_outdoor_edge | clear",
    )
    payload_bytes: int | None = Field(default=None, ge=512, le=5_000_000)


@app.get("/api/open5gs/status", tags=["Live Open5GS 5G SA Lab"])
def api_open5gs_status() -> dict[str, Any]:
    return get_live_5g_lab_status()


@app.post("/api/open5gs/probe", tags=["Live Open5GS 5G SA Lab"])
def api_open5gs_probe(req: Open5GSProbeRequest) -> dict[str, Any]:
    return run_live_gtpu_probe(mode=req.mode, payload_bytes=req.payload_bytes)


@app.post("/api/open5gs/apply-profile", tags=["Live Open5GS 5G SA Lab"])
def api_open5gs_apply_profile(req: Open5GSProbeRequest) -> dict[str, Any]:
    return apply_live_tc_profile(mode=req.mode)


# ==================== GSMA CAMARA OPEN GATEWAY APIs ====================


@app.get("/qod/v0/sessions", tags=["CAMARA Quality-on-Demand v0.11"])
def list_qod_sessions() -> dict[str, Any]:
    return {"sessions": gateway.list_sessions()}


@app.post("/qod/v0/sessions", status_code=201, tags=["CAMARA Quality-on-Demand v0.11"])
def create_qod_session(req: CreateQoDSessionRequest) -> JSONResponse:
    rec = gateway.create_qod_session(req)
    return JSONResponse(status_code=201, content=rec)


@app.delete("/qod/v0/sessions/{session_id}", tags=["CAMARA Quality-on-Demand v0.11"])
def delete_qod_session(session_id: str, revoke_open5gs: bool = False) -> dict[str, Any]:
    return {"deleted": gateway.delete_qod_session(session_id, revoke_open5gs=revoke_open5gs), "sessionId": session_id}


@app.delete("/qod/v0/sessions", tags=["CAMARA Quality-on-Demand v0.11"])
def clear_qod_sessions(revoke_open5gs: bool = False) -> dict[str, Any]:
    gateway.clear_sessions(revoke_open5gs=revoke_open5gs)
    return {"cleared": True, "open5gsRevoked": revoke_open5gs}


@app.post("/location-verification/v1/verify", tags=["CAMARA Location Verification v1.0"])
def verify_location(req: LocationVerifyRequest) -> dict[str, Any]:
    return gateway.verify_location(req)


@app.post("/device-status/v0/connectivity", tags=["CAMARA Device Status v0.6"])
def check_device_status(req: DeviceStatusRequest) -> dict[str, Any]:
    return gateway.check_connectivity(req)


@app.get("/api/camara/audit", tags=["CAMARA Quality-on-Demand v0.11"])
def get_camara_audit() -> dict[str, Any]:
    return {"events": gateway.audit_log()}


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


# Register APIs before the catch-all static web mount.
app.include_router(live_router)
app.include_router(c5_router)
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
