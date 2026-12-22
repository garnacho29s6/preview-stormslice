"""Comprehensive pytest automated verification suite for StormSlice-5G v2.1."""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.main import app
from core.edge_vision_codec import (
    YOLO_ONNX_PATH,
    _decode_yolo_output,
    get_active_model_info,
    process_edge_vision_pipeline,
)
from core.ffmpeg_codec_bench import run_ffmpeg_codec_benchmark
from core.nr_phy_mac import SimulationInput, run_monte_carlo_benchmark, simulate_step
from core.pfcp_wire_bridge import get_upf_pfcp_bridge

client = TestClient(app)


def test_yolo11n_onnx_real_inference_and_webp_codec():
    assert YOLO_ONNX_PATH.is_file(), "yolo11n.onnx model missing"
    res = process_edge_vision_pipeline(
        operating_mode="SEMANTIC_700MHZ",
        packet_loss_pct=0.45,
        privacy_mask_enabled=True,
    )
    assert res["yoloInferenceMs"] > 0
    assert res["yoloRawDetections"] >= 3
    assert len(res["targets"]) >= 3
    assert 3.0 < res["semanticTotalKb"] < 35.0
    assert res["realBandwidthReductionPct"] > 99.0


def test_corrupted_congested_frame_degrades_psnr_and_yolo():
    clean = process_edge_vision_pipeline(operating_mode="FULL_5G_QOD", packet_loss_pct=0.2, privacy_mask_enabled=True)
    corrupt = process_edge_vision_pipeline(
        operating_mode="BEST_EFFORT_CONGESTED", packet_loss_pct=32.0, privacy_mask_enabled=True
    )
    assert corrupt["framePsnrDb"] < 26.0
    assert clean["framePsnrDb"] > corrupt["framePsnrDb"] + 12.0


def test_ffmpeg_real_h264_vs_webp_roi_benchmark():
    ff = run_ffmpeg_codec_benchmark(force=True)
    assert ff["ffmpegAvailable"] is True
    assert len(ff["rows"]) == 3
    low_row, hi_row, roi_row = ff["rows"]
    assert hi_row["psnrDb"] > low_row["psnrDb"]
    assert roi_row["measuredKbps"] < low_row["measuredKbps"]
    assert roi_row["psnrDb"] >= 33.0


def test_udp_pfcp_binary_wire_loopback():
    trace = get_upf_pfcp_bridge().send_qer_enforcement(qfi=70, gbr_ul_kbps=25000)
    assert trace["cause"] == "REQUEST_ACCEPTED (1)"
    assert trace["wireBytes"] >= 30
    assert trace["udpRttMs"] < 50.0


def test_3gpp_monte_carlo_and_offline_fallback():
    rows = run_monte_carlo_benchmark(runs=20)
    congested, qod, raw_700, sem_700 = rows
    assert congested["sar_uplink_mbps"] < 2.0
    assert qod["sar_uplink_mbps"] >= 24.0
    assert qod["e2e_latency_ms"] < 22.0
    assert qod["cell_prb_util_pct"] < 92.0
    assert qod["citizen_sos_delivery_pct"] >= 99.5
    assert sem_700["operating_mode"] == "SEMANTIC_700MHZ"
    assert sem_700["ai_survivor_recall_pct"] >= 94.0
    assert raw_700["ai_survivor_recall_pct"] < 12.0

    deep = simulate_step(SimulationInput(roaming_ues=300, distance_km=10.6, rain_mm_h=155.0))
    assert deep.operating_mode == "OFFLINE_STORE_FORWARD"


def test_fastapi_camara_apis_and_websocket_stream():
    r_qod = client.post("/qod/v0/sessions", json={"qosProfile": "QOS_MISSION_CRITICAL_SAR", "duration": 1800})
    assert r_qod.status_code == 201
    body = r_qod.json()
    assert body["3gppCoreBinding"]["5qi"] == 70
    assert body["3gppCoreBinding"]["livePfcpWireTrace"]["cause"] == "REQUEST_ACCEPTED (1)"

    r_loc = client.post("/location-verification/v1/verify", json={})
    assert r_loc.status_code == 200 and r_loc.json()["verificationResult"] == "TRUE"

    r_dev = client.post("/device-status/v0/connectivity", json={"currentDistanceKm": 7.5, "rainMmH": 135})
    assert r_dev.status_code == 200 and r_dev.json()["activeRadioAccess"] == "5G_NR_SA_BAND_N28_700MHZ"

    with client.websocket_connect("/ws/telemetry") as ws:
        ws.send_json({"roaming_ues": 650, "distance_km": 2.1, "rain_mm_h": 85, "qod_enabled": True})
        msg = ws.receive_json()
        assert msg["type"] == "telemetry"
        assert msg["metrics"]["operating_mode"] == "FULL_5G_QOD"


import shutil
import pytest


@pytest.mark.skipif(shutil.which("wsl.exe") is None, reason="Open5GS/UERANSIM lab runs in WSL2 (Windows only)")
def test_live_open5gs_ueransim_5g_sa_gtpu_tunnel():
    st = client.get("/api/open5gs/status")
    assert st.status_code == 200
    body = st.json()
    assert body["available"] is True, f"Open5GS lab not ready: {body}"
    assert body["runningContainers"] >= 15
    assert body["uePduIp"].startswith("10.45.")

    probe = client.post("/api/open5gs/probe", json={"mode": "qod_cband"})
    assert probe.status_code == 200
    pb = probe.json()
    assert pb["ok"] is True
    assert pb["realUplinkMbps"] >= 18.0
    assert pb["realRttAvgMs"] <= 35.0
    assert pb["realPacketLossPct"] == 0.0


def test_colab_pro_notebook_and_custom_3class_sar_loader():
    import ast
    import json
    import numpy as np

    nb_path = ROOT / "training" / "StormSlice5G_ColabPro_YOLO11_SAR.ipynb"
    assert nb_path.is_file(), "Colab Pro notebook missing"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 7

    full_code = ""
    for cell in code_cells:
        src = "".join(cell["source"])
        full_code += src + "\n"
        py_only = "\n".join(
            line if not line.lstrip().startswith(("!", "%")) else "pass"
            for line in src.splitlines()
        )
        ast.parse(py_only)

    assert "jgasienica/afo-dataset" in full_code
    assert "VisDrone2019-DET-train.zip" in full_code
    assert 'write_text("\\n".join(' in full_code
    assert "stormslice_sar_yolo11.onnx" in full_code

    # Verify dynamic 3-class (960px Colab Pro SAR) tensor decoder: shape (7, 18900)
    fake_sar_out = np.zeros((7, 18900), dtype=np.float32)
    # Candidate 0: survivor_person (class 0) at center (480, 480) size (80, 120)
    fake_sar_out[:, 0] = [480.0, 480.0, 80.0, 120.0, 0.91, 0.02, 0.01]
    # Candidate 1: rescue_boat (class 1) at (240, 360) size (140, 60)
    fake_sar_out[:, 1] = [240.0, 360.0, 140.0, 60.0, 0.03, 0.87, 0.01]
    dets = _decode_yolo_output(fake_sar_out, orig_w=960, orig_h=540, scale=1.0, pad_x=0, pad_y=210, conf_thresh=0.25)
    assert len(dets) == 2
    assert {d["class_name"] for d in dets} == {"person", "boat"}

    # Verify /api/health & /api/model/reload expose active model metadata
    h = client.get("/api/health").json()
    assert h["activeModel"]["modelFile"] is not None
    r = client.post("/api/model/reload").json()
    assert r["reloaded"] is True
    assert r["activeModel"]["inputSize"][0] in (640, 768, 832, 960)
    assert get_active_model_info()["numClasses"] in (3, 80)


def test_uploaded_uav_image_has_no_simulated_coordinates():
    import base64

    from core.edge_vision_codec import DEFAULT_SCENE_PATH

    try:
        image_data = base64.b64encode(DEFAULT_SCENE_PATH.read_bytes()).decode("ascii")
        response = client.post("/api/vision/upload", json={"imageDataUrl": image_data})
        assert response.status_code == 200
        vision = response.json()["vision"]
        assert vision["sourceType"] == "USER_UPLOADED_IMAGE" and vision["targets"]
        assert all(t["lat"] is None and t["lon"] is None and t["urgency"] == "UNVERIFIED" for t in vision["targets"])
        assert all(t["gps"] is None for t in vision["wireEnvelope"]["targets"])
        broken = client.post("/api/vision/upload", json={"imageDataUrl": "bm90IGFuIGltYWdl"})
        assert broken.status_code == 400
    finally:
        client.delete("/api/vision/upload")


def test_invalid_custom_pack_keeps_existing_model(tmp_path, monkeypatch):
    from zipfile import ZipFile

    import pytest

    from core import edge_vision_codec as vision
    from scripts import import_trained_model as importer

    custom = tmp_path / vision.CUSTOM_SAR_ONNX_PATH.name
    custom.write_bytes(b"previous local file")
    monkeypatch.setattr(vision, "CUSTOM_SAR_ONNX_PATH", custom)
    monkeypatch.setattr(importer, "CUSTOM_SAR_ONNX_PATH", custom)
    monkeypatch.setattr(importer, "MODELS_DIR", tmp_path)
    monkeypatch.setitem(importer.MODEL_TARGETS, custom.name, custom)
    package = tmp_path / "bad-pack.zip"
    with ZipFile(package, "w") as archive:
        archive.writestr(custom.name, b"invalid onnx data")

    with pytest.raises(Exception, match="Load model"):
        importer.import_pack(package)
    assert custom.read_bytes() == b"previous local file"
    assert vision.reload_yolo_session()["modelFile"] == YOLO_ONNX_PATH.name


def test_dual_profile_sar_3class_and_int8_switcher():
    from core.edge_vision_codec import SAR_3CLASS_FP32_PATH

    health = client.get("/api/health").json()
    profiles = {p["id"]: p for p in health["availableModelProfiles"]}
    assert profiles["default"]["available"] is True

    # Default profile stays on COCO yolo11n.onnx (4/4 detections on oblique demo scene)
    r_def = client.post("/api/simulate", json={"model_profile": "default", "include_vision": True})
    assert r_def.status_code == 200
    v_def = r_def.json()["vision"]
    assert v_def["modelInfo"]["modelFile"] == "yolo11n.onnx"
    assert v_def["modelInfo"]["isCustomSarTrained"] is False
    assert v_def["yoloRawDetections"] >= 3

    if SAR_3CLASS_FP32_PATH.is_file():
        assert health["defaultPipelineProfile"] == "sar_uav_3class"
        assert health["defaultPipelineModel"]["inputSize"] == [768, 768]
        assert profiles["sar_uav_3class"]["available"] is True
        assert profiles["sar_uav_int8"]["available"] is True
        assert profiles["sar_uav_v3"]["available"] is True
        assert profiles["default"].get("hiddenInUi") is True

        # Shared pipeline default (omitting model_profile) routes straight to V4 768px
        r_pipe = client.post("/api/simulate", json={"include_vision": True})
        assert r_pipe.status_code == 200
        v_pipe = r_pipe.json()["vision"]
        assert v_pipe["modelInfo"]["profileId"] == "sar_uav_3class"
        assert v_pipe["modelInfo"]["modelFile"] == "stormslice_sar_yolo11.onnx"
        assert v_pipe["modelInfo"]["inputSize"] == [768, 768]

        r_sar = client.post("/api/simulate", json={"model_profile": "sar_uav_3class", "include_vision": True})
        assert r_sar.status_code == 200
        v_sar = r_sar.json()["vision"]
        assert v_sar["modelInfo"]["modelFile"] == "stormslice_sar_yolo11.onnx"
        assert v_sar["modelInfo"]["isCustomSarTrained"] is True
        assert v_sar["modelInfo"]["numClasses"] == 3
        assert v_sar["modelInfo"]["inputSize"] == [768, 768]
        assert v_sar["modelInfo"]["testMetrics"]["mAP50"] >= 0.65
        assert v_sar["yoloInferenceMs"] > 0

        r_v3 = client.post("/api/simulate", json={"model_profile": "sar_uav_v3", "include_vision": True})
        assert r_v3.status_code == 200
        v_v3 = r_v3.json()["vision"]
        assert v_v3["modelInfo"]["profileId"] == "sar_uav_v3"
        assert v_v3["modelInfo"]["testMetrics"]["mAP50"] >= 0.59

        r_int8 = client.post("/api/simulate", json={"model_profile": "sar_uav_int8", "include_vision": True})
        assert r_int8.status_code == 200
        v_int8 = r_int8.json()["vision"]
        assert v_int8["modelInfo"]["modelFile"] == "stormslice_sar_yolo11_int8.onnx"
        assert v_int8["modelInfo"]["numClasses"] == 3
        assert v_int8["yoloInferenceMs"] > 0
    else:
        # When archived out of assets/models/, SAR profiles cleanly fall back to yolo11n.onnx
        assert profiles["sar_uav_3class"]["available"] is False
        assert profiles["sar_uav_int8"]["available"] is False
        r_fb = client.post("/api/simulate", json={"model_profile": "sar_uav_3class", "include_vision": True})
        assert r_fb.status_code == 200
        assert r_fb.json()["vision"]["modelInfo"]["modelFile"] == "yolo11n.onnx"


def test_nd13_privacy_mask_applies_to_uploaded_and_no_fake_landslide():
    import base64
    from core.edge_vision_codec import DEFAULT_SCENE_PATH

    try:
        image_data = base64.b64encode(DEFAULT_SCENE_PATH.read_bytes()).decode("ascii")
        res = client.post("/api/vision/upload", json={"imageDataUrl": image_data, "privacy_mask_enabled": True})
        assert res.status_code == 200
        vis = res.json()["vision"]
        assert vis["privacyNd13Applied"] is True
        assert vis["privacyMaskedTargets"] >= 1, "Uploaded image with humans must be privacy-masked!"
        assert all("landslide_hazard" not in t["yolo_classes"] for t in vis["targets"]), (
            "Synthetic landslide bbox must not appear on uploaded images"
        )
    finally:
        client.delete("/api/vision/upload")


def test_adaptive_c1_c6_estimator_predrop_and_offline_queue():
    from core.adaptive_controller import LinkTelemetrySample, MissionSessionTracker, NetworkStateEstimator

    est = NetworkStateEstimator()
    s1 = est.observe(LinkTelemetrySample(ts=1.0, rsrp_dbm=-88.0, rtt_ms=16.0, packet_loss_pct=0.2, uplink_mbps=32.0, prb_util_pct=45.0))
    assert s1["tier"] == "C1" and s1["linkDropRisk"] == "STABLE"

    s2 = est.observe(LinkTelemetrySample(ts=2.0, rsrp_dbm=-114.8, rtt_ms=340.0, packet_loss_pct=26.0, uplink_mbps=0.07, prb_util_pct=99.0))
    assert s2["tier"] == "C5" and s2["linkDropRisk"] == "IMMINENT_DROP"
    assert s2["triggerPreDropReport"] is True

    tracker = MissionSessionTracker()
    tracker.record_frame(
        targets=[{"id": "SAR-1", "label": "Person", "yolo_classes": ["person"], "confidence": 0.91, "urgency": "CRITICAL", "lat": 22.58, "lon": 103.91, "bbox": [10, 10, 50, 80]}],
        tier_id="C6",
        source_type="LIVE_CAMERA",
    )
    report = tracker.build_predrop_summary_report(reason="TEST_DROP")
    assert report["survivorsDetectedInMission"] is True
    assert report["wireKb"] < 1.5
    assert len(tracker.get_offline_queue()) == 1
    flushed = tracker.flush_offline_queue()
    assert flushed["flushedCount"] == 1
    assert len(tracker.get_offline_queue()) == 0


def test_c5_text_scene_codec_and_geo_projector():
    from core.edge_vision_codec import ensure_scene_image
    from core.geo_projector import UavTelemetry, project_bbox_to_ground
    from core.text_scene_codec import encode_text_scene_packet

    img = ensure_scene_image()
    pkt = encode_text_scene_packet(
        img,
        [{"id": "SAR-A1", "yolo_classes": ["person"], "bbox": [120, 140, 220, 260], "confidence": 0.9, "urgency": "CRITICAL", "lat": 22.584, "lon": 103.912}],
    )
    assert pkt["wireKb"] < 1.2
    assert len(pkt["packet"]["ter"]) == 144
    assert len(pkt["packet"]["thm"]) == 144
    assert pkt["objectCount"] == 1

    proj = project_bbox_to_ground(
        [420, 240, 520, 320],
        frame_w=960,
        frame_h=540,
        telem=UavTelemetry(uav_lat=22.5800, uav_lon=103.9100, altitude_m=60.0, gimbal_pitch_deg=-45.0, heading_deg=45.0),
    )
    assert 22.57 < proj["lat"] < 22.59
    assert 103.90 < proj["lon"] < 103.92
    assert 2.0 <= proj["cepMeters"] <= 30.0


def test_b1_b4_ablation_c1_c6_and_4g_5g_wifi_api():
    r = client.get("/api/benchmark?runs=15")
    assert r.status_code == 200
    body = r.json()
    assert len(body["c1C6"]) == 6
    assert len(body["b1B4"]) == 4
    assert len(body["radioTech"]) >= 5

    b1, b2, b3, b4 = body["b1B4"]
    assert b4["data_consumption_mb_min"] < b2["data_consumption_mb_min"] * 0.1
    assert b4["e2e_latency_ms"] < b3["e2e_latency_ms"] * 0.1
    assert b4["deadline_success_rate_pct"] >= 99.0
    assert b4["civilian_sos_delivery_pct"] >= 99.5

    # Verify C5 simulation returns textScene & Pre-Drop Report
    r_c5 = client.post("/api/simulate", json={"forced_tier": "C5", "include_vision": True})
    assert r_c5.status_code == 200
    d5 = r_c5.json()
    assert d5["metrics"]["adaptive_tier"] == "C5"
    assert d5["vision"]["textOnlyMode"] is True
    assert d5["vision"]["textScene"]["wireKb"] < 1.2
    assert d5["preDropReport"] is not None


def test_unified_live_frame_endpoint_demo_video_and_3class_replay():
    import base64
    from core.edge_vision_codec import DEFAULT_SCENE_PATH, SAR_3CLASS_FP32_PATH
    from scripts.replay_uav import PersonDetector

    img_b64 = base64.b64encode(DEFAULT_SCENE_PATH.read_bytes()).decode("ascii")
    res = client.post(
        "/api/vision/frame",
        json={"imageDataUrl": img_b64, "source_kind": "LIVE_CAMERA", "tier_id": "C5", "privacy_mask_enabled": True},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["vision"]["sourceType"] == "LIVE_CAMERA"
    assert body["vision"]["textOnlyMode"] is True
    assert body["vision"]["textScene"]["wireKb"] < 1.2

    vid = client.get("/api/demo-video")
    assert vid.status_code == 200 and vid.headers["content-type"] == "video/mp4"

    # Verify Dual-Pass + ByteTrack-lite keeps individual people separated & non-zero on blurred video frames (e.g. F50)
    import cv2, io
    from PIL import Image

    from core.video_io import open_video
    cap = open_video(str(ROOT / "assets" / "scenes" / "flood_uav_demo.mp4"))
    frame_people: list[int] = []
    for idx, fno in enumerate((0, 25, 50)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
        ok, bgr = cap.read()
        assert ok
        buf = io.BytesIO()
        Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG", quality=88)
        fb64 = base64.b64encode(buf.getvalue()).decode("ascii")
        vr = client.post(
            "/api/vision/frame",
            json={"imageDataUrl": fb64, "source_kind": "VIDEO_REPLAY", "tier_id": "C2", "reset_tracker": idx == 0},
        )
        assert vr.status_code == 200
        vtargets = vr.json()["vision"]["targets"]
        assert all(t["id"].startswith("TRK-") for t in vtargets)
        frame_people.append(sum("person" in t["yolo_classes"] for t in vtargets))
    cap.release()
    assert all(p >= 3 for p in frame_people), f"Expected >=3 tracked individuals per video frame, got {frame_people}"

    # Verify replay_uav.py cleanly supports 3-class SAR ONNX (from active dir or archive)
    sar_path = SAR_3CLASS_FP32_PATH if SAR_3CLASS_FP32_PATH.is_file() else (ROOT / "model_archive" / "sar_v2" / "stormslice_sar_yolo11.onnx")
    det = PersonDetector(sar_path, confidence=0.25)
    assert det.num_classes == 3
    assert set(det.class_map.values()) == {"person", "boat", "vehicle"}


def test_sahi_dual_model_fusion_profile_api():
    from core.edge_vision_codec import SAR_3CLASS_FP32_PATH

    health = client.get("/api/health").json()
    profiles = {p["id"]: p for p in health["availableModelProfiles"]}
    assert profiles["sar_sahi_fusion"]["available"] is SAR_3CLASS_FP32_PATH.is_file()

    res = client.post("/api/simulate", json={"model_profile": "sar_sahi_fusion", "include_vision": True})
    assert res.status_code == 200
    v = res.json()["vision"]
    assert v["modelInfo"]["profileId"] == "sar_sahi_fusion"
    assert v["yoloInferenceMs"] > 0
    assert len(v["targets"]) >= 2
