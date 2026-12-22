"""Automated verification tests for the standalone Android & UAV Video Field Test Harness (`test_android_uav/`)."""
from __future__ import annotations

import base64
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
HARNESS_DIR = ROOT / "test_android_uav"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HARNESS_DIR))

from android_bridge import ensure_self_signed_cert, get_laptop_lan_ips  # noqa: E402
from localization import PhoneUavState, estimate_visual_distance_m, localize_detected_targets  # noqa: E402
from test_android_uav.server import app as harness_app  # noqa: E402
from core.edge_vision_codec import DEFAULT_SCENE_PATH  # noqa: E402

client = TestClient(harness_app)


def test_self_signed_tls_cert_and_lan_ip_detection():
    ips = get_laptop_lan_ips()
    assert len(ips) >= 1
    certs = ensure_self_signed_cert(ips)
    assert certs is not None, "Expected OpenSSL to generate self-signed HTTPS cert for Android Wi-Fi"
    cert_path, key_path = certs
    assert cert_path.is_file() and cert_path.stat().st_size > 500
    assert key_path.is_file() and key_path.stat().st_size > 500


def test_hybrid_distance_ground_plane_and_eye_level_optical():
    # Case A: High-altitude / balcony UAV (altitude=40m, pitch=-45deg) -> Ground-Plane Projection
    uav_high = PhoneUavState(
        phone_ip="192.168.1.55",
        lat=22.5835,
        lon=103.9130,
        altitude_m=40.0,
        gimbal_pitch_deg=-45.0,
        heading_deg=30.0,
        gps_accuracy_m=4.0,
        gps_source="BROWSER_GPS",
    )
    res_high = localize_detected_targets(
        [{"id": "SAR-1", "yolo_classes": ["person"], "bbox": [430, 210, 510, 310], "confidence": 0.9}],
        frame_w=960,
        frame_h=540,
        uav=uav_high,
        ref_coord=(22.5838, 103.9132),
    )
    t_high = res_high[0]
    assert t_high["distance_method"] == "GROUND_PLANE_PROJECTION"
    assert 20.0 < t_high["slant_distance_m"] < 120.0
    assert t_high["lat"] is not None and t_high["lon"] is not None
    assert t_high["cep_meters"] > 0
    assert t_high["ref_coord_error_m"] is not None

    # Case B: Eye-level desk Android test (altitude=1.6m, pitch=-5deg) -> Optical Height + Compass
    uav_desk = PhoneUavState(
        phone_ip="192.168.1.55",
        lat=21.0285,
        lon=105.8048,
        altitude_m=1.6,
        gimbal_pitch_deg=-5.0,
        heading_deg=90.0,
        gps_accuracy_m=5.0,
        gps_source="BROWSER_GPS",
    )
    res_desk = localize_detected_targets(
        [{"id": "SAR-2", "yolo_classes": ["person"], "bbox": [440, 120, 520, 420], "confidence": 0.92}],
        frame_w=960,
        frame_h=540,
        uav=uav_desk,
        ref_coord=(21.0285, 105.80485),
    )
    t_desk = res_desk[0]
    assert t_desk["distance_method"] == "OPTICAL_HEIGHT_PLUS_COMPASS"
    assert 1.0 < t_desk["slant_distance_m"] < 15.0
    assert t_desk["lon"] > uav_desk.lon  # Heading 90° East -> target is East of phone
    assert estimate_visual_distance_m([440, 120, 520, 420], frame_h=540, vfov_deg=46.0, classes=["person"]) > 1.0


def test_android_ingest_reference_crosscheck_video_and_csv_export():
    # 1. Verify Console & Mobile pages + /api/info + built-in sample video
    assert client.get("/").status_code == 200
    assert client.get("/mobile").status_code == 200
    info = client.get("/api/info").json()
    assert info["ok"] is True
    assert any(v["name"] == "flood_uav_demo.mp4" for v in info["sampleVideos"])
    vid = client.get("/api/sample-video/flood_uav_demo.mp4")
    assert vid.status_code == 200 and vid.headers["content-type"] == "video/mp4"

    # 2. Set Reference Ground-Truth Coordinate for live cross-check
    r_ref = client.post("/api/reference", json={"lat": 22.5841, "lon": 103.9135, "label": "Mục tiêu chuẩn"})
    assert r_ref.status_code == 200 and r_ref.json()["referenceCoord"]["lat"] == 22.5841

    # 3. Simulate live Android browser sending Camera + Real Phone IP + GPS + Compass + Pitch
    img_b64 = base64.b64encode(DEFAULT_SCENE_PATH.read_bytes()).decode("ascii")
    r_mob = client.post(
        "/api/ingest/frame",
        json={
            "imageDataUrl": f"data:image/png;base64,{img_b64}",
            "source": "ANDROID_BROWSER",
            "deviceName": "Pixel-8-Test",
            "phoneIpHint": "192.178.4.88",
            "lat": 22.5835,
            "lon": 103.9130,
            "gpsAccuracyM": 4.2,
            "gpsSource": "BROWSER_GPS",
            "altitudeM": 35.0,
            "pitchDeg": -40.0,
            "headingDeg": 30.0,
        },
    )
    assert r_mob.status_code == 200
    mob_body = r_mob.json()
    assert mob_body["ok"] is True
    assert mob_body["phoneIp"] == "192.178.4.88"
    assert mob_body["targetCount"] >= 2
    first_t = mob_body["targets"][0]
    assert first_t["slantDistanceM"] > 0
    assert first_t["lat"] is not None and first_t["lon"] is not None
    assert first_t["refErrorM"] is not None

    # 4. Simulate Sample Video Replay frame ingest & verify WebSocket console + CSV export
    with client.websocket_connect("/ws/console") as ws:
        initial = ws.receive_json()
        assert initial["type"] == "field_frame"
        assert initial["uav"]["phone_ip"] == "192.178.4.88"
        assert initial["camaraLocationCheck"]["verificationResult"] == "TRUE"

    r_vid = client.post(
        "/api/ingest/frame",
        json={
            "imageDataUrl": f"data:image/png;base64,{img_b64}",
            "source": "VIDEO_REPLAY",
            "deviceName": "flood_uav_demo.mp4",
        },
    )
    assert r_vid.status_code == 200
    vid_pkt = r_vid.json()
    assert vid_pkt["source"] == "VIDEO_REPLAY"
    assert len(vid_pkt["targets"]) >= 2

    csv_resp = client.get("/api/logs/export.csv")
    assert csv_resp.status_code == 200
    assert "phoneIp,deviceName" in csv_resp.text
    assert "192.178.4.88" in csv_resp.text
