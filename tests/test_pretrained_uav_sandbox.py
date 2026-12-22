"""Automated tests for the standalone Open-Source Pretrained UAV/SAR Model Sandbox (`test_pretrained_uav/`)."""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SANDBOX_DIR = ROOT / "test_pretrained_uav"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SANDBOX_DIR) not in sys.path:
    sys.path.insert(0, str(SANDBOX_DIR))

from test_pretrained_uav.server import DEMO_IMG, app as sandbox_app  # noqa: E402

client = TestClient(sandbox_app)

import pytest  # noqa: E402
from test_pretrained_uav.detector import VISDRONE_ONNX, SEADRONESSEE_ONNX  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (VISDRONE_ONNX.is_file() and SEADRONESSEE_ONNX.is_file()),
    reason="Optional pretrained ONNX weights not downloaded (run test_pretrained_uav/download_models.py)",
)


def _decode_webp_data_url(data_url: str) -> Image.Image:
    assert data_url.startswith("data:image/webp;base64,")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    im = Image.open(io.BytesIO(raw))
    im.load()
    return im


def test_pretrained_sandbox_ui_models_and_demo_video():
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "VisDrone YOLO26s" in r_idx.text

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    body = r_models.json()
    assert body["ok"] is True
    assert body["visdroneReady"] is True, "Missing visdrone_yolo26s_1344x768.onnx"
    assert body["seadronesseeReady"] is True, "Missing seadronessee_yolov8s_960.onnx"
    for mid in ("opensource_sar_fusion", "visdrone_yolo26s", "seadronessee_yolov8s", "stormslice_sahi"):
        assert mid in body["models"]

    r_vid = client.get("/api/demo-video")
    assert r_vid.status_code == 200
    assert r_vid.headers["content-type"] == "video/mp4"


def test_pretrained_detect_all_models_and_privacy_mask():
    img_b64 = base64.b64encode(DEMO_IMG.read_bytes()).decode("ascii")
    data_url = f"data:image/png;base64,{img_b64}"

    for mid in ("opensource_sar_fusion", "visdrone_yolo26s", "seadronessee_yolov8s", "stormslice_sahi"):
        r = client.post(
            "/api/detect",
            json={
                "imageDataUrl": data_url,
                "modelId": mid,
                "conf": 0.25,
                "filterWatermark": True,
                "privacyMask": (mid == "opensource_sar_fusion"),
            },
        )
        assert r.status_code == 200, f"{mid} failed: {r.text}"
        res = r.json()
        assert res["modelId"] == mid
        assert res["inferenceMs"] > 0
        assert set(res["counts"].keys()) == {"person", "boat", "other"}
        im = _decode_webp_data_url(res["annotatedDataUrl"])
        assert im.width > 100 and im.height > 100

    # Verify default (imageDataUrl=None) loads demo image cleanly
    r_def = client.post("/api/detect", json={"modelId": "opensource_sar_fusion"})
    assert r_def.status_code == 200
    assert r_def.json()["counts"]["person"] + r_def.json()["counts"]["boat"] >= 1


def test_pretrained_compare_four_models_side_by_side():
    r = client.post(
        "/api/compare",
        json={"imageDataUrl": None, "conf": 0.25, "filterWatermark": True, "privacyMask": False},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    results = data["results"]
    assert len(results) == 4
    ids = [item["modelId"] for item in results]
    assert ids == [
        "opensource_sar_fusion",
        "visdrone_yolo26s",
        "seadronessee_yolov8s",
        "stormslice_sahi",
    ]
    for item in results:
        assert "error" not in item, f"{item['modelId']} errored: {item.get('error')}"
        assert item["inferenceMs"] > 0
        _decode_webp_data_url(item["annotatedDataUrl"])
