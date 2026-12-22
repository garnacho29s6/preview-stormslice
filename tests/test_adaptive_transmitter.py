"""Tests for the unified Adaptive Transmission Regulator (C1..C6) and Live/C5 integration."""
from __future__ import annotations

import io
import json
import struct
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from core.adaptive_transmitter import (
    AdaptiveRegulator,
    encode_best_real_image,
    regulate_scene,
    transcode_jpeg_to_webp_if_smaller,
)
from core.live_stream import Frame, LiveEngine, StreamSelector, now_ms


def _synthetic_scene():
    rng = np.random.default_rng(7)
    rgb = rng.integers(50, 210, size=(360, 640, 3), dtype=np.uint8)
    rgb[:, :220] = [195, 165, 115]
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
    mask = np.ones((180, 320), dtype=np.uint8)
    mask[:, 120:] = 4
    dets = [
        {"class_name": "person", "bbox": [80, 120, 120, 210], "conf": 0.88},
        {"class_name": "boat", "bbox": [140, 180, 220, 230], "conf": 0.82},
    ]
    return rgb, buf.getvalue(), dets, mask


def test_regulator_hysteresis_fast_downgrade_slow_upgrade():
    reg = AdaptiveRegulator(upgrade_hold=2)
    assert reg.decide(5.0, 20, 0).tier == "C1"
    # Immediate downgrade on link drop
    assert reg.decide(0.06, 350, 18).tier == "C5"
    # First healthy reading holds C5 (anti-flicker)
    assert reg.decide(5.0, 20, 0).tier == "C5"
    # Second consecutive healthy reading upgrades cleanly to C1
    assert reg.decide(5.0, 20, 0).tier == "C1"


def test_regulate_scene_monotonic_byte_reduction_c1_to_c6():
    rgb, orig_jpg, dets, mask = _synthetic_scene()
    c1 = regulate_scene(rgb, orig_jpg, dets, mask, uplink_mbps=6.0, rtt_ms=20, packet_loss_pct=0)
    c2 = regulate_scene(rgb, orig_jpg, dets, mask, uplink_mbps=1.0, rtt_ms=80, packet_loss_pct=2)
    c3 = regulate_scene(rgb, orig_jpg, dets, mask, uplink_mbps=0.35, rtt_ms=160, packet_loss_pct=5)
    c5 = regulate_scene(rgb, orig_jpg, dets, mask, uplink_mbps=0.06, rtt_ms=350, packet_loss_pct=18)
    c6 = regulate_scene(rgb, orig_jpg, dets, mask, uplink_mbps=0.0, rtt_ms=999, packet_loss_pct=100)

    assert c1["decision"]["tier"] == "C1" and c1["imageDataUrl"].startswith("data:image/")
    assert c2["decision"]["tier"] == "C2" and c2["imageDataUrl"].startswith("data:image/")
    assert c3["decision"]["tier"] == "C3" and len(c3["crops"]) == 2
    assert c5["decision"]["tier"] == "C5" and c5["packet"] is not None and c5["wireBytes"] <= 1200
    assert c6["decision"]["tier"] == "C6" and c6["wireBytes"] == 0 and c6["bufferedBytes"] > 0

    # Progressive bandwidth saving from full image -> ROI -> semantic gzip
    assert c1["wireBytes"] > c3["wireBytes"] > c5["wireBytes"] > 0
    assert c5["savingVsJpegPct"] > 95.0


def test_live_selector_uses_webp_compression_on_constrained_good_profile():
    # Use a realistic smooth image (typical ~10-20 KB JPEG) so 5 Mbps 'good' stays in VIDEO mode
    arr = np.full((360, 640, 3), [170, 145, 110], dtype=np.uint8)
    arr[40:160, 40:260] = [60, 110, 75]
    arr[180:320, 320:580] = [140, 75, 65]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=88)
    orig_jpg = buf.getvalue()
    e = LiveEngine(lambda im: ([{"class_name": "person", "conf": 0.9, "bbox": [50, 50, 120, 180]}], 8.0))
    f = Frame(1, orig_jpg, time.monotonic(), now_ms(), None)
    r = e._infer(f)
    r["objects"][0]["id"] = "T1"
    e.set_profile("good")  # 5 Mbps constrained profile (non-LAN)
    status = {"active": True, "network": e.network(), "settings": {"fps": 10}, "sourceMbps": 1.2, "ackRttMs": 20}
    sel = StreamSelector()
    sel.choose(f, r, status)
    sel.last -= 1
    raw = sel.choose(f, r, status)
    assert raw is not None
    hlen = struct.unpack(">I", raw[:4])[0]
    hdr = json.loads(raw[4:4 + hlen])
    body = raw[4 + hlen:]
    assert hdr["mode"] == "VIDEO"
    assert hdr["mime"] == "image/webp"
    assert len(body) < len(orig_jpg)
    assert hdr["savedBytes"] == len(orig_jpg) - len(body)


def test_transmit_regulate_api_end_to_end_and_offline_flush():
    with TestClient(app) as c:
        r_list = c.get("/api/transmit/scenes")
        assert r_list.status_code == 200
        names = [s["name"] for s in r_list.json()["scenes"]]
        assert "Bao-Lu-Thanh-Hoa.jpg" in names

        # C1 -> real WebP photo
        r1 = c.post("/api/transmit/regulate", json={"image": "Bao-Lu-Thanh-Hoa.jpg", "uplinkMbps": 5.0, "rttMs": 20, "packetLossPct": 0, "resetQueue": True})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["decision"]["tier"] == "C1" and d1["imageDataUrl"].startswith("data:image/")

        # C3 -> real ROI crops
        r3 = c.post("/api/transmit/regulate", json={"image": "Bao-Lu-Thanh-Hoa.jpg", "uplinkMbps": 0.32, "rttMs": 180, "packetLossPct": 6})
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["decision"]["tier"] == "C3" and len(d3["crops"]) >= 1
        assert d3["wireBytes"] < d1["wireBytes"]

        # C5 -> SS-TXT-2 + gzip (~450-550 B) and synced to /api/scene
        r5 = c.post("/api/transmit/regulate", json={"image": "Bao-Lu-Thanh-Hoa.jpg", "uplinkMbps": 0.06, "rttMs": 360, "packetLossPct": 18})
        assert r5.status_code == 200
        d5 = r5.json()
        assert d5["decision"]["tier"] == "C5" and d5["contentEncoding"] == "gzip"
        assert d5["wireBytes"] < d5["jsonBytes"] <= 1200
        assert c.get("/api/scene").json()["receivedBytes"] == d5["wireBytes"]

        # C6 -> offline queue buffers packet, then reconnect flushes it
        r6 = c.post("/api/transmit/regulate", json={"image": "Bao-Lu-Thanh-Hoa.jpg", "uplinkMbps": 0.0, "rttMs": 999, "packetLossPct": 100})
        assert r6.status_code == 200 and r6.json()["offlineQueueSize"] == 1 and r6.json()["wireBytes"] == 0
        r_rec = c.post("/api/transmit/regulate", json={"image": "Bao-Lu-Thanh-Hoa.jpg", "uplinkMbps": 5.0, "rttMs": 20, "packetLossPct": 0})
        assert r_rec.status_code == 200 and r_rec.json()["flushedCount"] == 1 and r_rec.json()["offlineQueueSize"] == 0

        # Path traversal guard
        assert c.post("/api/transmit/regulate", json={"image": "../server.py"}).status_code == 404
