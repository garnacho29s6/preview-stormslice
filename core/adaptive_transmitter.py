"""Unified Adaptive Transmission Regulator (C1..C6) shared by Live UAV and C5 Scene Lab.

Goal: always minimize wire bytes while sending real imagery whenever the link supports it:
- C1 (>=2.0 Mbps, low RTT/loss): Full real image compressed to WebP Q82 (or JPEG if smaller).
- C2 (0.50..2.0 Mbps):           Compact real image (<=768px) compressed to WebP Q65.
- C3 (0.25..0.50 Mbps):          Real WebP Q55 ROI crops of detected targets + gzip metadata.
- C4 (0.12..0.25 Mbps):          Compact WebP Q34 ROI crops (<=144x108) + gzip metadata.
- C5 (0.005..0.12 Mbps):         Zero pixels — SS-TXT-2 semantic scene + gzip (~400-500 B).
- C6 (<0.005 Mbps / >=45% loss): Offline Store-and-Forward gzip queue + auto-flush on reconnect.
"""
from __future__ import annotations

import base64
import gzip
import io
import json
import time
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from core.c5_codec_v5 import build_v5_packet, deduplicate
from core.semantic_scene_v2 import wire

TIER_ORDER = ("C6", "C5", "C4", "C3", "C2", "C1")
TIER_RANK = {t: i for i, t in enumerate(TIER_ORDER)}


@dataclass(frozen=True)
class RegulatorDecision:
    tier: str                 # C1..C6
    mode: str                 # FULL_IMAGE_HQ | FULL_IMAGE_COMPACT | ROI_HQ | ROI_COMPACT | SEMANTIC_GZIP | OFFLINE_QUEUE
    label_vi: str
    codec: str                # webp | jpeg | webp+gzip | ss-txt-2+gzip | store-forward
    max_width: int
    webp_quality: int
    target_fps: float
    c5_budget: int
    reason_vi: str


_PROFILES: dict[str, tuple[str, str, str, int, int, float, int]] = {
    "C1": ("FULL_IMAGE_HQ", "Ảnh thật toàn khung (WebP chất lượng cao)", "webp", 1280, 82, 10.0, 1200),
    "C2": ("FULL_IMAGE_COMPACT", "Ảnh thật thu gọn (WebP tiết kiệm)", "webp", 768, 65, 6.0, 1200),
    "C3": ("ROI_HQ", "Cắt ROI đối tượng thật (WebP Q55 + gzip)", "webp+gzip", 260, 55, 4.0, 1200),
    "C4": ("ROI_COMPACT", "ROI siêu nén 4G (WebP Q34 + gzip)", "webp+gzip", 144, 34, 2.0, 600),
    "C5": ("SEMANTIC_GZIP", "Ngữ nghĩa SS-TXT-2 + gzip (Sa bàn 2.5D)", "ss-txt-2+gzip", 0, 0, 2.0, 1200),
    "C6": ("OFFLINE_QUEUE", "Mất mạng — Lưu đệm Store-and-Forward", "store-forward", 0, 0, 0.5, 600),
}


def classify_tier(uplink_mbps: float, rtt_ms: float = 25.0, packet_loss_pct: float = 0.0) -> tuple[str, str]:
    """Select ideal tier from instantaneous link telemetry (no hysteresis)."""
    ul = max(0.0, float(uplink_mbps))
    rtt = max(0.0, float(rtt_ms))
    loss = max(0.0, float(packet_loss_pct))
    if ul < 0.005 or loss >= 45.0:
        return "C6", f"Mất kết nối ({ul:.3f} Mbps, loss {loss:.0f}%)"
    if ul < 0.12 or loss >= 22.0 or rtt >= 450.0:
        return "C5", f"Mạng cực yếu ({ul * 1000:.0f} kbps, RTT {rtt:.0f} ms, loss {loss:.1f}%)"
    if ul < 0.25 or loss >= 14.0 or rtt >= 320.0:
        return "C4", f"Băng thông 4G yếu ({ul:.2f} Mbps, RTT {rtt:.0f} ms)"
    if ul < 0.50 or loss >= 8.0 or rtt >= 220.0:
        return "C3", f"Băng thông thấp ({ul:.2f} Mbps) — chỉ truyền ROI thật"
    if ul < 2.0 or loss >= 3.0 or rtt >= 150.0:
        return "C2", f"Mạng trung bình ({ul:.2f} Mbps) — ảnh thật thu gọn WebP"
    return "C1", f"Mạng ổn định ({ul:.2f} Mbps, RTT {rtt:.0f} ms) — ảnh thật WebP chất lượng cao"


class AdaptiveRegulator:
    """Stateful transmission regulator with fast-downgrade / slow-upgrade hysteresis."""

    def __init__(self, upgrade_hold: int = 2) -> None:
        self.upgrade_hold = max(1, int(upgrade_hold))
        self.current_tier: str | None = None
        self._better_streak = 0

    def reset(self) -> None:
        self.current_tier = None
        self._better_streak = 0

    def decide(
        self,
        uplink_mbps: float,
        rtt_ms: float = 25.0,
        packet_loss_pct: float = 0.0,
        *,
        forced_tier: str | None = None,
    ) -> RegulatorDecision:
        if forced_tier and forced_tier.upper() in _PROFILES:
            t = forced_tier.upper()
            self.current_tier = t
            self._better_streak = 0
            reason = f"Chế độ chọn thủ công ({t})"
        else:
            raw_tier, reason = classify_tier(uplink_mbps, rtt_ms, packet_loss_pct)
            if self.current_tier is None:
                t = raw_tier
                self._better_streak = 0
            elif TIER_RANK[raw_tier] <= TIER_RANK[self.current_tier]:
                # Immediate downgrade (or same tier) so weak links never stall.
                t = raw_tier
                self._better_streak = 0
            else:
                # Hold upgrades until the link stays consistently healthier.
                self._better_streak += 1
                if self._better_streak >= self.upgrade_hold:
                    t = raw_tier
                    self._better_streak = 0
                else:
                    t = self.current_tier
                    reason = f"Giữ {t} chờ mạng ổn định ({self._better_streak}/{self.upgrade_hold})"
            self.current_tier = t

        mode, label_vi, codec, max_w, q, fps, budget = _PROFILES[t]
        return RegulatorDecision(
            tier=t,
            mode=mode,
            label_vi=label_vi,
            codec=codec,
            max_width=max_w,
            webp_quality=q,
            target_fps=fps,
            c5_budget=budget,
            reason_vi=reason,
        )


def encode_best_real_image(
    rgb: np.ndarray,
    *,
    orig_jpeg_bytes: bytes | None = None,
    max_width: int = 1280,
    webp_quality: int = 82,
) -> dict[str, Any]:
    """Encode a real RGB frame to WebP (or keep original JPEG if smaller & unresized)."""
    h, w = rgb.shape[:2]
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    resized = False
    if max_width > 0 and w > max_width:
        nh = max(2, round(h * max_width / w))
        im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
        resized = True

    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=int(np.clip(webp_quality, 20, 95)), method=6)
    webp_bytes = buf.getvalue()

    if (not resized) and orig_jpeg_bytes is not None and len(orig_jpeg_bytes) < len(webp_bytes):
        chosen = orig_jpeg_bytes
        mime = "image/jpeg"
        codec = "jpeg"
    else:
        chosen = webp_bytes
        mime = "image/webp"
        codec = f"webp-q{webp_quality}"

    # Measure genuine PSNR on the encoded resolution
    with Image.open(io.BytesIO(chosen)) as dec:
        dec_arr = np.asarray(dec.convert("RGB"), dtype=np.float32)
    ref_arr = np.asarray(im, dtype=np.float32)
    mse = float(np.mean((ref_arr - dec_arr) ** 2))
    psnr_db = 48.0 if mse < 1e-6 else round(float(10.0 * np.log10((255.0 ** 2) / mse)), 2)

    return {
        "bytes": chosen,
        "wireBytes": len(chosen),
        "mime": mime,
        "codec": codec,
        "width": im.width,
        "height": im.height,
        "psnrDb": psnr_db,
        "dataUrl": f"data:{mime};base64," + base64.b64encode(chosen).decode("ascii"),
    }


def transcode_jpeg_to_webp_if_smaller(jpeg_bytes: bytes, *, quality: int = 75, max_width: int = 0) -> tuple[bytes, str]:
    """Fast OpenCV WebP transcoder for Live UAV VIDEO mode; falls back to JPEG if WebP isn't smaller."""
    bgr = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return jpeg_bytes, "image/jpeg"
    h, w = bgr.shape[:2]
    resized = False
    if max_width > 0 and w > max_width:
        bgr = cv2.resize(bgr, (max_width, max(2, round(h * max_width / w))), interpolation=cv2.INTER_AREA)
        resized = True
    ok, enc = cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, int(np.clip(quality, 25, 92))])
    if not ok:
        return jpeg_bytes, "image/jpeg"
    webp = enc.tobytes()
    if (not resized) and len(webp) >= len(jpeg_bytes):
        return jpeg_bytes, "image/jpeg"
    return webp, "image/webp"


def encode_roi_bundle(
    rgb: np.ndarray,
    detections: list[dict[str, Any]],
    *,
    max_crop_w: int = 240,
    webp_quality: int = 55,
    max_crops: int = 12,
) -> dict[str, Any]:
    """Crop real detected targets to WebP + gzip-compressed metadata envelope."""
    h, w = rgb.shape[:2]
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    det = deduplicate(detections)
    crops: list[dict[str, Any]] = []
    meta_objects: list[dict[str, Any]] = []
    roi_bytes = 0

    for idx, d in enumerate(det[:max_crops], 1):
        cname = d.get("class_name")
        if cname not in ("person", "boat", "car", "truck", "bus", "vehicle"):
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
        pad_x = max(6, int((x2 - x1) * 0.25))
        pad_y = max(6, int((y2 - y1) * 0.25))
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
            continue
        patch = im.crop((cx1, cy1, cx2, cy2))
        patch.thumbnail((max_crop_w, max(72, round(max_crop_w * 0.75))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        patch.save(buf, format="WEBP", quality=int(np.clip(webp_quality, 24, 90)), method=6)
        wb = buf.getvalue()
        roi_bytes += len(wb)
        item_meta = {
            "id": idx,
            "class": cname,
            "conf": round(float(d.get("conf", 0.0)) * 100),
            "bboxNorm": [round(cx1 / w, 4), round(cy1 / h, 4), round(cx2 / w, 4), round(cy2 / h, 4)],
            "webpBytes": len(wb),
        }
        meta_objects.append(item_meta)
        crops.append({
            **item_meta,
            "dataUrl": "data:image/webp;base64," + base64.b64encode(wb).decode("ascii"),
        })

    meta_raw = json.dumps({"w": w, "h": h, "o": meta_objects}, separators=(",", ":")).encode("ascii")
    meta_gz = gzip.compress(meta_raw, compresslevel=9, mtime=0)
    meta_wire = min(len(meta_raw), len(meta_gz))
    return {
        "crops": crops,
        "roiWebpBytes": roi_bytes,
        "metaJsonBytes": len(meta_raw),
        "metaWireBytes": meta_wire,
        "wireBytes": roi_bytes + meta_wire,
        "width": w,
        "height": h,
        "codec": f"webp-q{webp_quality}+gzip",
    }


def encode_c5_gzip_bundle(
    rgb: np.ndarray,
    detections: list[dict[str, Any]],
    mask: np.ndarray | None,
    *,
    seq: int = 1,
    budget: int = 1200,
) -> dict[str, Any]:
    """Encode SS-TXT-2 packet + gzip transport compression (zero pixels)."""
    packet, quality, filtered = build_v5_packet(rgb, detections, mask, seq=seq, budget=budget)
    raw = wire(packet)
    gz = gzip.compress(raw, compresslevel=9, mtime=0)
    use_gz = len(gz) < len(raw)
    wire_body = gz if use_gz else raw
    return {
        "packet": packet,
        "jsonBytes": len(raw),
        "wireBytes": len(wire_body),
        "contentEncoding": "gzip" if use_gz else "identity",
        "codec": "ss-txt-2+gzip" if use_gz else "ss-txt-2",
        "quality": quality,
        "objects": len(packet["o"]),
        "detectionsUsed": len(filtered),
    }


def regulate_scene(
    rgb: np.ndarray,
    orig_jpeg_bytes: bytes,
    detections: list[dict[str, Any]],
    mask: np.ndarray | None,
    *,
    uplink_mbps: float,
    rtt_ms: float = 25.0,
    packet_loss_pct: float = 0.0,
    forced_tier: str | None = None,
    terrain_source: str = "detection-guided",
    seq: int = 1,
    regulator: AdaptiveRegulator | None = None,
) -> dict[str, Any]:
    """Run the full adaptive regulation pipeline on a real scene and return honest byte accounting."""
    reg = regulator or AdaptiveRegulator(upgrade_hold=1)
    dec = reg.decide(uplink_mbps, rtt_ms, packet_loss_pct, forced_tier=forced_tier)
    orig_bytes = len(orig_jpeg_bytes)

    result: dict[str, Any] = {
        "decision": asdict(dec),
        "network": {
            "uplinkMbps": round(float(uplink_mbps), 3),
            "rttMs": round(float(rtt_ms), 1),
            "packetLossPct": round(float(packet_loss_pct), 1),
        },
        "origJpegBytes": orig_bytes,
        "terrainSource": terrain_source,
        "timestampMs": int(time.time() * 1000),
    }

    if dec.tier in ("C1", "C2"):
        img_out = encode_best_real_image(
            rgb,
            orig_jpeg_bytes=orig_jpeg_bytes if dec.tier == "C1" else None,
            max_width=dec.max_width,
            webp_quality=dec.webp_quality,
        )
        wire_bytes = img_out["wireBytes"]
        # Also include lightweight detection overlay boxes (gzipped) so command sees AI boxes on real photo
        h, w = rgb.shape[:2]
        boxes = [
            {
                "id": i,
                "class": d.get("class_name"),
                "conf": round(float(d.get("conf", 0.0)) * 100),
                "bboxNorm": [round(d["bbox"][0] / w, 4), round(d["bbox"][1] / h, 4), round(d["bbox"][2] / w, 4), round(d["bbox"][3] / h, 4)],
            }
            for i, d in enumerate(deduplicate(detections), 1)
            if d.get("class_name") in ("person", "boat", "car", "truck", "bus", "vehicle")
        ]
        meta_gz = gzip.compress(json.dumps(boxes, separators=(",", ":")).encode("ascii"), compresslevel=9, mtime=0)
        total_wire = wire_bytes + len(meta_gz)
        result.update({
            "wireBytes": total_wire,
            "imageBytes": wire_bytes,
            "metaBytes": len(meta_gz),
            "codec": f"{img_out['codec']}+gzip-meta",
            "psnrDb": img_out["psnrDb"],
            "resolution": [img_out["width"], img_out["height"]],
            "imageDataUrl": img_out["dataUrl"],
            "boxes": boxes,
            "packet": None,
        })
    elif dec.tier in ("C3", "C4"):
        roi = encode_roi_bundle(rgb, detections, max_crop_w=dec.max_width, webp_quality=dec.webp_quality)
        result.update({
            "wireBytes": roi["wireBytes"],
            "roiWebpBytes": roi["roiWebpBytes"],
            "metaBytes": roi["metaWireBytes"],
            "codec": roi["codec"],
            "resolution": [roi["width"], roi["height"]],
            "crops": roi["crops"],
            "packet": None,
        })
    elif dec.tier == "C5":
        c5 = encode_c5_gzip_bundle(rgb, detections, mask, seq=seq, budget=dec.c5_budget)
        result.update({
            "wireBytes": c5["wireBytes"],
            "jsonBytes": c5["jsonBytes"],
            "contentEncoding": c5["contentEncoding"],
            "codec": c5["codec"],
            "packet": c5["packet"],
            "objects": c5["objects"],
        })
    else:  # C6 OFFLINE_QUEUE
        c5 = encode_c5_gzip_bundle(rgb, detections, mask, seq=seq, budget=dec.c5_budget)
        result.update({
            "wireBytes": 0,
            "bufferedBytes": c5["wireBytes"],
            "jsonBytes": c5["jsonBytes"],
            "contentEncoding": c5["contentEncoding"],
            "codec": "store-forward+gzip",
            "packet": c5["packet"],
            "objects": c5["objects"],
        })

    wire_b = result["wireBytes"]
    result["savingVsJpegPct"] = round((1.0 - wire_b / max(orig_bytes, 1)) * 100.0, 2)
    result["estimatedBitrateKbps"] = round(wire_b * 8.0 * dec.target_fps / 1000.0, 2)
    return result
