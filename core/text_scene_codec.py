"""Ultra-Low-Bandwidth Text Scene Codec (C5) -> Thermal & 2.5D/3D Visual Reconstruction.

When cellular bandwidth collapses below ~80-100 kbps (Tier C5), transmitting even compressed
JPEG/WebP crops risks stalling or timing out. This codec extracts a deterministic, compact
text/JSON scene descriptor (~0.5 - 1.2 KB total wire size, >99.98% savings vs 47.9 Mbps raw):
- 16 x 9 coarse semantic terrain grid (144 chars: W=flood water, R=roof/structure, V=vegetation, H=warm/rescue)
- 16 x 9 coarse thermal-elevation intensity map (144 base-36 chars, 0..35)
- Compact list of YOLO-detected rescue targets (class, normalized bbox, confidence, urgency, GPS)

The Command Center Dashboard decodes this pure text stream in real time into either:
1. Reconstructed Thermal Scan Video (FLIR Inferno colormap interpolation + glowing human/boat signatures)
2. Reconstructed Isometric 2.5D/3D Tactical Flood Scene (water plane, rooftops, elevated target beacons)
"""
from __future__ import annotations

import json
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

GRID_W = 16
GRID_H = 9
BASE36_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"

CLASS_TO_CODE = {
    "person": "P",
    "lifejacket": "P",
    "boat": "B",
    "car": "V",
    "truck": "V",
    "bus": "V",
    "vehicle": "V",
    "landslide_hazard": "L",
}
URG_TO_CODE = {"CRITICAL": "C", "HIGH": "H", "UNVERIFIED": "U"}


def _to_base36(val_0_35: int) -> str:
    idx = max(0, min(35, int(val_0_35)))
    return BASE36_ALPHABET[idx]


def encode_text_scene_packet(
    img: Image.Image,
    targets: list[dict[str, Any]],
    *,
    frame_seq: int = 1,
    tier_id: str = "C5",
) -> dict[str, Any]:
    """Encode an RGB frame + YOLO target list into a <1.2 KB pure-text scene reconstruction packet."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h_img, w_img = rgb.shape[:2]

    # Downsample to 16x9 coarse semantic grid (fast <0.5 ms)
    small_rgb = cv2.resize(rgb, (GRID_W, GRID_H), interpolation=cv2.INTER_AREA)
    small_hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)
    small_gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    terrain_chars: list[str] = []
    heat_grid = np.clip((small_gray / 255.0) * 18.0 + 3.0, 2.0, 22.0)

    for gy in range(GRID_H):
        for gx in range(GRID_W):
            r, g, b = int(small_rgb[gy, gx, 0]), int(small_rgb[gy, gx, 1]), int(small_rgb[gy, gx, 2])
            h, s, v = int(small_hsv[gy, gx, 0]), int(small_hsv[gy, gx, 1]), int(small_hsv[gy, gx, 2])
            # Classify coarse flood terrain cell
            if ((h <= 16 or h >= 170) and s >= 120 and r >= 150) or (r - b >= 85 and r >= 165):
                terrain_chars.append("H")  # Warm / bright orange rescue vest or rooftop beacon
                heat_grid[gy, gx] = max(heat_grid[gy, gx], 28.0)
            elif 32 <= h <= 88 and s >= 45 and g >= r and g >= b:
                terrain_chars.append("V")  # Vegetation / hillside / embankment
                heat_grid[gy, gx] = min(heat_grid[gy, gx], 14.0)
            elif v >= 135 and s <= 85:
                terrain_chars.append("R")  # Roof / concrete / dry structure
                heat_grid[gy, gx] = max(heat_grid[gy, gx], 17.0)
            else:
                terrain_chars.append("W")  # Flood water / muddy river surface
                heat_grid[gy, gx] = min(heat_grid[gy, gx], 9.0)

    # Boost thermal signature & mark cells directly covered by YOLO human/boat detections
    compact_objs: list[list[Any]] = []
    for t in targets:
        bbox = t.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = bbox
        nx = round(x1 / max(w_img, 1), 3)
        ny = round(y1 / max(h_img, 1), 3)
        nw = round((x2 - x1) / max(w_img, 1), 3)
        nh = round((y2 - y1) / max(h_img, 1), 3)

        classes = t.get("yolo_classes") or t.get("classes") or []
        cls_code = "P"
        for c in ("person", "lifejacket", "boat", "car", "truck", "bus", "vehicle", "landslide_hazard"):
            if c in classes:
                cls_code = CLASS_TO_CODE[c]
                break

        urg_code = URG_TO_CODE.get(str(t.get("urgency", "UNVERIFIED")), "U")
        conf_pct = int(round(float(t.get("confidence", 0.5)) * 100))
        lat = round(float(t["lat"]), 5) if t.get("lat") is not None else None
        lon = round(float(t["lon"]), 5) if t.get("lon") is not None else None

        compact_objs.append([
            str(t.get("id", "T1")),
            cls_code,
            nx,
            ny,
            nw,
            nh,
            conf_pct,
            urg_code,
            lat,
            lon,
        ])

        # Project thermal spike onto the 16x9 heatmap grid
        cx_g = int(np.clip((nx + nw * 0.5) * GRID_W, 0, GRID_W - 1))
        cy_g = int(np.clip((ny + nh * 0.5) * GRID_H, 0, GRID_H - 1))
        boost = 35.0 if cls_code in ("P", "B") else 26.0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny_g, nx_g = cy_g + dy, cx_g + dx
                if 0 <= nx_g < GRID_W and 0 <= ny_g < GRID_H:
                    falloff = 1.0 if (dx == 0 and dy == 0) else 0.72
                    heat_grid[ny_g, nx_g] = max(heat_grid[ny_g, nx_g], boost * falloff)
        if cls_code == "P":
            terrain_chars[cy_g * GRID_W + cx_g] = "H"

    thermal_str = "".join(_to_base36(int(round(heat_grid[gy, gx]))) for gy in range(GRID_H) for gx in range(GRID_W))
    terrain_str = "".join(terrain_chars)

    wire_payload: dict[str, Any] = {
        "v": "SS-TXT-1",
        "seq": frame_seq,
        "ts": int(time.time()),
        "tier": tier_id,
        "g": [GRID_W, GRID_H],
        "ter": terrain_str,
        "thm": thermal_str,
        "obj": compact_objs,
    }
    wire_text = json.dumps(wire_payload, separators=(",", ":"), ensure_ascii=True)
    wire_bytes = len(wire_text.encode("utf-8"))

    return {
        "packet": wire_payload,
        "wireText": wire_text,
        "wireBytes": wire_bytes,
        "wireKb": round(wire_bytes / 1024.0, 2),
        "gridSize": [GRID_W, GRID_H],
        "objectCount": len(compact_objs),
    }
