"""UAV Ground-Plane Geo-Projector & Localization Uncertainty (CEP) Estimator.

Addresses "Tối ưu khả năng định vị" with an honest, future-proof architecture:
- When real UAV flight telemetry (GPS, AGL altitude, gimbal pitch, compass heading, camera FOV)
  is available (e.g., MAVLink/DJI SDK in Round 2-3 or simulated flight log in Round 1),
  projects pixel detections [x1, y1, x2, y2] onto WGS-84 (lat, lon) via pinhole ray-ground
  intersection and computes Circular Error Probable (CEP in meters).
- When telemetry is absent (e.g., arbitrary uploaded photos or uncalibrated webcams),
  strictly preserves `lat = None, lon = None` and flags `positioningMode = "PIXEL_ONLY"`
  so no coordinates are ever fabricated.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


METERS_PER_DEG_LAT = 111_320.0


@dataclass
class UavTelemetry:
    uav_lat: float
    uav_lon: float
    altitude_m: float = 60.0        # Height above ground level (AGL)
    gimbal_pitch_deg: float = -45.0 # -90 = straight nadir down, -45 = 45° oblique forward
    heading_deg: float = 0.0        # 0 = North, 90 = East, 180 = South, 270 = West
    hfov_deg: float = 78.0          # Typical UAV wide camera horizontal FOV (e.g. DJI Mavic)
    vfov_deg: float = 49.0          # Vertical FOV for 16:9 frame
    gps_hdop_m: float = 2.5         # GNSS horizontal uncertainty (meters)
    gimbal_err_deg: float = 2.0     # Gimbal/IMU pitch+yaw error (degrees)


def project_bbox_to_ground(
    bbox: list[int],
    frame_w: int,
    frame_h: int,
    telem: UavTelemetry,
) -> dict[str, Any]:
    """Project bottom-center of a bounding box to WGS-84 ground coordinates + CEP error radius."""
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) * 0.5
    cy = y1 + (y2 - y1) * 0.85  # Near feet / waterline for more accurate ground-plane contact

    nx = (cx / max(frame_w, 1)) - 0.5   # [-0.5, +0.5] left->right
    ny = 0.5 - (cy / max(frame_h, 1))   # [-0.5, +0.5] bottom->top

    # Elevation angle relative to horizon (negative = looking downward)
    pitch_rad = math.radians(telem.gimbal_pitch_deg)
    vert_offset_rad = math.radians(ny * telem.vfov_deg)
    ray_elev_rad = min(math.radians(-5.0), pitch_rad + vert_offset_rad)  # Clamp below horizon
    depression_rad = -ray_elev_rad  # Positive angle down from horizontal

    alt = max(3.0, float(telem.altitude_m))
    forward_m = alt / math.tan(depression_rad)
    forward_m = min(forward_m, 650.0)  # Cap extreme shallow-angle grazing rays

    slant_m = math.hypot(alt, forward_m)
    horiz_offset_rad = math.radians(nx * telem.hfov_deg)
    right_m = slant_m * math.tan(horiz_offset_rad)

    # Rotate camera (forward, right) by UAV compass heading into (north, east)
    hdg = math.radians(telem.heading_deg)
    north_m = forward_m * math.cos(hdg) - right_m * math.sin(hdg)
    east_m = forward_m * math.sin(hdg) + right_m * math.cos(hdg)

    d_lat = north_m / METERS_PER_DEG_LAT
    cos_lat = max(0.1, math.cos(math.radians(telem.uav_lat)))
    d_lon = east_m / (METERS_PER_DEG_LAT * cos_lat)

    est_lat = round(telem.uav_lat + d_lat, 6)
    est_lon = round(telem.uav_lon + d_lon, 6)

    # Circular Error Probable (CEP) propagation: GPS error + angular gimbal error projected over slant range
    angular_ground_err_m = (slant_m * math.radians(telem.gimbal_err_deg)) / max(0.25, math.sin(depression_rad))
    cep_m = round(math.hypot(telem.gps_hdop_m, angular_ground_err_m), 1)

    return {
        "lat": est_lat,
        "lon": est_lon,
        "northOffsetM": round(north_m, 1),
        "eastOffsetM": round(east_m, 1),
        "slantRangeM": round(slant_m, 1),
        "cepMeters": cep_m,
        "positioningMode": "PINHOLE_GROUND_PROJECTION",
    }


def localize_targets(
    targets: list[dict[str, Any]],
    frame_w: int,
    frame_h: int,
    telemetry: UavTelemetry | None = None,
    camara_verified: bool | None = None,
) -> list[dict[str, Any]]:
    """Annotate targets with ground-projected coordinates & CEP when UAV telemetry is supplied."""
    out: list[dict[str, Any]] = []
    for t in targets:
        item = dict(t)
        if telemetry is not None and item.get("bbox"):
            proj = project_bbox_to_ground(item["bbox"], frame_w, frame_h, telemetry)
            item["lat"] = proj["lat"]
            item["lon"] = proj["lon"]
            item["cep_meters"] = proj["cepMeters"]
            item["slant_range_m"] = proj["slantRangeM"]
            item["positioning_mode"] = proj["positioningMode"]
        elif item.get("lat") is not None and item.get("lon") is not None:
            item["cep_meters"] = item.get("cep_meters", 6.5)
            item["positioning_mode"] = "SCENARIO_ANCHOR_DEMO"
        else:
            item["cep_meters"] = None
            item["positioning_mode"] = "PIXEL_ONLY_NO_TELEMETRY"

        if camara_verified is not None:
            item["camara_location_verified"] = camara_verified
        out.append(item)
    return out


def telemetry_to_dict(telem: UavTelemetry) -> dict[str, Any]:
    return asdict(telem)
