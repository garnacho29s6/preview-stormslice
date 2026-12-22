"""Hybrid UAV-to-Target Distance Estimator & Coordinate Cross-Check Engine.

Combines two physically grounded methods so testing works accurately BOTH:
1. High-altitude / Balcony UAV simulation (`altitude >= 4 m` & `pitch <= -12 deg`):
   Uses 3D pinhole ray-ground intersection (`core.geo_projector.project_bbox_to_ground`).
2. Eye-level / Desk / Low-oblique Android phone test (`altitude < 4 m` or `pitch > -12 deg`):
   Uses pinhole apparent-height optical ranging (`H_person ~ 1.68 m`, `H_boat ~ 1.2 m`) +
   phone compass `heading_deg` to project real distance and WGS-84 target coordinates!

Also computes Haversine cross-check error against a user-defined Reference Ground-Truth Coordinate
and integrates GSMA CAMARA Location Verification.
"""
from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.camara_gateway import haversine_m
from core.geo_projector import METERS_PER_DEG_LAT, UavTelemetry, project_bbox_to_ground

TYPICAL_OBJECT_HEIGHT_M: dict[str, float] = {
    "person": 1.68,
    "lifejacket": 1.68,
    "boat": 1.35,
    "car": 1.55,
    "truck": 2.60,
    "bus": 3.00,
    "vehicle": 1.65,
}


@dataclass
class PhoneUavState:
    phone_ip: str = "unknown"
    device_name: str = "Android-UAV-Node"
    lat: float | None = None
    lon: float | None = None
    altitude_m: float = 18.0         # Height above ground (e.g. floor 5 ~18m, UAV ~60m, desk ~1.6m)
    gimbal_pitch_deg: float = -35.0  # -90 straight down, 0 horizontal
    heading_deg: float = 0.0         # Compass heading (0=N, 90=E, 180=S, 270=W)
    hfov_deg: float = 74.0           # Typical Android main rear camera HFOV
    vfov_deg: float = 46.0           # Typical 16:9 VFOV
    gps_accuracy_m: float = 5.0
    gps_source: str = "UNSET"        # "BROWSER_GPS" | "ADB_GPS" | "MANUAL_DEMO" | "UNSET"


def estimate_visual_distance_m(
    bbox: list[int],
    frame_h: int,
    vfov_deg: float,
    classes: list[str],
) -> float:
    """Estimate slant distance (meters) from bounding box pixel height using pinhole optics."""
    x1, y1, x2, y2 = bbox
    box_h = max(8.0, float(y2 - y1))
    obj_h_m = 1.68
    for c in classes:
        if c in TYPICAL_OBJECT_HEIGHT_M:
            obj_h_m = TYPICAL_OBJECT_HEIGHT_M[c]
            break
    f_px = (max(frame_h, 1) * 0.5) / math.tan(math.radians(max(10.0, vfov_deg) * 0.5))
    dist_m = (obj_h_m * f_px) / box_h
    return round(float(max(0.8, min(350.0, dist_m))), 2)


def _offset_latlon(lat: float, lon: float, north_m: float, east_m: float) -> tuple[float, float]:
    d_lat = north_m / METERS_PER_DEG_LAT
    cos_lat = max(0.1, math.cos(math.radians(lat)))
    d_lon = east_m / (METERS_PER_DEG_LAT * cos_lat)
    return round(lat + d_lat, 6), round(lon + d_lon, 6)


def localize_detected_targets(
    targets: list[dict[str, Any]],
    *,
    frame_w: int,
    frame_h: int,
    uav: PhoneUavState,
    ref_coord: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    """Compute UAV-to-person slant/ground distance, WGS-84 coordinates, CEP, and reference cross-check error."""
    has_gps = uav.lat is not None and uav.lon is not None
    use_ground_plane = uav.altitude_m >= 4.0 and uav.gimbal_pitch_deg <= -12.0

    enriched: list[dict[str, Any]] = []
    for t in targets:
        item = dict(t)
        bbox = item.get("bbox") or [0, 0, 10, 10]
        classes = item.get("yolo_classes") or item.get("classes") or ["person"]
        vis_dist_m = estimate_visual_distance_m(bbox, frame_h=frame_h, vfov_deg=uav.vfov_deg, classes=classes)

        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) * 0.5
        nx = (cx / max(frame_w, 1)) - 0.5
        az_offset_deg = nx * uav.hfov_deg
        target_bearing_deg = (uav.heading_deg + az_offset_deg) % 360.0

        est_lat: float | None = None
        est_lon: float | None = None
        slant_m: float = vis_dist_m
        ground_m: float = vis_dist_m
        cep_m: float | None = None
        method = "VISUAL_PINHOLE_ONLY"

        if has_gps and use_ground_plane:
            telem = UavTelemetry(
                uav_lat=float(uav.lat),
                uav_lon=float(uav.lon),
                altitude_m=float(uav.altitude_m),
                gimbal_pitch_deg=float(uav.gimbal_pitch_deg),
                heading_deg=float(uav.heading_deg),
                hfov_deg=float(uav.hfov_deg),
                vfov_deg=float(uav.vfov_deg),
                gps_hdop_m=max(1.5, float(uav.gps_accuracy_m)),
            )
            proj = project_bbox_to_ground(bbox, frame_w, frame_h, telem)
            est_lat = proj["lat"]
            est_lon = proj["lon"]
            slant_m = proj["slantRangeM"]
            ground_m = round(math.hypot(proj["northOffsetM"], proj["eastOffsetM"]), 1)
            cep_m = proj["cepMeters"]
            method = "GROUND_PLANE_PROJECTION"
        elif has_gps:
            # Eye-level / low-oblique optical ranging projected along phone compass bearing
            pitch_rad = math.radians(min(0.0, uav.gimbal_pitch_deg))
            ground_m = round(max(0.5, vis_dist_m * math.cos(pitch_rad)), 2)
            hdg_rad = math.radians(target_bearing_deg)
            north_m = ground_m * math.cos(hdg_rad)
            east_m = ground_m * math.sin(hdg_rad)
            est_lat, est_lon = _offset_latlon(float(uav.lat), float(uav.lon), north_m, east_m)
            cep_m = round(math.hypot(max(1.5, float(uav.gps_accuracy_m)), ground_m * 0.14), 1)
            method = "OPTICAL_HEIGHT_PLUS_COMPASS"
        else:
            # No GPS available yet: still return accurate visual distance & bearing
            ground_m = vis_dist_m
            slant_m = vis_dist_m

        ref_error_m: float | None = None
        if ref_coord is not None and est_lat is not None and est_lon is not None:
            ref_error_m = round(haversine_m(est_lat, est_lon, ref_coord[0], ref_coord[1]), 2)

        item.update({
            "lat": est_lat,
            "lon": est_lon,
            "slant_distance_m": slant_m,
            "ground_distance_m": ground_m,
            "visual_distance_m": vis_dist_m,
            "bearing_deg": round(target_bearing_deg, 1),
            "cep_meters": cep_m,
            "distance_method": method,
            "ref_coord_error_m": ref_error_m,
        })
        enriched.append(item)

    return enriched


def uav_state_to_dict(uav: PhoneUavState) -> dict[str, Any]:
    return asdict(uav)
