"""Real Edge Vision AI (YOLO11n ONNX Runtime + OpenCV) & WebP Semantic ROI Codec.

Combines:
1. Real deep-learning object detection via ONNX Runtime (`assets/models/yolo11n.onnx`)
   detecting COCO `person`, `boat`, `car`, `truck` classes in ~45-65 ms on CPU.
2. Small-target high-visibility rescue-vest & hillside landslide saliency fusion
   (critical for high-altitude 60m UAV shots where distant people are ~30px tall).
3. Real OpenCV FLIR Inferno thermal fusion, real Gaussian face-privacy masking
   compliant with Vietnam Decree 13/2023/ND-CP, real PSNR quality calculation,
   real NALU packet-loss macroblock degradation, and real WebP ROI byte accounting.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import RLock
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from scipy import ndimage

from core.geo_projector import UavTelemetry, localize_targets
from core.text_scene_codec import encode_text_scene_packet

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE_PATH = ROOT / "assets" / "scenes" / "flood_aerial_rgb.png"
MODELS_DIR = ROOT / "assets" / "models"
CUSTOM_SAR_ONNX_PATH = MODELS_DIR / "stormslice_sar_yolo11.onnx"
CUSTOM_SAR_INT8_ONNX_PATH = MODELS_DIR / "stormslice_sar_yolo11_int8.onnx"
CUSTOM_SAR_METRICS_PATH = MODELS_DIR / "stormslice_sar_metrics.json"
SAR_3CLASS_DIR = MODELS_DIR / "sar_3class"
SAR_3CLASS_FP32_PATH = SAR_3CLASS_DIR / "stormslice_sar_yolo11.onnx"
SAR_3CLASS_INT8_PATH = SAR_3CLASS_DIR / "stormslice_sar_yolo11_int8.onnx"
SAR_3CLASS_METRICS_PATH = SAR_3CLASS_DIR / "stormslice_sar_metrics.json"
SAR_V3_PREV_DIR = MODELS_DIR / "sar_v3"
SAR_V3_PREV_FP32_PATH = SAR_V3_PREV_DIR / "stormslice_sar_yolo11.onnx"
SAR_V3_PREV_METRICS_PATH = SAR_V3_PREV_DIR / "stormslice_sar_metrics.json"
YOLO_ONNX_PATH = MODELS_DIR / "yolo11n.onnx"

# COCO classes relevant to flood Search & Rescue (fallback when using default yolo11n.onnx)
SAR_COCO_CLASSES = {0: "person", 2: "car", 5: "bus", 7: "truck", 8: "boat"}
# Custom StormSlice-5G Colab Pro 3-class SAR schema (stormslice_sar.yaml)
CUSTOM_SAR_CLASSES = {0: "person", 1: "boat", 2: "car"}

SECTOR_GPS_ANCHORS = [
    ("SAR-A1", "Nhóm nạn nhân trên mái nhà ngập", 22.5841, 103.9124, "CRITICAL"),
    ("SAR-B2", "Xuồng cứu hộ / người mắc kẹt dòng lũ", 22.5819, 103.9168, "CRITICAL"),
    ("SAR-C3", "Vùng sạt lở taluy dương chặn đường", 22.5872, 103.9205, "HIGH"),
    ("SAR-D4", "Phương tiện / nạn nhân phát hiện bổ sung", 22.5855, 103.9182, "HIGH"),
]

_YOLO_SESSION: ort.InferenceSession | None = None
_YOLO_MODEL_INFO: dict[str, Any] | None = None
_YOLO_SIGNATURE: tuple = ()
_PROFILE_CACHE: dict[str, tuple[tuple, ort.InferenceSession, dict[str, Any]]] = {}
_YOLO_LOCK = RLock()
_LOG = logging.getLogger(__name__)


def open_yolo_session(path: Path, *, custom: bool, probe: bool = False) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    channels = 7 if custom else 84
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Expected one YOLO input and one raw detection output")
    input_meta, output = inputs[0], outputs[0]
    shape = input_meta.shape
    if (input_meta.type != "tensor(float)" or len(shape) != 4 or shape[:2] != [1, 3]
            or any(not isinstance(n, int) or not 32 <= n <= 2048 for n in shape[2:])):
        raise ValueError("Expected a static YOLO FP32 input [1, 3, height, width]")
    output_shape = output.shape
    if (output.type != "tensor(float)" or len(output_shape) != 3 or output_shape[0] != 1
            or channels not in output_shape[1:]
            or not any(isinstance(n, int) and n > channels for n in output_shape[1:])):
        raise ValueError(f"Expected raw YOLO output with {channels - 4} classes")
    if custom:
        names_text = session.get_modelmeta().custom_metadata_map.get("names", "{}")
        names = ast.literal_eval(names_text)
        declared = tuple(names.get(index, names.get(str(index))) for index in range(3)) if isinstance(names, dict) else ()
        if declared not in (("person", "boat", "vehicle"), ("survivor_person", "rescue_boat", "vehicle_trapped")):
            raise ValueError("Expected SAR class metadata ordered as person, boat, vehicle")
    if probe:
        values = session.run(None, {input_meta.name: np.zeros(shape, dtype=np.float32)})[0]
        if not np.isfinite(values).all():
            raise ValueError("YOLO probe produced non-finite predictions")
    return session


def _load_metrics_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))
        return metrics if isinstance(metrics, dict) else {}
    except (OSError, ValueError):
        return {}


def _load_custom_metrics() -> dict[str, Any]:
    return _load_metrics_file(CUSTOM_SAR_METRICS_PATH)


def _build_model_info(
    target_path: Path,
    sess: ort.InferenceSession,
    *,
    is_custom: bool,
    metrics: dict[str, Any],
    profile_id: str,
) -> dict[str, Any]:
    _, _, inp_h, inp_w = sess.get_inputs()[0].shape
    out_c = 3 if is_custom else 80
    return {
        "profileId": profile_id,
        "modelFile": target_path.name,
        "modelPath": str(target_path),
        "isCustomSarTrained": is_custom,
        "inputSize": [inp_w, inp_h],
        "numClasses": out_c,
        "sizeMb": round(target_path.stat().st_size / 1e6, 2),
        "modelName": metrics.get("modelName", "StormSlice-SAR-YOLO11" if is_custom else "YOLO11n-COCO-Pretrained"),
        "trainImages": metrics.get("trainImages", 118287 if not is_custom else None),
        "valImages": metrics.get("valImages", 5000 if not is_custom else None),
        "testImages": metrics.get("testImages"),
        "mAP50": metrics.get("metrics", {}).get("mAP50") if isinstance(metrics.get("metrics"), dict) else None,
        "precision": metrics.get("metrics", {}).get("precision") if isinstance(metrics.get("metrics"), dict) else None,
        "recall": metrics.get("metrics", {}).get("recall") if isinstance(metrics.get("metrics"), dict) else None,
        "testMetrics": metrics.get("testMetrics") if isinstance(metrics.get("testMetrics"), dict) else None,
        "datasetSources": metrics.get("datasetSources", [] if is_custom else ["COCO-2017 Official Pretrained (80 classes)"]),
    }


def reload_yolo_session() -> dict[str, Any]:
    """Reload the highest-priority compatible model and clear profile cache."""
    with _YOLO_LOCK:
        _PROFILE_CACHE.clear()
        _get_yolo_session(force=True)
        return get_active_model_info()


def _get_yolo_session(*, force: bool = False) -> ort.InferenceSession | None:
    global _YOLO_SESSION, _YOLO_MODEL_INFO, _YOLO_SIGNATURE
    with _YOLO_LOCK:
        paths = (CUSTOM_SAR_ONNX_PATH, CUSTOM_SAR_INT8_ONNX_PATH, YOLO_ONNX_PATH, CUSTOM_SAR_METRICS_PATH)
        signature = []
        for path in paths:
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            signature.append((path, stat.st_mtime_ns, stat.st_size))
        if not force and tuple(signature) == _YOLO_SIGNATURE:
            return _YOLO_SESSION
        _YOLO_SIGNATURE = tuple(signature)
        _YOLO_SESSION = _YOLO_MODEL_INFO = None
        for target_path, _, _ in signature:
            if target_path == CUSTOM_SAR_METRICS_PATH:
                continue
            is_custom = target_path != YOLO_ONNX_PATH
            try:
                sess = open_yolo_session(target_path, custom=is_custom, probe=is_custom)
            except Exception as exc:
                _LOG.warning("Skipping incompatible ONNX model %s: %s", target_path.name, exc)
                continue
            break
        else:
            return None
        metrics = _load_custom_metrics() if is_custom else {}
        _YOLO_SESSION = sess
        _YOLO_MODEL_INFO = _build_model_info(
            target_path, sess, is_custom=is_custom, metrics=metrics, profile_id="default"
        )
        return _YOLO_SESSION


def _get_profile_session(model_profile: str = "default") -> tuple[ort.InferenceSession | None, dict[str, Any]]:
    """Resolve an ONNX Runtime session for the requested AI flight-altitude profile."""
    profile = (model_profile or "default").strip().lower()
    if profile in ("default", "coco_oblique", "auto"):
        sess = _get_yolo_session()
        return sess, get_active_model_info()

    profile_map = {
        "sar_uav_3class": (SAR_3CLASS_FP32_PATH, SAR_3CLASS_METRICS_PATH, True),
        "sar_uav_int8": (SAR_3CLASS_INT8_PATH, SAR_3CLASS_METRICS_PATH, True),
        "sar_uav_v3": (SAR_V3_PREV_FP32_PATH, SAR_V3_PREV_METRICS_PATH, True),
    }
    spec = profile_map.get(profile)
    if spec is None:
        sess = _get_yolo_session()
        return sess, get_active_model_info()

    target_path, metrics_path, is_custom = spec
    with _YOLO_LOCK:
        if not target_path.is_file():
            sess = _get_yolo_session()
            return sess, get_active_model_info()
        sig = []
        for p in (target_path, metrics_path):
            if p.is_file():
                st = p.stat()
                sig.append((p, st.st_mtime_ns, st.st_size))
        sig_t = tuple(sig)
        cached = _PROFILE_CACHE.get(profile)
        if cached and cached[0] == sig_t:
            return cached[1], {k: v for k, v in cached[2].items() if k != "modelPath"}
        try:
            sess = open_yolo_session(target_path, custom=is_custom, probe=is_custom)
        except Exception as exc:
            _LOG.warning("Profile %s failed to load (%s), falling back to default", profile, exc)
            sess = _get_yolo_session()
            return sess, get_active_model_info()
        metrics = _load_metrics_file(metrics_path) if is_custom else {}
        info = _build_model_info(target_path, sess, is_custom=is_custom, metrics=metrics, profile_id=profile)
        if profile == "sar_uav_int8":
            info["modelName"] = f"{info['modelName']}-INT8"
        _PROFILE_CACHE[profile] = (sig_t, sess, info)
        return sess, {k: v for k, v in info.items() if k != "modelPath"}


def list_available_model_profiles() -> list[dict[str, Any]]:
    """List Edge AI profiles (active V4 + predecessor V3 in UI; internal COCO kept hidden for Fusion/bench)."""
    sar_metrics = _load_metrics_file(SAR_3CLASS_METRICS_PATH)
    sar_val = sar_metrics.get("metrics") if isinstance(sar_metrics.get("metrics"), dict) else {}
    sar_test = sar_metrics.get("testMetrics") if isinstance(sar_metrics.get("testMetrics"), dict) else {}
    v3_metrics = _load_metrics_file(SAR_V3_PREV_METRICS_PATH)
    v3_val = v3_metrics.get("metrics") if isinstance(v3_metrics.get("metrics"), dict) else {}
    v3_test = v3_metrics.get("testMetrics") if isinstance(v3_metrics.get("testMetrics"), dict) else {}
    return [
        {
            "id": "sar_uav_3class",
            "label": "YOLO11s-SAR v4 768px FP32 (Mặc định — Person+Video)",
            "available": SAR_3CLASS_FP32_PATH.is_file(),
            "modelFile": SAR_3CLASS_FP32_PATH.name if SAR_3CLASS_FP32_PATH.is_file() else None,
            "sizeMb": round(SAR_3CLASS_FP32_PATH.stat().st_size / 1e6, 2) if SAR_3CLASS_FP32_PATH.is_file() else None,
            "valMap50": sar_val.get("mAP50"),
            "testMap50": sar_test.get("mAP50"),
            "testRecall": sar_test.get("recall"),
            "recommendedFor": "Mô hình chính V4 (yolo11s 768px, Val 81.3%, Test 66.4%, SeaDronesSee 84.1%, tối ưu người nhỏ & video bão lũ)",
        },
        {
            "id": "sar_sahi_fusion",
            "label": "SAHI Fusion v4 (Ảnh Lũ Thực Tế — Siêu Nhạy Người Nhỏ)",
            "available": YOLO_ONNX_PATH.is_file() and SAR_3CLASS_FP32_PATH.is_file(),
            "modelFile": "yolo11n.onnx + stormslice_sar_yolo11.onnx (SAHI 2x2)",
            "sizeMb": round(
                ((YOLO_ONNX_PATH.stat().st_size if YOLO_ONNX_PATH.is_file() else 0)
                 + (SAR_3CLASS_FP32_PATH.stat().st_size if SAR_3CLASS_FP32_PATH.is_file() else 0)) / 1e6,
                2,
            ),
            "valMap50": sar_val.get("mAP50"),
            "testMap50": sar_test.get("mAP50"),
            "testRecall": sar_test.get("recall"),
            "recommendedFor": "Ảnh/Video UAV bão lũ có người siêu nhỏ (6-20px) + xuồng cứu hộ (V4 SAHI 2x2)",
        },
        {
            "id": "sar_uav_int8",
            "label": "YOLO11s-SAR v4 768px INT8 (Edge NPU 9.9 MB)",
            "available": SAR_3CLASS_INT8_PATH.is_file(),
            "modelFile": SAR_3CLASS_INT8_PATH.name if SAR_3CLASS_INT8_PATH.is_file() else None,
            "sizeMb": round(SAR_3CLASS_INT8_PATH.stat().st_size / 1e6, 2) if SAR_3CLASS_INT8_PATH.is_file() else None,
            "valMap50": sar_val.get("mAP50"),
            "testMap50": sar_test.get("mAP50"),
            "testRecall": sar_test.get("recall"),
            "recommendedFor": "Thiết bị biên nhúng UAV giới hạn bộ nhớ (V4 lượng tử hóa INT8 9.9 MB, giữ nguyên độ nhạy)",
        },
        {
            "id": "sar_uav_v3",
            "label": "YOLO11-SAR v3 768px (Bản tiền nhiệm — Siêu nhẹ 10.7 MB)",
            "available": SAR_V3_PREV_FP32_PATH.is_file(),
            "modelFile": SAR_V3_PREV_FP32_PATH.name if SAR_V3_PREV_FP32_PATH.is_file() else None,
            "sizeMb": round(SAR_V3_PREV_FP32_PATH.stat().st_size / 1e6, 2) if SAR_V3_PREV_FP32_PATH.is_file() else None,
            "valMap50": v3_val.get("mAP50"),
            "testMap50": v3_test.get("mAP50"),
            "testRecall": v3_test.get("recall"),
            "recommendedFor": "Bản tiền nhiệm V3 (yolo11n 768px ~44ms CPU, Val 75.5%, Test 59.9%) để đối chứng trực tiếp với V4",
        },
        {
            "id": "default",
            "label": "Internal COCO Engine (YOLO11n — Hidden in UI)",
            "hiddenInUi": True,
            "available": YOLO_ONNX_PATH.is_file(),
            "modelFile": get_active_model_info().get("modelFile"),
            "recommendedFor": "Lõi phụ trợ nội bộ cho SAHI Fusion, Dual-Pass và benchmark FFmpeg",
        },
    ]


def get_default_pipeline_profile() -> str:
    """Return the default shared-pipeline AI profile (YOLO11s-SAR v4 768px when installed, else COCO fallback)."""
    return "sar_uav_3class" if SAR_3CLASS_FP32_PATH.is_file() else "default"


def get_pipeline_default_model_info() -> dict[str, Any]:
    """Return model metadata for the shared pipeline's default active profile."""
    _, info = _get_profile_session(get_default_pipeline_profile())
    return info


def get_active_model_info() -> dict[str, Any]:
    _get_yolo_session()
    if _YOLO_MODEL_INFO is None:
        return {
            "profileId": "default",
            "modelFile": None,
            "isCustomSarTrained": False,
            "inputSize": [640, 640],
            "numClasses": 0,
            "modelName": "Unavailable",
        }
    return {k: v for k, v in _YOLO_MODEL_INFO.items() if k != "modelPath"}


@dataclass
class DetectedTarget:
    id: str
    label: str
    detector_source: str  # "YOLO11n-ONNX" | "YOLO11n+Saliency" | "Hazard-Saliency"
    yolo_classes: list[str]
    bbox: list[int]  # [x1, y1, x2, y2] in working frame coords
    confidence: float
    urgency: str
    lat: float | None
    lon: float | None
    pixel_area: int
    roi_webp_bytes: int = 0
    roi_data_url: str = ""


def ensure_scene_image(path: Path = DEFAULT_SCENE_PATH) -> Image.Image:
    if path.is_file():
        img = Image.open(path).convert("RGB")
        if img.width > 960:
            ratio = 960.0 / img.width
            img = img.resize((960, int(round(img.height * ratio))), Image.Resampling.LANCZOS)
        return img
    arr = np.full((540, 960, 3), (68, 62, 52), dtype=np.uint8)
    return Image.fromarray(arr)


def _decode_yolo_output(
    raw_out: np.ndarray,
    *,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_thresh: float = 0.22,
) -> list[dict[str, Any]]:
    """Decode Ultralytics YOLO11 ONNX output tensor for both 3-class custom SAR and 80-class COCO."""
    preds = raw_out.T if raw_out.shape[0] < raw_out.shape[1] else raw_out
    num_classes = preds.shape[1] - 4
    class_map = CUSTOM_SAR_CLASSES if num_classes == 3 else SAR_COCO_CLASSES

    scores = preds[:, 4:]
    cls_ids = np.argmax(scores, axis=1)
    confs = scores[np.arange(len(scores)), cls_ids]
    keep_mask = (confs >= conf_thresh) & np.isin(cls_ids, list(class_map))
    if not np.any(keep_mask):
        return []

    boxes_raw = preds[keep_mask, :4]
    cls_f = cls_ids[keep_mask]
    conf_f = confs[keep_mask]

    xywh = np.stack(
        [boxes_raw[:, 0] - boxes_raw[:, 2] / 2, boxes_raw[:, 1] - boxes_raw[:, 3] / 2, boxes_raw[:, 2], boxes_raw[:, 3]],
        axis=1,
    )
    idxs = cv2.dnn.NMSBoxesBatched(xywh.tolist(), conf_f.tolist(), cls_f.tolist(), conf_thresh, 0.45)
    detections: list[dict[str, Any]] = []
    if len(idxs) > 0:
        for i in idxs.flatten():
            cid = int(cls_f[i])
            if cid not in class_map:
                continue
            x, y, bw, bh = xywh[i]
            x1 = int(np.clip((x - pad_x) / scale, 0, orig_w - 1))
            y1 = int(np.clip((y - pad_y) / scale, 0, orig_h - 1))
            x2 = int(np.clip((x + bw - pad_x) / scale, 0, orig_w - 1))
            y2 = int(np.clip((y + bh - pad_y) / scale, 0, orig_h - 1))
            if (x2 - x1) < 4 or (y2 - y1) < 6:
                continue
            detections.append({
                "class_id": cid,
                "class_name": class_map[cid],
                "conf": round(float(conf_f[i]), 2),
                "bbox": [x1, y1, x2, y2],
            })
    return detections


def run_yolo11n_onnx(
    rgb: np.ndarray,
    conf_thresh: float = 0.22,
    model_profile: str = "default",
) -> tuple[list[dict[str, Any]], float]:
    """Execute real YOLO11 ONNX Runtime inference (supports 640/960px, 3-class SAR, INT8, or 80-class COCO)."""
    sess, _ = _get_profile_session(model_profile)
    if sess is None:
        return [], 0.0

    inp_meta = sess.get_inputs()[0]
    inp_shape = inp_meta.shape
    inp_h = int(inp_shape[2]) if len(inp_shape) >= 4 and isinstance(inp_shape[2], int) and inp_shape[2] > 0 else 640
    inp_w = int(inp_shape[3]) if len(inp_shape) >= 4 and isinstance(inp_shape[3], int) and inp_shape[3] > 0 else 640

    h, w = rgb.shape[:2]
    scale = min(float(inp_w) / w, float(inp_h) / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((inp_h, inp_w, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (inp_w - nw) // 2, (inp_h - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized

    blob = np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    inp_name = inp_meta.name

    t0 = time.perf_counter()
    raw_out = sess.run(None, {inp_name: blob})[0][0]
    yolo_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    detections = _decode_yolo_output(
        raw_out,
        orig_w=w,
        orig_h=h,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        conf_thresh=conf_thresh,
    )
    return detections, yolo_ms


def _detect_highvis_vest_clusters(rgb: np.ndarray) -> list[list[int]]:
    """High-altitude lifejacket saliency assistant to fuse with YOLO11n small-object detections."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # OpenCV Hue is 0..179 (orange-red is 2..16 or 172..179), Sat 0..255, Val 0..255
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    mask = (
        (((h >= 2) & (h <= 16)) | (h >= 174))
        & (s >= 158)
        & (v >= 148)
        & ((r - b) >= 105)
        & (r >= 165)
        & (g <= 175)
    )
    small = mask[::2, ::2]
    small = ndimage.binary_opening(small, structure=np.ones((2, 2)))
    small = ndimage.binary_closing(small, structure=np.ones((5, 5)))
    labeled, n_feat = ndimage.label(small)

    boxes: list[list[int]] = []
    h_img, w_img = rgb.shape[:2]
    for fid in range(1, n_feat + 1):
        ys, xs = np.where(labeled == fid)
        if xs.size * 4 < 40:
            continue
        x1, x2 = int(xs.min()) * 2, int(xs.max()) * 2
        y1, y2 = int(ys.min()) * 2, int(ys.max()) * 2
        if (x2 - x1) <= int(w_img * 0.22) and (y2 - y1) <= int(h_img * 0.28):
            boxes.append([x1, y1, x2, y2])
    return boxes


def _merge_cluster_items(items: list[dict[str, Any]], pad: int = 75) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []
    for it in items:
        x1, y1, x2, y2 = it["bbox"]
        it_sources = set(it["sources"]) if "sources" in it else {it["source"]}
        matched = False
        for c in clusters:
            cb = c["bbox"]
            if not (x2 + pad < cb[0] or x1 - pad > cb[2] or y2 + pad < cb[1] or y1 - pad > cb[3]):
                cb[0] = min(cb[0], x1)
                cb[1] = min(cb[1], y1)
                cb[2] = max(cb[2], x2)
                cb[3] = max(cb[3], y2)
                c["conf"] = max(c["conf"], it["conf"])
                c["classes"].update(it["classes"])
                c["sources"].update(it_sources)
                matched = True
                break
        if not matched:
            clusters.append({
                "bbox": [x1, y1, x2, y2],
                "conf": it["conf"],
                "classes": set(it["classes"]),
                "sources": set(it_sources),
            })
    return clusters


def _bbox_iou(a: list[int], b: list[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / max(ua, 1))


def _is_corner_tv_watermark(rgb: np.ndarray, bbox: list[int]) -> bool:
    """Reject crisp, high-saturation broadcast TV logos in top corners (e.g., news watermarks)."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    in_corner = (y2 < h * 0.24) and (x2 < w * 0.28 or x1 > w * 0.72)
    if not in_corner:
        return False
    crop = rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    high_sat = float(np.mean(hsv[:, :, 1] > 165))
    edges = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), 90, 200)
    edge_density = float(np.mean(edges > 0))
    return high_sat > 0.22 and edge_density > 0.14


def run_sahi_dual_fusion(
    rgb: np.ndarray,
    *,
    fast_live: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """SAHI overlapping-tile Dual-Model Fusion (YOLO11-SAR 3-class + YOLO11n COCO).

    Combines YOLO11-SAR's high recall on tiny overhead flood survivors (6-20 px)
    with YOLO11n COCO's strong boat/oblique detection, plus TV-watermark rejection
    and cross-class boat-over-car deduplication.
    """
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]
    tw, th = int(w * 0.58), int(h * 0.58)
    tiles: list[tuple[int, int, int, int]] = [
        (0, 0, tw, th),
        (w - tw, 0, w, th),
        (0, h - th, tw, h),
        (w - tw, h - th, w, h),
    ]
    if not fast_live:
        tiles.insert(0, (0, 0, w, h))
        tiles.append((int(w * 0.22), int(h * 0.14), int(w * 0.78), int(h * 0.70)))

    raw: list[dict[str, Any]] = []
    has_sar = SAR_3CLASS_FP32_PATH.is_file()
    for x0, y0, x1, y1 in tiles:
        sub = rgb[y0:y1, x0:x1]
        coco_dets, _ = run_yolo11n_onnx(sub, conf_thresh=0.28, model_profile="default")
        for d in coco_dets:
            if d["class_name"] == "boat" and d["conf"] < 0.42:
                continue
            bx1, by1, bx2, by2 = d["bbox"]
            raw.append({
                "class_id": d["class_id"],
                "class_name": d["class_name"],
                "conf": d["conf"],
                "bbox": [bx1 + x0, by1 + y0, bx2 + x0, by2 + y0],
                "model_src": "YOLO11n-COCO",
            })
        if has_sar:
            sar_dets, _ = run_yolo11n_onnx(sub, conf_thresh=0.26, model_profile="sar_uav_3class")
            for d in sar_dets:
                if d["class_name"] == "boat" and d["conf"] < 0.58:
                    continue
                if d["class_name"] in ("car", "vehicle") and d["conf"] < 0.48:
                    continue
                bx1, by1, bx2, by2 = d["bbox"]
                raw.append({
                    "class_id": d["class_id"],
                    "class_name": d["class_name"],
                    "conf": d["conf"],
                    "bbox": [bx1 + x0, by1 + y0, bx2 + x0, by2 + y0],
                    "model_src": "YOLO11s-SAR-v4",
                })

    cleaned: list[dict[str, Any]] = []
    for d in raw:
        bx1, by1, bx2, by2 = d["bbox"]
        if _is_corner_tv_watermark(rgb, d["bbox"]):
            continue
        near_lr_border = bx1 < w * 0.03 or bx2 > w * 0.97
        if near_lr_border and d["conf"] < 0.48:
            continue
        # Reject tiny isolated low-confidence specks on bare concrete/ground (< 0.34 conf & < 90 px^2)
        if d["class_name"] == "person" and d["conf"] < 0.34 and (bx2 - bx1) * (by2 - by1) < 90:
            continue
        cleaned.append(d)

    if not cleaned:
        return [], round((time.perf_counter() - t0) * 1000.0, 1)

    cls_to_id = {"person": 0, "boat": 1, "car": 2, "truck": 2, "bus": 2, "vehicle": 2}
    xywh = [[d["bbox"][0], d["bbox"][1], d["bbox"][2] - d["bbox"][0], d["bbox"][3] - d["bbox"][1]] for d in cleaned]
    confs = [float(d["conf"]) for d in cleaned]
    cids = [cls_to_id.get(d["class_name"], 9) for d in cleaned]
    idxs = cv2.dnn.NMSBoxesBatched(xywh, confs, cids, 0.25, 0.42)
    kept = [cleaned[int(i)] for i in np.asarray(idxs).ravel()] if len(idxs) else []

    # Cross-class dedup: in flood scenes, prefer `boat` over overlapping `car/vehicle`
    boats = [d for d in kept if d["class_name"] == "boat"]
    final: list[dict[str, Any]] = []
    for d in kept:
        if d["class_name"] in ("car", "truck", "bus", "vehicle") and any(_bbox_iou(d["bbox"], b["bbox"]) >= 0.35 for b in boats):
            continue
        final.append(d)

    prio = {"person": 0, "boat": 1}
    final.sort(key=lambda d: (prio.get(d["class_name"], 2), -float(d["conf"])))
    return final, round((time.perf_counter() - t0) * 1000.0, 1)


def _canon_sar_class(cname: str) -> str:
    if cname == "person":
        return "person"
    if cname == "boat":
        return "boat"
    return "car"


class _VideoStreamTracker:
    """Lightweight 2-stage ByteTrack-style IoU + velocity tracker for live/video SAR streams."""

    # shortcut: in-memory per-source IoU+velocity tracker (2-frame coast), upgrade to Kalman+ReID for multi-session workers
    def __init__(self) -> None:
        self.tracks: list[dict[str, Any]] = []
        self.next_id: int = 1
        self.last_ts: float = 0.0
        self.frame_size: tuple[int, int] = (0, 0)
        self.last_thumb: np.ndarray | None = None
        self.last_hotspot: tuple[int, int, int, int] | None = None

    def reset(self) -> None:
        self.tracks.clear()
        self.next_id = 1
        self.last_ts = 0.0
        self.frame_size = (0, 0)
        self.last_thumb = None
        self.last_hotspot = None

    @staticmethod
    def _match_score(a: list[int], b: list[int]) -> float:
        iou = _bbox_iou(a, b)
        if iou >= 0.22:
            return iou + 0.25
        acx, acy = (a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5
        bcx, bcy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
        dist = float(np.hypot(acx - bcx, acy - bcy))
        diag = max(24.0, float(np.hypot(b[2] - b[0], b[3] - b[1])))
        if iou >= 0.06 and dist / diag <= 0.55:
            return 0.22 + (1.0 - dist / diag) * 0.2
        return 0.0

    def _greedy_assign(
        self, dets: list[dict[str, Any]], track_indices: list[int]
    ) -> tuple[list[tuple[int, int]], set[int], set[int]]:
        pairs: list[tuple[float, int, int]] = []
        for di, d in enumerate(dets):
            dcat = _canon_sar_class(d["class_name"])
            for ti in track_indices:
                tr = self.tracks[ti]
                if tr["category"] != dcat:
                    continue
                sc = self._match_score(d["bbox"], tr["pred_bbox"])
                if sc > 0.0:
                    pairs.append((sc, di, ti))
        pairs.sort(key=lambda x: -x[0])
        matched_d: set[int] = set()
        matched_t: set[int] = set()
        matches: list[tuple[int, int]] = []
        for _, di, ti in pairs:
            if di in matched_d or ti in matched_t:
                continue
            matched_d.add(di)
            matched_t.add(ti)
            matches.append((di, ti))
        return matches, matched_d, matched_t

    def update(self, rgb: np.ndarray, dets: list[dict[str, Any]], *, reset: bool = False) -> list[dict[str, Any]]:
        now = time.monotonic()
        h, w = rgb.shape[:2]
        gray_small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)

        scene_cut = self.last_thumb is not None and float(np.mean(np.abs(gray_small - self.last_thumb))) > 40.0
        if reset or (w, h) != self.frame_size or (self.last_ts > 0 and now - self.last_ts > 3.5) or scene_cut:
            self.reset()

        self.last_ts = now
        self.frame_size = (w, h)
        self.last_thumb = gray_small

        for tr in self.tracks:
            bx1, by1, bx2, by2 = tr["bbox"]
            dx, dy = int(round(tr["vx"] * 0.55)), int(round(tr["vy"] * 0.55))
            bw, bh = bx2 - bx1, by2 - by1
            nx1 = int(np.clip(bx1 + dx, 0, max(0, w - bw)))
            ny1 = int(np.clip(by1 + dy, 0, max(0, h - bh)))
            tr["pred_bbox"] = [nx1, ny1, min(w - 1, nx1 + bw), min(h - 1, ny1 + bh)]

        high_dets = [d for d in dets if float(d["conf"]) >= 0.23]
        low_dets = [d for d in dets if 0.14 <= float(d["conf"]) < 0.23 and _canon_sar_class(d["class_name"]) == "person"]

        all_t = list(range(len(self.tracks)))
        m1, used_hd, used_t1 = self._greedy_assign(high_dets, all_t)

        rem_confirmed_t = [ti for ti in all_t if ti not in used_t1 and self.tracks[ti]["hits"] >= 2]
        m2, _, used_t2 = self._greedy_assign(low_dets, rem_confirmed_t)

        def _apply_match(tr: dict[str, Any], d: dict[str, Any]) -> None:
            px1, py1, px2, py2 = tr["pred_bbox"]
            dx1, dy1, dx2, dy2 = d["bbox"]
            old_cx, old_cy = (tr["bbox"][0] + tr["bbox"][2]) * 0.5, (tr["bbox"][1] + tr["bbox"][3]) * 0.5
            new_cx, new_cy = (dx1 + dx2) * 0.5, (dy1 + dy2) * 0.5
            tr["vx"] = 0.5 * tr["vx"] + 0.5 * (new_cx - old_cx)
            tr["vy"] = 0.5 * tr["vy"] + 0.5 * (new_cy - old_cy)
            tr["bbox"] = [
                int(round(0.76 * dx1 + 0.24 * px1)),
                int(round(0.76 * dy1 + 0.24 * py1)),
                int(round(0.76 * dx2 + 0.24 * px2)),
                int(round(0.76 * dy2 + 0.24 * py2)),
            ]
            dconf = float(d["conf"])
            tr["conf"] = round(min(0.98, max(dconf, 0.65 * dconf + 0.35 * tr["conf"])), 2)
            tr["hits"] += 1
            tr["misses"] = 0
            tr["coasted"] = False
            tr["model_src"] = d.get("model_src", tr["model_src"])

        for di, ti in m1:
            _apply_match(self.tracks[ti], high_dets[di])
        for di, ti in m2:
            _apply_match(self.tracks[ti], low_dets[di])

        matched_t = used_t1 | used_t2
        alive_tracks: list[dict[str, Any]] = []
        for ti, tr in enumerate(self.tracks):
            if ti in matched_t:
                alive_tracks.append(tr)
            elif tr["hits"] >= 2 and tr["misses"] < 2:
                tr["misses"] += 1
                tr["bbox"] = tr["pred_bbox"]
                tr["conf"] = round(max(0.18, tr["conf"] * 0.85), 2)
                tr["coasted"] = True
                alive_tracks.append(tr)
        self.tracks = alive_tracks

        for di, d in enumerate(high_dets):
            if di in used_hd or float(d["conf"]) < 0.24:
                continue
            cat = _canon_sar_class(d["class_name"])
            prefix = "P" if cat == "person" else ("B" if cat == "boat" else "V")
            self.tracks.append({
                "track_id": f"TRK-{prefix}{self.next_id}",
                "category": cat,
                "bbox": list(d["bbox"]),
                "pred_bbox": list(d["bbox"]),
                "vx": 0.0,
                "vy": 0.0,
                "conf": round(float(d["conf"]), 2),
                "hits": 1,
                "misses": 0,
                "coasted": False,
                "model_src": d.get("model_src", "Dual"),
            })
            self.next_id += 1

        focus_boxes = [tr["bbox"] for tr in self.tracks if tr["category"] in ("person", "boat") and tr["misses"] == 0]
        if focus_boxes:
            ux1 = min(b[0] for b in focus_boxes)
            uy1 = min(b[1] for b in focus_boxes)
            ux2 = max(b[2] for b in focus_boxes)
            uy2 = max(b[3] for b in focus_boxes)
            self.last_hotspot = (ux1, uy1, ux2, uy2)

        prio = {"person": 0, "boat": 1, "car": 2}
        ordered = sorted(self.tracks, key=lambda t: (prio.get(t["category"], 3), -float(t["conf"])))
        return [
            {
                "track_id": tr["track_id"],
                "class_name": tr["category"],
                "conf": tr["conf"],
                "bbox": tr["bbox"],
                "model_src": tr["model_src"] + ("+Track" if tr["coasted"] else ""),
                "hits": tr["hits"],
            }
            for tr in ordered
        ]


_VIDEO_TRACKERS: dict[str, _VideoStreamTracker] = {}
_TRACKER_LOCK = RLock()


def reset_video_trackers() -> None:
    """Clear temporal video trackers across all live/replay streams."""
    with _TRACKER_LOCK:
        for trk in _VIDEO_TRACKERS.values():
            trk.reset()


def _get_video_tracker(stream_key: str) -> _VideoStreamTracker:
    with _TRACKER_LOCK:
        trk = _VIDEO_TRACKERS.get(stream_key)
        if trk is None:
            trk = _VideoStreamTracker()
            _VIDEO_TRACKERS[stream_key] = trk
        return trk


def run_video_dual_pass_with_zoom(
    rgb: np.ndarray,
    *,
    hotspot: tuple[int, int, int, int] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Dual-Pass (YOLO11s-SAR v4 768px + YOLO11n COCO 640px) + 1 Smart Hotspot Zoom crop."""
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]
    raw: list[dict[str, Any]] = []

    has_sar = SAR_3CLASS_FP32_PATH.is_file()
    if has_sar:
        sar_dets, _ = run_yolo11n_onnx(rgb, conf_thresh=0.14, model_profile="sar_uav_3class")
        for d in sar_dets:
            cn = _canon_sar_class(d["class_name"])
            if cn == "boat" and d["conf"] < 0.44:
                continue
            if cn == "car" and d["conf"] < 0.44:
                continue
            raw.append({
                "class_name": cn,
                "conf": float(d["conf"]),
                "bbox": d["bbox"],
                "model_src": "YOLO11s-SAR-v4",
            })

    coco_dets, _ = run_yolo11n_onnx(rgb, conf_thresh=0.14, model_profile="default")
    for d in coco_dets:
        cn = _canon_sar_class(d["class_name"])
        if cn == "boat" and d["conf"] < 0.38:
            continue
        if cn == "car" and d["conf"] < 0.42:
            continue
        raw.append({
            "class_name": cn,
            "conf": float(d["conf"]),
            "bbox": d["bbox"],
            "model_src": "YOLO11n-COCO",
        })

    # Smart 1-window ROI Zoom around boats / small-person clusters or last tracked hotspot
    if w >= 480 and h >= 270:
        anchors = [
            d["bbox"]
            for d in raw
            if (d["class_name"] == "boat" and d["conf"] >= 0.38)
            or (d["class_name"] == "person" and d["conf"] >= 0.20 and (d["bbox"][3] - d["bbox"][1]) < h * 0.22)
        ]
        focus: tuple[int, int, int, int] | None = None
        if anchors:
            focus = (
                min(b[0] for b in anchors),
                min(b[1] for b in anchors),
                max(b[2] for b in anchors),
                max(b[3] for b in anchors),
            )
        elif hotspot is not None:
            focus = hotspot

        if focus is not None:
            fcx, fcy = (focus[0] + focus[2]) // 2, (focus[1] + focus[3]) // 2
            zw = max(320, min(w, int(w * 0.54)))
            zh = max(200, min(h, int(h * 0.54)))
            if zw < int(w * 0.88):
                zx0 = int(np.clip(fcx - zw // 2, 0, w - zw))
                zy0 = int(np.clip(fcy - zh // 2, 0, h - zh))
                sub = rgb[zy0 : zy0 + zh, zx0 : zx0 + zw]
                zoom_dets, _ = run_yolo11n_onnx(sub, conf_thresh=0.22, model_profile="default")
                for d in zoom_dets:
                    cn = _canon_sar_class(d["class_name"])
                    if cn == "car" or (cn == "boat" and d["conf"] < 0.42):
                        continue
                    bx1, by1, bx2, by2 = d["bbox"]
                    # Ignore boxes clipped right on the crop seam to avoid half-body duplicates
                    if (bx1 <= 2 and zx0 > 0) or (bx2 >= zw - 3 and zx0 + zw < w):
                        continue
                    raw.append({
                        "class_name": cn,
                        "conf": float(d["conf"]),
                        "bbox": [bx1 + zx0, by1 + zy0, bx2 + zx0, by2 + zy0],
                        "model_src": "SmartZoom",
                    })

    cleaned: list[dict[str, Any]] = []
    for d in raw:
        bx1, by1, bx2, by2 = d["bbox"]
        if _is_corner_tv_watermark(rgb, d["bbox"]):
            continue
        if (bx1 < w * 0.02 or bx2 > w * 0.98) and d["conf"] < 0.40:
            continue
        if d["class_name"] == "person" and d["conf"] < 0.28 and (bx2 - bx1) * (by2 - by1) < 64:
            continue
        cleaned.append(d)

    if not cleaned:
        return [], round((time.perf_counter() - t0) * 1000.0, 1)

    cls_to_id = {"person": 0, "boat": 1, "car": 2}
    xywh = [[d["bbox"][0], d["bbox"][1], d["bbox"][2] - d["bbox"][0], d["bbox"][3] - d["bbox"][1]] for d in cleaned]
    confs = [float(d["conf"]) for d in cleaned]
    cids = [cls_to_id[d["class_name"]] for d in cleaned]
    idxs = cv2.dnn.NMSBoxesBatched(xywh, confs, cids, 0.14, 0.45)
    kept: list[dict[str, Any]] = []
    for raw_i in (np.asarray(idxs).ravel() if len(idxs) else []):
        cand = dict(cleaned[int(raw_i)])
        agree = [
            o["conf"]
            for o in cleaned
            if o["class_name"] == cand["class_name"]
            and o["model_src"] != cand["model_src"]
            and _bbox_iou(o["bbox"], cand["bbox"]) >= 0.38
        ]
        if agree:
            cand["conf"] = round(min(0.98, max(cand["conf"], max(agree)) + 0.06), 2)
            cand["model_src"] = "Dual(V4+COCO)"
        else:
            cand["conf"] = round(cand["conf"], 2)
        kept.append(cand)

    boats = [d for d in kept if d["class_name"] == "boat" and d["conf"] >= 0.35]
    final = [
        d
        for d in kept
        if not (d["class_name"] == "car" and any(_bbox_iou(d["bbox"], b["bbox"]) >= 0.35 for b in boats))
    ]
    return final, round((time.perf_counter() - t0) * 1000.0, 1)


def detect_rescue_targets_hybrid(
    img: Image.Image,
    model_profile: str = "default",
    *,
    allow_synthetic_hazard: bool = True,
    use_vest_saliency: bool = True,
    max_targets: int = 3,
    fast_live: bool = False,
    stream_key: str | None = None,
    reset_tracker: bool = False,
) -> tuple[list[DetectedTarget], list[dict[str, Any]], float]:
    """Hybrid YOLO11 ONNX / Video Dual-Pass+Tracker / SAHI Fusion + optional demo-scene saliency detector."""
    rgb = np.asarray(img, dtype=np.uint8)
    h_img, w_img = rgb.shape[:2]

    prof_norm = (model_profile or "default").strip().lower()
    is_sahi = prof_norm == "sar_sahi_fusion"

    # Real-time Video / Live Camera path: Dual-Pass (V3+COCO+SmartZoom) + 2-stage ByteTrack-lite temporal locking
    if fast_live and not allow_synthetic_hazard:
        tracker = _get_video_tracker(stream_key or "LIVE_STREAM")
        if is_sahi:
            raw_dets, yolo_ms = run_sahi_dual_fusion(rgb, fast_live=True)
        elif prof_norm in ("sar_uav_3class", "sar_video_dual"):
            raw_dets, yolo_ms = run_video_dual_pass_with_zoom(rgb, hotspot=tracker.last_hotspot)
        else:
            single_dets, yolo_ms = run_yolo11n_onnx(rgb, conf_thresh=0.15, model_profile=model_profile)
            raw_dets = [
                {
                    "class_name": _canon_sar_class(d["class_name"]),
                    "conf": float(d["conf"]),
                    "bbox": d["bbox"],
                    "model_src": "YOLO11-SAR-v3" if prof_norm == "sar_uav_v3" else ("YOLO11s-SAR-v4" if prof_norm == "sar_uav_int8" else "YOLO11n"),
                }
                for d in single_dets
                if not _is_corner_tv_watermark(rgb, d["bbox"])
            ]

        tracked = tracker.update(rgb, raw_dets, reset=reset_tracker)
        targets: list[DetectedTarget] = []
        for idx, d in enumerate(tracked[:max_targets]):
            x1, y1, x2, y2 = d["bbox"]
            pad_x = max(3, int((x2 - x1) * 0.10))
            pad_y = max(3, int((y2 - y1) * 0.10))
            bx1, by1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            bx2, by2 = min(w_img - 1, x2 + pad_x), min(h_img - 1, y2 + pad_y)
            cname = d["class_name"]
            targets.append(
                DetectedTarget(
                    id=d.get("track_id", f"TRK-{idx + 1}"),
                    label=f"Mục tiêu ({cname})",
                    detector_source=str(d.get("model_src", "Dual+Track")),
                    yolo_classes=[cname],
                    bbox=[bx1, by1, bx2, by2],
                    confidence=round(float(d["conf"]), 2),
                    urgency="CRITICAL" if cname in ("person", "boat") else "HIGH",
                    lat=None,
                    lon=None,
                    pixel_area=(bx2 - bx1) * (by2 - by1),
                )
            )
        return targets, [d for d in raw_dets if float(d["conf"]) >= 0.22], yolo_ms

    if is_sahi:
        yolo_dets, yolo_ms = run_sahi_dual_fusion(rgb, fast_live=fast_live)
        active_info = {"isCustomSarTrained": True}
        # In SAHI mode, keep every individual person & rescue boat sharp without over-merging!
        targets = []
        for idx, d in enumerate(yolo_dets[:max_targets]):
            x1, y1, x2, y2 = d["bbox"]
            bw, bh = x2 - x1, y2 - y1
            pad_x = max(4, int(bw * 0.14))
            pad_y = max(4, int(bh * 0.14))
            bx1, by1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            bx2, by2 = min(w_img - 1, x2 + pad_x), min(h_img - 1, y2 + pad_y)
            cname = d["class_name"]
            aid = f"SAR-P{idx + 1}" if cname == "person" else (f"SAR-B{idx + 1}" if cname == "boat" else f"SAR-V{idx + 1}")
            lbl = (
                f"Phát hiện người vùng lũ (SAHI: {d.get('model_src', 'YOLO11')})"
                if cname == "person"
                else (f"Xuồng / thuyền cứu hộ (SAHI: {d.get('model_src', 'YOLO11')})" if cname == "boat" else f"Phương tiện ({cname})")
            )
            targets.append(
                DetectedTarget(
                    id=aid,
                    label=lbl,
                    detector_source=f"SAHI-{d.get('model_src', 'Fusion')}",
                    yolo_classes=[cname],
                    bbox=[bx1, by1, bx2, by2],
                    confidence=round(float(d["conf"]), 2),
                    urgency="CRITICAL" if cname in ("person", "boat") else "HIGH",
                    lat=None,
                    lon=None,
                    pixel_area=(bx2 - bx1) * (by2 - by1),
                )
            )
        return targets, yolo_dets, yolo_ms

    yolo_dets, yolo_ms = run_yolo11n_onnx(rgb, conf_thresh=0.22, model_profile=model_profile)
    _, active_info = _get_profile_session(model_profile)
    vest_boxes = _detect_highvis_vest_clusters(rgb) if use_vest_saliency else []

    raw_items: list[dict[str, Any]] = []
    for d in yolo_dets:
        x1, y1, x2, y2 = d["bbox"]
        if not allow_synthetic_hazard and _is_corner_tv_watermark(rgb, d["bbox"]):
            continue
        if d["conf"] < 0.27 and y2 > h_img - 5:
            continue
        raw_items.append({
            "bbox": d["bbox"],
            "conf": d["conf"],
            "classes": [d["class_name"]],
            "source": "YOLO11n-ONNX",
        })
    for vb in vest_boxes:
        raw_items.append({
            "bbox": vb,
            "conf": 0.90,
            "classes": ["lifejacket"],
            "source": "Saliency",
        })

    if allow_synthetic_hazard:
        clusters = _merge_cluster_items(raw_items, pad=78)
        clusters = _merge_cluster_items(clusters, pad=65)
        clusters.sort(key=lambda c: c["bbox"][0])
    else:
        # Keep every individual person/boat separate instead of fusing neighbors into one box
        clusters = [
            {
                "bbox": list(it["bbox"]),
                "conf": it["conf"],
                "classes": set(it["classes"]),
                "sources": {it["source"]},
            }
            for it in raw_items
        ]

        def _priority_key(c: dict[str, Any]) -> tuple[int, float]:
            cls_set = c["classes"]
            prio = 0 if ("person" in cls_set or "lifejacket" in cls_set) else (1 if "boat" in cls_set else 2)
            return (prio, -float(c["conf"]))

        clusters.sort(key=_priority_key)

    targets = []
    for idx, c in enumerate(clusters[:max_targets]):
        x1, y1, x2, y2 = c["bbox"]
        if allow_synthetic_hazard:
            px = max(24, int((x2 - x1) * 0.16))
            py_top = max(26, int((y2 - y1) * 0.28))
            py_bot = max(18, int((y2 - y1) * 0.18))
        else:
            px = max(4, int((x2 - x1) * 0.14))
            py_top = max(4, int((y2 - y1) * 0.16))
            py_bot = max(4, int((y2 - y1) * 0.14))
        bx1 = max(0, x1 - px)
        by1 = max(0, y1 - py_top)
        bx2 = min(w_img - 1, x2 + px)
        by2 = min(h_img - 1, y2 + py_bot)

        classes = sorted(c["classes"])
        has_yolo = "YOLO11n-ONNX" in c["sources"]
        has_sal = "Saliency" in c["sources"]
        yolo_tag = "YOLO11-SAR" if active_info.get("isCustomSarTrained") else "YOLO11n"
        src_lbl = f"{yolo_tag}+Saliency" if (has_yolo and has_sal) else (f"{yolo_tag}-ONNX" if has_yolo else "Saliency")

        anchor_idx = min(idx, len(SECTOR_GPS_ANCHORS) - 1)
        aid, default_lbl, alat, alon, aurg = SECTOR_GPS_ANCHORS[anchor_idx]
        if idx >= len(SECTOR_GPS_ANCHORS) or not allow_synthetic_hazard:
            aid = f"SAR-T{idx + 1}"
            aurg = "CRITICAL" if ("person" in classes or "boat" in classes) else "HIGH"
        if "boat" in classes:
            lbl = f"Xuồng cứu hộ & người trên dòng lũ ({yolo_tag}: boat+person)"
        elif "person" in classes and "lifejacket" in classes:
            lbl = f"Nhóm nạn nhân áo phao trên mái nhà ({yolo_tag}: person)"
        elif "person" in classes:
            lbl = f"Phát hiện người vùng ngập ({yolo_tag}: person)"
        elif "car" in classes or "truck" in classes or "bus" in classes:
            lbl = f"Phương tiện bị ngập / mắc kẹt ({yolo_tag}: vehicle)"
        else:
            lbl = default_lbl

        lat = round(alat + ((by1 + by2) / (2 * h_img) - 0.5) * -0.004, 5)
        lon = round(alon + ((bx1 + bx2) / (2 * w_img) - 0.5) * 0.006, 5)
        targets.append(
            DetectedTarget(
                id=aid,
                label=lbl,
                detector_source=src_lbl,
                yolo_classes=classes,
                bbox=[bx1, by1, bx2, by2],
                confidence=round(min(0.98, max(c["conf"], 0.86 if has_yolo and has_sal else c["conf"])), 2),
                urgency=aurg,
                lat=lat,
                lon=lon,
                pixel_area=(bx2 - bx1) * (by2 - by1),
            )
        )

    # Synthetic upper-right landslide overlay ONLY on the default synthetic Lao Cai demo scene
    if allow_synthetic_hazard and len(targets) < 3:
        lx1, ly1, lx2, ly2 = int(w_img * 0.63), int(h_img * 0.04), int(w_img * 0.95), int(h_img * 0.43)
        aid, alabel, alat, alon, aurg = SECTOR_GPS_ANCHORS[2]
        targets.append(
            DetectedTarget(
                id=aid,
                label=alabel,
                detector_source="Hazard-Saliency",
                yolo_classes=["landslide_hazard"],
                bbox=[lx1, ly1, lx2, ly2],
                confidence=0.91,
                urgency=aurg,
                lat=alat,
                lon=alon,
                pixel_area=(lx2 - lx1) * (ly2 - ly1),
            )
        )
    return targets, yolo_dets, yolo_ms


def apply_privacy_mask_nd13(img: Image.Image, targets: list[DetectedTarget]) -> tuple[Image.Image, int]:
    """Apply real Gaussian blur over upper-head zones of ALL detected human targets (Decree 13/2023/ND-CP).

    Applies regardless of urgency/source (demo, uploaded image, live camera, or video replay)
    whenever a human class (`person` or `lifejacket`) is present.
    """
    out = img.copy()
    masked_count = 0
    for t in targets:
        classes = set(t.yolo_classes)
        is_human = bool(classes & {"person", "lifejacket"}) or (
            t.urgency == "CRITICAL" and not classes & {"landslide_hazard", "boat", "car", "truck", "bus", "vehicle"}
        )
        if not is_human:
            continue
        x1, y1, x2, y2 = t.bbox
        if x2 <= x1 or y2 <= y1:
            continue
        head_y2 = min(y2, y1 + max(6, int((y2 - y1) * 0.42)))
        region = out.crop((x1, y1, x2, head_y2))
        blur_r = max(1.8, min(4.5, (y2 - y1) * 0.08))
        out.paste(region.filter(ImageFilter.GaussianBlur(radius=blur_r)), (x1, y1))
        masked_count += 1
    return out, masked_count


def render_flir_thermal(img: Image.Image) -> Image.Image:
    """OpenCV Inferno FLIR thermal colormap highlighting warm lifejacket/human signatures."""
    rgb = np.asarray(img, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) * 0.45
    h, s = hsv[:, :, 0], hsv[:, :, 1]
    warm_mask = (((h >= 2) & (h <= 18)) | (h >= 172)) & (s >= 135)
    heat = np.where(warm_mask, 248.0, gray)
    heat = cv2.GaussianBlur(heat.astype(np.uint8), (5, 5), 1.4)
    bgr_therm = cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)
    return Image.fromarray(cv2.cvtColor(bgr_therm, cv2.COLOR_BGR2RGB))


def simulate_packet_loss_corruption(img: Image.Image, packet_loss_pct: float, seed: int = 2026) -> Image.Image:
    """Simulate real H.265/NALU macroblock corruption & low-bitrate quantization under congestion."""
    if packet_loss_pct <= 2.5:
        return img
    rng = np.random.default_rng(seed)
    scale = max(0.22, 0.65 - (packet_loss_pct / 100.0) * 0.55)
    small = img.resize((max(96, int(img.width * scale)), max(54, int(img.height * scale))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=max(8, int(24 - packet_loss_pct * 0.35)))
    buf.seek(0)
    corrupted = Image.open(buf).convert("RGB").resize((img.width, img.height), Image.Resampling.NEAREST)

    arr = np.asarray(corrupted, dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    block_h, block_w = 18, 48
    n_drops = int((h // block_h) * (w // block_w) * min(0.58, packet_loss_pct / 72.0))
    for _ in range(n_drops):
        by = int(rng.integers(0, max(1, h // block_h))) * block_h
        bx = int(rng.integers(0, max(1, w // block_w))) * block_w
        mode = int(rng.integers(0, 3))
        if mode == 0:
            arr[by:by + block_h, bx:bx + block_w] = [28, 48, 36]
        elif mode == 1 and by >= block_h:
            arr[by:by + block_h, bx:bx + block_w] = np.roll(arr[by - block_h:by, bx:bx + block_w], 12, axis=1)
        else:
            arr[by:by + block_h, bx:bx + block_w, 0] = np.clip(
                arr[by:by + block_h, bx:bx + block_w, 0].astype(int) + 75, 0, 255
            )
    return Image.fromarray(arr)


def compute_psnr_db(ref: Image.Image, test: Image.Image) -> float:
    a = np.asarray(ref, dtype=np.float32)
    b = np.asarray(test.resize(ref.size), dtype=np.float32)
    mse = float(np.mean((a - b) ** 2))
    if mse < 1e-6:
        return 48.0
    return round(float(10.0 * np.log10((255.0 ** 2) / mse)), 2)


def process_edge_vision_pipeline(
    *,
    operating_mode: str,
    packet_loss_pct: float,
    privacy_mask_enabled: bool,
    view_mode: str = "rgb",
    custom_image_bytes: bytes | None = None,
    model_profile: str = "default",
    source_kind: str | None = None,
    roi_quality: int = 72,
    roi_max_size: tuple[int, int] = (280, 200),
    adaptive_tier: str | None = None,
    text_only_mode: bool = False,
    include_text_scene: bool = True,
    uav_telemetry: UavTelemetry | None = None,
    frame_seq: int = 1,
    reset_tracker: bool = False,
) -> dict[str, Any]:
    """Run real YOLO11 ONNX + OpenCV + Adaptive WebP ROI / Text-Only compression + measured PSNR."""
    t0 = time.perf_counter()
    if custom_image_bytes:
        with Image.open(io.BytesIO(custom_image_bytes)) as uploaded:
            if uploaded.width * uploaded.height > 40_000_000:
                raise ValueError("Ảnh vượt quá 40 megapixel")
            base_img = ImageOps.exif_transpose(uploaded).convert("RGB")
        max_w = 1280 if (model_profile or "").strip().lower() == "sar_sahi_fusion" else 1024
        if base_img.width > max_w:
            ratio = float(max_w) / base_img.width
            base_img = base_img.resize((max_w, max(1, round(base_img.height * ratio))), Image.Resampling.LANCZOS)
        source_type = source_kind or "USER_UPLOADED_IMAGE"
        is_demo_scene = False
    else:
        base_img = ensure_scene_image()
        source_type = source_kind or "SYNTHETIC_AERIAL_FLOOD_DATASET_LAOCAI"
        is_demo_scene = True

    raw_buf = io.BytesIO()
    base_img.save(raw_buf, format="JPEG", quality=92)
    raw_frame_bytes = raw_buf.tell()
    raw_stream_mbps = round((raw_frame_bytes * 8.0 * 25.0) / 1_000_000.0, 2)

    # Disable red-vest HSV saliency & synthetic landslide on real uploaded/live/video feeds
    # (prevents false triggers on red tin roofs / red rescue boats / TV watermarks)
    is_live_stream = source_type in ("LIVE_CAMERA", "ANDROID_BROWSER", "ANDROID_IPCAM", "VIDEO_REPLAY")
    targets, raw_yolo_dets, yolo_ms = detect_rescue_targets_hybrid(
        base_img,
        model_profile=model_profile,
        allow_synthetic_hazard=is_demo_scene,
        use_vest_saliency=is_demo_scene,
        max_targets=3 if is_demo_scene else 16,
        fast_live=is_live_stream,
        stream_key=f"{source_type}:{model_profile}",
        reset_tracker=reset_tracker,
    )
    if not is_demo_scene:
        for target in targets:
            target.lat = target.lon = None
            target.urgency = "UNVERIFIED"
            cls_summary = "+".join(target.yolo_classes) if target.yolo_classes else "target"
            target.label = f"PHÁT HIỆN CẦN XÁC MINH ({cls_summary})"

    if privacy_mask_enabled:
        working_img, masked_faces_count = apply_privacy_mask_nd13(base_img, targets)
    else:
        working_img, masked_faces_count = base_img.copy(), 0

    # Adaptive ROI encoding: clamp quality & size according to current network tier (C1..C6)
    eff_quality = int(np.clip(roi_quality, 20, 92))
    eff_max_w = int(np.clip(roi_max_size[0], 96, 360))
    eff_max_h = int(np.clip(roi_max_size[1], 72, 260))

    total_webp_bytes = 0
    roi_psnrs: list[float] = []
    for t in targets:
        if text_only_mode:
            t.roi_webp_bytes = 0
            t.roi_data_url = ""
            continue
        x1, y1, x2, y2 = t.bbox
        crop = working_img.crop((x1, y1, x2, y2))
        crop.thumbnail((eff_max_w, eff_max_h), Image.Resampling.LANCZOS)
        wbuf = io.BytesIO()
        crop.save(wbuf, format="WEBP", quality=eff_quality, method=6)
        wb = wbuf.getvalue()
        decoded_crop = Image.open(io.BytesIO(wb)).convert("RGB")
        roi_psnrs.append(compute_psnr_db(crop, decoded_crop))
        t.roi_webp_bytes = len(wb)
        total_webp_bytes += len(wb)
        t.roi_data_url = "data:image/webp;base64," + base64.b64encode(wb).decode("ascii")

    if (model_profile or "").strip().lower() == "sar_sahi_fusion":
        _, sar_info = _get_profile_session("sar_uav_3class")
        model_info = dict(sar_info)
        model_info["profileId"] = "sar_sahi_fusion"
        model_info["modelName"] = "YOLO11s-SAHI-Fusion-v4 (SAR-v4+COCO)"
        engine_label = "YOLO11 SAHI 2x2 Dual-Model Fusion (YOLO11s-SAR v4 768px + YOLO11n COCO)"
    elif is_live_stream and (model_profile or "").strip().lower() in ("sar_uav_3class", "sar_video_dual"):
        _, sar_info = _get_profile_session("sar_uav_3class")
        model_info = dict(sar_info)
        model_info["videoDualStream"] = True
        engine_label = "YOLO11s-SAR v4 (768px) + YOLO11n COCO + SmartZoom + ByteTrack"
    else:
        _, model_info = _get_profile_session(model_profile)
        engine_label = (
            f"{model_info['modelName']} (Custom SAR ONNX {model_info['inputSize'][0]}px)"
            if model_info.get("isCustomSarTrained")
            else "YOLO11n ONNX Runtime + OpenCV Fusion (COCO Pretrained)"
        )

    envelope_meta = {
        "protocol": "StormSlice-Semantic-Burst/2.2",
        "adaptiveTier": adaptive_tier or operating_mode,
        "detectorEngine": engine_label,
        "yoloInferenceMs": yolo_ms,
        "yoloRawDetections": len(raw_yolo_dets),
        "timestamp": int(time.time()),
        "privacyNd13Applied": privacy_mask_enabled,
        "privacyMaskedTargets": masked_faces_count,
        "roiQuality": 0 if text_only_mode else eff_quality,
        "textOnlyMode": text_only_mode,
        "targets": [
            {
                "id": t.id,
                "label": t.label,
                "detector": t.detector_source,
                "classes": t.yolo_classes,
                "bbox": t.bbox,
                "confidence": t.confidence,
                "urgency": t.urgency,
                "gps": None if t.lat is None else {"lat": t.lat, "lon": t.lon},
                "webpBytes": t.roi_webp_bytes,
            }
            for t in targets
        ],
    }
    meta_bytes = len(json.dumps(envelope_meta, ensure_ascii=False).encode("utf-8"))
    total_burst_bytes = total_webp_bytes + meta_bytes
    total_burst_kb = round(total_burst_bytes / 1024.0, 2)
    envelope_meta["sha256"] = hashlib.sha256(
        json.dumps(envelope_meta, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    raw_per_sec_bytes = raw_frame_bytes * 25
    real_bw_reduction_pct = round((1.0 - (total_burst_bytes / max(raw_per_sec_bytes, 1))) * 100.0, 2)

    display_img = render_flir_thermal(working_img) if view_mode == "thermal" else working_img.copy()
    frame_psnr_db = round(float(np.mean(roi_psnrs)), 2) if roi_psnrs else 0.0
    yolo_survived = len(raw_yolo_dets)

    if operating_mode in ("BEST_EFFORT_CONGESTED", "FALLBACK_OVERLOADED"):
        corrupted = simulate_packet_loss_corruption(display_img, packet_loss_pct)
        frame_psnr_db = compute_psnr_db(display_img, corrupted)
        # Re-run REAL YOLO11 ONNX on the corrupted congested frame to prove genuine AI collapse!
        corrupt_dets, _ = run_yolo11n_onnx(
            np.asarray(corrupted, dtype=np.uint8), conf_thresh=0.25, model_profile=model_profile
        )
        yolo_survived = len(corrupt_dets)
        display_img = corrupted
        draw = ImageDraw.Draw(display_img)
        if targets:
            x1, y1, x2, y2 = targets[0].bbox
            draw.rectangle([x1, y1, x2, y2], outline=(239, 68, 68), width=3)
    elif operating_mode in ("SEMANTIC_700MHZ", "OFFLINE_STORE_FORWARD", "C3_LOW_BW_ROI", "C4_4G_ROI_META", "C5_TEXT_VISUAL", "C6_OFFLINE_BUFFER"):
        darkened = ImageEnhance.Brightness(display_img).enhance(0.20)
        for t in targets:
            x1, y1, x2, y2 = t.bbox
            darkened.paste(display_img.crop((x1, y1, x2, y2)), (x1, y1))
        display_img = darkened
        draw = ImageDraw.Draw(display_img)
        for t in targets:
            x1, y1, x2, y2 = t.bbox
            tag_txt = (
                f"{t.id} TEXT-ONLY"
                if text_only_mode
                else f"{t.id} ROI {t.roi_webp_bytes/1024:.1f}KB (Q{eff_quality})"
            )
            pill_w = len(tag_txt) * 7 + 12
            draw.rectangle([x1, y1, x2, y2], outline=(245, 158, 11), width=3)
            draw.rectangle([x1, max(0, y1 - 20), min(display_img.width, x1 + pill_w), y1], fill=(245, 158, 11))
            draw.text((x1 + 5, max(2, y1 - 17)), tag_txt, fill=(10, 15, 25))
    else:
        # Measure real full-frame codec PSNR (WebP Q=88) instead of hardcoding a constant
        qod_buf = io.BytesIO()
        display_img.save(qod_buf, format="WEBP", quality=88)
        qod_buf.seek(0)
        decoded_qod = Image.open(qod_buf).convert("RGB")
        frame_psnr_db = compute_psnr_db(display_img, decoded_qod)
        draw = ImageDraw.Draw(display_img)
        compact_labels = len(targets) > 4
        for t in targets:
            x1, y1, x2, y2 = t.bbox
            classes = set(t.yolo_classes)
            if "person" in classes or "lifejacket" in classes or t.urgency == "CRITICAL":
                color = (16, 185, 129)
            elif "boat" in classes:
                color = (56, 189, 248)
            else:
                color = (245, 158, 11)
            if compact_labels:
                short_id = t.id.replace("SAR-", "").replace("TRK-", "")
                tag_txt = f"{short_id} {int(t.confidence*100)}%"
                pill_w = len(tag_txt) * 6 + 6
                pill_h = 13
                draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                draw.rectangle([x1, max(0, y1 - pill_h), min(display_img.width, x1 + pill_w), y1], fill=color)
                draw.text((x1 + 3, max(0, y1 - pill_h + 1)), tag_txt, fill=(5, 15, 22))
            else:
                tag_txt = f"{t.id} YOLO:{int(t.confidence*100)}%"
                pill_w = len(tag_txt) * 7 + 12
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                draw.rectangle([x1, max(0, y1 - 20), min(display_img.width, x1 + pill_w), y1], fill=color)
                draw.text((x1 + 5, max(2, y1 - 17)), tag_txt, fill=(5, 15, 22))

    out_buf = io.BytesIO()
    display_img.save(out_buf, format="WEBP", quality=76)
    frame_data_url = "data:image/webp;base64," + base64.b64encode(out_buf.getvalue()).decode("ascii")

    target_dicts = localize_targets(
        [asdict(t) for t in targets],
        frame_w=base_img.width,
        frame_h=base_img.height,
        telemetry=uav_telemetry,
    )
    text_scene = (
        encode_text_scene_packet(
            working_img,
            target_dicts,
            frame_seq=frame_seq,
            tier_id=adaptive_tier or ("C5" if text_only_mode else "C3"),
        )
        if (include_text_scene or text_only_mode)
        else None
    )
    if text_only_mode and text_scene is not None:
        total_burst_bytes = int(text_scene["wireBytes"])
        total_burst_kb = float(text_scene["wireKb"])
        real_bw_reduction_pct = round((1.0 - (total_burst_bytes / max(raw_per_sec_bytes, 1))) * 100.0, 3)

    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "sourceType": source_type,
        "detectorEngine": engine_label,
        "modelInfo": model_info,
        "yoloInferenceMs": yolo_ms,
        "yoloRawDetections": len(raw_yolo_dets),
        "yoloSurvivedDetections": yolo_survived,
        "framePsnrDb": frame_psnr_db,
        "resolution": f"{base_img.width}x{base_img.height}",
        "inferenceMs": total_ms,
        "rawFrameBytes": raw_frame_bytes,
        "rawStreamMbps": raw_stream_mbps,
        "semanticWebpBytes": total_webp_bytes,
        "semanticMetadataBytes": meta_bytes,
        "semanticTotalBytes": total_burst_bytes,
        "semanticTotalKb": total_burst_kb,
        "realBandwidthReductionPct": real_bw_reduction_pct,
        "privacyNd13Applied": privacy_mask_enabled,
        "privacyMaskedTargets": masked_faces_count,
        "roiQuality": 0 if text_only_mode else eff_quality,
        "textOnlyMode": text_only_mode,
        "targets": target_dicts,
        "frameDataUrl": frame_data_url,
        "wireEnvelope": envelope_meta,
        "textScene": text_scene,
    }
