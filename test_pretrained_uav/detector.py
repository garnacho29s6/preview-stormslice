"""Open-Source Pretrained UAV / SAR Object Detection Engines for `test_pretrained_uav/`.

Wraps verified open-source pretrained checkpoints (all run via CPU ONNX Runtime, zero PyTorch needed):
1. `visdrone_yolo26s`    : EdgeFirst/visdrone-yolo26-det (1344x768 native widescreen, 10 VisDrone classes)
2. `seadronessee_yolov8s`: dronefreak/seadronessee-yolov8s (960x960, 5 maritime SAR classes)
3. `opensource_sar_fusion`: VisDrone YOLO26s (1344x768 aerial people) + YOLO11n COCO (boats & oblique people)
4. `stormslice_sahi`     : Existing StormSlice SAHI Dual-Model Fusion for direct A/B comparison
"""
from __future__ import annotations

import base64
import io
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFilter

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.edge_vision_codec import (
    _bbox_iou,
    _is_corner_tv_watermark,
    run_sahi_dual_fusion,
    run_yolo11n_onnx,
)

VISDRONE_ONNX = MODELS_DIR / "visdrone_yolo26s_1344x768.onnx"
SEADRONESSEE_ONNX = MODELS_DIR / "seadronessee_yolov8s_960.onnx"

VISDRONE_LABELS = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]
SEADRONESSEE_LABELS = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]

MODEL_CATALOG: dict[str, dict[str, str]] = {
    "opensource_sar_fusion": {
        "title": "Hợp nhất Mã nguồn mở (VisDrone YOLO26s 1344px + COCO Boats)",
        "repo": "EdgeFirst/visdrone-yolo26-det + ultralytics/yolo11n (AGPL-3.0)",
        "description": "Kết hợp VisDrone YOLO26s 1344×768 (1 lượt cực nhạy người nhỏ từ trên cao) + YOLO11n COCO (bắt xuồng/thuyền & người góc xiên).",
    },
    "visdrone_yolo26s": {
        "title": "EdgeFirst VisDrone YOLO26s (1344×768 Native)",
        "repo": "huggingface.co/EdgeFirst/visdrone-yolo26-det (AGPL-3.0)",
        "description": "Mô hình mã nguồn mở train sẵn trên VisDrone2019-DET ở độ phân giải gốc 1344×768 chuyên bắt người & xe nhỏ từ UAV.",
    },
    "seadronessee_yolov8s": {
        "title": "SeaDronesSee YOLOv8s Maritime SAR (960px)",
        "repo": "huggingface.co/dronefreak/seadronessee-yolov8s (AGPL-3.0)",
        "description": "Mô hình mã nguồn mở train sẵn trên SeaDronesSee chuyên cứu hộ mặt nước mở (swimmer, boat, jetski, life_saving_appliances, buoy).",
    },
    "stormslice_sahi": {
        "title": "StormSlice SAHI Fusion v4 (Đối chứng hiện tại)",
        "repo": "Local StormSlice YOLO11s-SAR v4 (768px) + YOLO11n SAHI 2×2",
        "description": "Pipeline SAHI 2×2 dùng trọng số YOLO11s-SAR v4 (768px Person+Video) kết hợp YOLO11n COCO để đối chiếu trực tiếp A/B trên cùng ảnh/video.",
    },
}

_SESSIONS: dict[str, ort.InferenceSession] = {}


def _get_session(path: Path) -> ort.InferenceSession:
    key = str(path)
    if key not in _SESSIONS:
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu file mô hình: {path.name}. Hãy chạy download_models.py trước.")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        _SESSIONS[key] = ort.InferenceSession(key, sess_options=opts, providers=["CPUExecutionProvider"])
    return _SESSIONS[key]


def _category_of(label: str) -> str:
    low = label.lower()
    if low in ("pedestrian", "people", "person", "swimmer", "life_saving_appliances"):
        return "person"
    if low in ("boat", "jetski"):
        return "boat"
    return "other"


def _run_generic_yolo_onnx(
    path: Path,
    rgb: np.ndarray,
    labels: list[str],
    *,
    conf_thr: float = 0.25,
    filter_watermark: bool = True,
    source_tag: str = "",
) -> tuple[list[dict[str, Any]], float]:
    sess = _get_session(path)
    inp = sess.get_inputs()[0]
    inp_h, inp_w = int(inp.shape[2]), int(inp.shape[3])
    h, w = rgb.shape[:2]

    scale = min(inp_w / w, inp_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    canvas = np.full((inp_h, inp_w, 3), 114, dtype=np.uint8)
    px, py = (inp_w - nw) // 2, (inp_h - nh) // 2
    canvas[py : py + nh, px : px + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    blob = np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

    t0 = time.perf_counter()
    raw = sess.run(None, {inp.name: blob})[0][0]
    ms = round((time.perf_counter() - t0) * 1000.0, 1)

    preds = raw.T if raw.shape[0] < raw.shape[1] else raw
    boxes = preds[:, :4].copy()
    scores = preds[:, 4:].copy()
    if float(np.max(boxes)) <= 1.5:
        boxes[:, [0, 2]] *= inp_w
        boxes[:, [1, 3]] *= inp_h
    if float(np.min(scores)) < -0.1 or float(np.max(scores)) > 1.1:
        scores = 1.0 / (1.0 + np.exp(-np.clip(scores, -30, 30)))

    cids = np.argmax(scores, axis=1)
    confs = scores[np.arange(len(scores)), cids]
    keep = confs >= conf_thr
    if not np.any(keep):
        return [], ms

    b = boxes[keep]
    cf = confs[keep]
    cl = cids[keep]
    xywh = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 2], b[:, 3]], axis=1)
    idxs = cv2.dnn.NMSBoxesBatched(xywh.tolist(), cf.tolist(), cl.tolist(), conf_thr, 0.45)

    dets: list[dict[str, Any]] = []
    for i in np.asarray(idxs).ravel():
        x, y, bw, bh = xywh[i]
        x1 = int(np.clip((x - px) / scale, 0, w - 1))
        y1 = int(np.clip((y - py) / scale, 0, h - 1))
        x2 = int(np.clip((x + bw - px) / scale, 0, w - 1))
        y2 = int(np.clip((y + bh - py) / scale, 0, h - 1))
        if (x2 - x1) < 4 or (y2 - y1) < 5:
            continue
        if filter_watermark and _is_corner_tv_watermark(rgb, [x1, y1, x2, y2]):
            continue
        cid = int(cl[i])
        lbl = labels[cid] if cid < len(labels) else f"cls_{cid}"
        dets.append({
            "label": lbl,
            "category": _category_of(lbl),
            "conf": round(float(cf[i]), 2),
            "bbox": [x1, y1, x2, y2],
            "modelSource": source_tag or path.stem,
        })
    return dets, ms


def _run_opensource_sar_fusion(
    rgb: np.ndarray,
    *,
    conf_thr: float = 0.25,
    filter_watermark: bool = True,
) -> tuple[list[dict[str, Any]], float]:
    """Single-pass 1344x768 VisDrone YOLO26s (aerial people) + 2x2 YOLO11n COCO (boats & oblique people)."""
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]

    # 1. EdgeFirst VisDrone YOLO26s 1344x768 (1 crisp widescreen pass!)
    vis_dets, _ = _run_generic_yolo_onnx(
        VISDRONE_ONNX, rgb, VISDRONE_LABELS,
        conf_thr=conf_thr, filter_watermark=filter_watermark, source_tag="VisDrone-YOLO26s-1344",
    )

    # 2. Fast 2x2 YOLO11n COCO pass for rescue boats & close-up/oblique persons
    tw, th = int(w * 0.58), int(h * 0.58)
    tiles = [(0, 0, w, h), (0, 0, tw, th), (w - tw, 0, w, th), (0, h - th, tw, h), (w - tw, h - th, w, h)]
    coco_dets: list[dict[str, Any]] = []
    for x0, y0, x1, y1 in tiles:
        sub = rgb[y0:y1, x0:x1]
        for d in run_yolo11n_onnx(sub, conf_thresh=max(0.26, conf_thr), model_profile="default")[0]:
            if d["class_name"] == "boat" and d["conf"] < 0.42:
                continue
            bx1, by1, bx2, by2 = d["bbox"]
            bbox = [bx1 + x0, by1 + y0, bx2 + x0, by2 + y0]
            if filter_watermark and _is_corner_tv_watermark(rgb, bbox):
                continue
            coco_dets.append({
                "label": d["class_name"],
                "category": _category_of(d["class_name"]),
                "conf": round(float(d["conf"]), 2),
                "bbox": bbox,
                "modelSource": "YOLO11n-COCO",
            })

    merged: list[dict[str, Any]] = []
    for d in vis_dets:
        # Focus VisDrone on people + clear vehicles (ignore noisy motor/tricycle overlapping boats)
        if d["category"] == "person" or d["conf"] >= 0.45:
            merged.append(d)
    merged.extend(coco_dets)

    if not merged:
        return [], round((time.perf_counter() - t0) * 1000.0, 1)

    cat_to_id = {"person": 0, "boat": 1, "other": 2}
    xywh = [[d["bbox"][0], d["bbox"][1], d["bbox"][2] - d["bbox"][0], d["bbox"][3] - d["bbox"][1]] for d in merged]
    confs = [float(d["conf"]) for d in merged]
    cids = [cat_to_id[d["category"]] for d in merged]
    idxs = cv2.dnn.NMSBoxesBatched(xywh, confs, cids, conf_thr, 0.42)
    kept = [merged[int(i)] for i in np.asarray(idxs).ravel()] if len(idxs) else []

    # Boat wins over overlapping motor/car in flooded roads
    boats = [d for d in kept if d["category"] == "boat"]
    final: list[dict[str, Any]] = []
    for d in kept:
        if d["category"] == "other" and any(_bbox_iou(d["bbox"], b["bbox"]) >= 0.30 for b in boats):
            continue
        final.append(d)
    final.sort(key=lambda d: (cat_to_id[d["category"]], -float(d["conf"])))
    return final, round((time.perf_counter() - t0) * 1000.0, 1)


def detect_with_model(
    img: Image.Image,
    *,
    model_id: str = "opensource_sar_fusion",
    conf: float = 0.25,
    filter_watermark: bool = True,
    privacy_mask: bool = False,
) -> dict[str, Any]:
    """Run selected open-source pretrained model and render crisp annotated WebP preview."""
    work = img.convert("RGB")
    if work.width > 1280:
        ratio = 1280.0 / work.width
        work = work.resize((1280, max(1, round(work.height * ratio))), Image.Resampling.LANCZOS)
    rgb = np.asarray(work, dtype=np.uint8)

    if model_id == "visdrone_yolo26s":
        dets, ms = _run_generic_yolo_onnx(
            VISDRONE_ONNX, rgb, VISDRONE_LABELS,
            conf_thr=conf, filter_watermark=filter_watermark, source_tag="VisDrone-YOLO26s-1344",
        )
    elif model_id == "seadronessee_yolov8s":
        dets, ms = _run_generic_yolo_onnx(
            SEADRONESSEE_ONNX, rgb, SEADRONESSEE_LABELS,
            conf_thr=conf, filter_watermark=filter_watermark, source_tag="SeaDronesSee-YOLOv8s",
        )
    elif model_id == "stormslice_sahi":
        raw_sahi, ms = run_sahi_dual_fusion(rgb, fast_live=False)
        dets = [
            {
                "label": d["class_name"],
                "category": _category_of(d["class_name"]),
                "conf": round(float(d["conf"]), 2),
                "bbox": d["bbox"],
                "modelSource": d.get("model_src", "StormSlice-SAHI"),
            }
            for d in raw_sahi
            if float(d["conf"]) >= conf
        ]
    else:
        model_id = "opensource_sar_fusion"
        dets, ms = _run_opensource_sar_fusion(rgb, conf_thr=conf, filter_watermark=filter_watermark)

    # Optional ND 13 privacy blur on person head regions
    out_img = work.copy()
    if privacy_mask:
        for d in dets:
            if d["category"] != "person":
                continue
            x1, y1, x2, y2 = d["bbox"]
            hy2 = min(y2, y1 + max(6, int((y2 - y1) * 0.38)))
            r = max(1.4, min(4.5, (y2 - y1) * 0.08))
            out_img.paste(out_img.crop((x1, y1, x2, hy2)).filter(ImageFilter.GaussianBlur(radius=r)), (x1, y1))

    draw = ImageDraw.Draw(out_img)
    for idx, d in enumerate(dets, 1):
        x1, y1, x2, y2 = d["bbox"]
        cat = d["category"]
        col = (16, 185, 129) if cat == "person" else ((56, 189, 248) if cat == "boat" else (245, 158, 11))
        short_lbl = f"{'P' if cat == 'person' else ('B' if cat == 'boat' else 'V')}{idx} {int(d['conf']*100)}%"
        pw = len(short_lbl) * 6 + 6
        draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
        draw.rectangle([x1, max(0, y1 - 13), min(out_img.width, x1 + pw), y1], fill=col)
        draw.text((x1 + 3, max(0, y1 - 12)), short_lbl, fill=(5, 15, 22))

    buf = io.BytesIO()
    out_img.save(buf, format="WEBP", quality=82)
    b64 = "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    counts = {
        "person": sum(1 for d in dets if d["category"] == "person"),
        "boat": sum(1 for d in dets if d["category"] == "boat"),
        "other": sum(1 for d in dets if d["category"] == "other"),
    }
    meta = MODEL_CATALOG[model_id]
    return {
        "modelId": model_id,
        "modelTitle": meta["title"],
        "sourceRepo": meta["repo"],
        "modelDescription": meta["description"],
        "resolution": f"{work.width}x{work.height}",
        "inferenceMs": ms,
        "counts": counts,
        "detections": dets,
        "annotatedDataUrl": b64,
    }
