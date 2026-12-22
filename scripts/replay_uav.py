"""Run the person detector locally on UAV RGB images or recorded video."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi"}


def tile_offsets(length, size):
    last = max(0, length - size)
    return sorted({*range(0, last, max(1, size * 3 // 4)), last})


class PersonDetector:
    def __init__(self, weights, confidence, tile_size=0):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(weights), sess_options=options, providers=["CPUExecutionProvider"]
        )
        model_input = self.session.get_inputs()[0]
        if (model_input.type != "tensor(float)" or model_input.shape[:2] != [1, 3]
                or not all(isinstance(dim, int) and dim > 0 for dim in model_input.shape[2:])):
            raise ValueError("Expected a static FP32 YOLO11 ONNX input [1, 3, H, W].")
        self.height, self.width = model_input.shape[2:]
        output_shape = self.session.get_outputs()[0].shape
        if len(output_shape) != 3 or output_shape[0] != 1 or output_shape[1] not in (5, 7, 84):
            raise ValueError("Expected raw YOLO11 1-class, 3-class SAR, or 80-class COCO output. Export with nms=False.")
        self.num_classes = output_shape[1] - 4
        if self.num_classes == 1:
            self.class_map = {0: "person"}
        elif self.num_classes == 3:
            self.class_map = {0: "person", 1: "boat", 2: "vehicle"}
        else:
            self.class_map = {0: "person", 2: "car", 5: "bus", 7: "truck", 8: "boat"}
        self.input_name = model_input.name
        self.confidence = confidence
        self.tile_size = tile_size

    def predict_tile(self, rgb, x_offset, y_offset):
        height, width = rgb.shape[:2]
        scale = min(self.width / width, self.height / height)
        scaled_w, scaled_h = max(1, round(width * scale)), max(1, round(height * scale))
        pad_x, pad_y = (self.width - scaled_w) // 2, (self.height - scaled_h) // 2
        canvas = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + scaled_h, pad_x:pad_x + scaled_w] = cv2.resize(
            rgb, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR
        )
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        predictions = self.session.run(None, {self.input_name: blob})[0][0].T
        scores_mat = predictions[:, 4:]
        cls_ids = np.argmax(scores_mat, axis=1)
        best_scores = scores_mat[np.arange(len(scores_mat)), cls_ids]
        keep = (best_scores > self.confidence) & np.isin(cls_ids, list(self.class_map))
        boxes, scores, classes = [], [], []
        for row, cid, score in zip(predictions[keep, :4], cls_ids[keep], best_scores[keep]):
            cx, cy, box_w, box_h = row
            x1, x2 = np.clip((np.array([cx - box_w / 2, cx + box_w / 2]) - pad_x) / scale, 0, width)
            y1, y2 = np.clip((np.array([cy - box_h / 2, cy + box_h / 2]) - pad_y) / scale, 0, height)
            if x2 - x1 >= 1 and y2 - y1 >= 1:
                boxes.append([float(x1 + x_offset), float(y1 + y_offset), float(x2 - x1), float(y2 - y1)])
                scores.append(float(score))
                classes.append(int(cid))
        return boxes, scores, classes

    def predict(self, rgb):
        start = time.perf_counter()
        height, width = rgb.shape[:2]
        size = self.tile_size or max(height, width)
        boxes, scores, classes = [], [], []
        for top in tile_offsets(height, size):
            for left in tile_offsets(width, size):
                tile_boxes, tile_scores, tile_classes = self.predict_tile(
                    rgb[top:top + size, left:left + size], left, top
                )
                boxes.extend(tile_boxes)
                scores.extend(tile_scores)
                classes.extend(tile_classes)
        indices = (
            np.asarray(cv2.dnn.NMSBoxesBatched(boxes, scores, classes, self.confidence, 0.45)).ravel()
            if boxes
            else np.array([], dtype=np.int32)
        )
        detections = []
        for index in indices:
            x, y, w, h = boxes[index]
            cid = classes[index]
            detections.append({
                "class": self.class_map.get(cid, "person"),
                "score": round(scores[index], 4),
                "xyxy_px": [round(value, 1) for value in (x, y, x + w, y + h)],
            })
        return detections, round((time.perf_counter() - start) * 1000, 1)


def frames(source, every):
    if source.suffix.lower() in IMAGE_SUFFIXES:
        with Image.open(source) as image:
            yield 0, None, np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        return
    from core.video_io import open_video
    capture = open_video(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {source.name}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame = 0
        while capture.grab():
            if frame % every == 0:
                ok, bgr = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode {source.name} frame {frame}")
                position = capture.get(cv2.CAP_PROP_POS_MSEC)
                seconds = position / 1000 if position > 0 else (frame / fps if fps > 0 else None)
                yield frame, seconds, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frame += 1
        if frame == 0:
            raise ValueError(f"Video contains no readable frames: {source.name}")
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Image, recorded video, or directory of media")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file for operator review")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--every", type=int, default=1, help="Process every Nth video frame")
    parser.add_argument("--tile-size", type=int, default=0, help="Overlapping RGB tile side, 0 for whole frame")
    args = parser.parse_args()
    if not 0 < args.conf < 1 or args.every < 1 or (args.tile_size and args.tile_size < 128):
        parser.error("Use 0 < --conf < 1, --every >= 1, and --tile-size 0 or >= 128.")
    files = sorted(args.source.rglob("*")) if args.source.is_dir() else [args.source]
    sources = [p for p in files if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES | VIDEO_SUFFIXES]
    if not sources:
        parser.error("No supported images or recorded video found.")
    detector = PersonDetector(args.model, args.conf, args.tile_size)
    count, latencies, errors = 0, [], 0
    with args.output.open("x", encoding="utf-8") as output:
        for path in sources:
            source_name = path.relative_to(args.source).as_posix() if args.source.is_dir() else path.name
            try:
                for frame, timestamp, rgb in frames(path, args.every):
                    people, latency = detector.predict(rgb)
                    output.write(json.dumps({
                        "source": source_name, "frame_index": frame, "video_time_s": timestamp,
                        "width": rgb.shape[1], "height": rgb.shape[0], "detections": people,
                        "inference_ms": latency,
                    }, ensure_ascii=False) + "\n")
                    count += 1
                    latencies.append(latency)
            except (OSError, ValueError, cv2.error) as error:
                errors += 1
                output.write(json.dumps({"source": source_name, "error": str(error)}, ensure_ascii=False) + "\n")
    print(f"Frames: {count} | Sources with errors: {errors}")
    if latencies:
        print(f"Detector P50/P95: {np.percentile(latencies, 50):.1f}/{np.percentile(latencies, 95):.1f} ms")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
