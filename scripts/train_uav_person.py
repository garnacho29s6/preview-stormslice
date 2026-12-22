"""Fine-tune YOLO11 for UAV person detection and evaluate the exported ONNX."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import onnxruntime as ort
import torch
from ultralytics import YOLO, settings


def summary(metrics):
    return {
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }


def export_cpu(checkpoint, imgsz):
    return Path(YOLO(str(checkpoint)).export(format="onnx", imgsz=imgsz, opset=17, batch=1,
                                             dynamic=False, simplify=False, nms=False, device="cpu"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--baseline-weights", type=Path, help="Original model for comparison when resuming fine-tuning")
    parser.add_argument("--extra-test", type=Path, help="A second YOLO YAML with its own test split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr0", type=float, help="Use AdamW at this initial learning rate")
    parser.add_argument("--mosaic", type=float, default=1.0)
    args = parser.parse_args()
    baseline_weights = args.baseline_weights or args.weights
    if any(not path.is_file() for path in (args.data, args.weights, baseline_weights, args.extra_test) if path):
        parser.error("Provide existing dataset YAML files and trusted YOLO11 checkpoints.")
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32 or args.imgsz % 32:
        parser.error("Epochs and batch must be positive, and imgsz must be a positive multiple of 32.")
    if not 0 <= args.mosaic <= 1 or (args.lr0 is not None and not 0 < args.lr0 < 1):
        parser.error("Mosaic must be between 0 and 1, and the initial learning rate must be between 0 and 1.")
    out = args.output.resolve()
    if out.exists():
        parser.error("Choose a new output directory to preserve previous runs.")

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    settings.update({"sync": False})
    data = str(args.data.resolve())
    weights = str(args.weights.resolve())
    model = YOLO(weights)
    optimizer = {"optimizer": "AdamW", "lr0": args.lr0} if args.lr0 is not None else {}
    model.train(data=data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
                device=args.device, workers=0, seed=42, project=str(out.parent), name=out.name,
                plots=False, patience=args.epochs, close_mosaic=2, mosaic=args.mosaic, save_period=1, **optimizer)
    exported = export_cpu(out / "weights" / "best.pt", args.imgsz)
    model_file = out / "stormslice_uav_person.onnx"
    shutil.copy2(exported, model_file)
    session = ort.InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
    input_shape = session.get_inputs()[0].shape
    shape = session.get_outputs()[0].shape
    if input_shape != [1, 3, args.imgsz, args.imgsz] or len(shape) != 3 or shape[:2] != [1, 5]:
        raise ValueError(f"Unexpected ONNX tensor shapes: {input_shape}, {shape}")

    baseline_checkpoint = out / "weights" / "initial.pt"
    shutil.copy2(baseline_weights, baseline_checkpoint)
    baseline_file = export_cpu(baseline_checkpoint, args.imgsz)
    common = dict(data=data, split="test", imgsz=args.imgsz, batch=1, device="cpu",
                  workers=0, classes=[0], rect=False, plots=False, project=str(out))
    baseline = YOLO(str(baseline_file), task="detect").val(**common, name="baseline-test")
    result = YOLO(str(model_file), task="detect").val(**common, name="onnx-test")
    report = {"initial_weights": args.weights.name, "epochs": args.epochs, "imgsz": args.imgsz,
              "baseline": summary(baseline), "fine_tuned_onnx": summary(result), "onnx_shape": shape}
    if args.extra_test:
        extra = {**common, "data": str(args.extra_test.resolve())}
        report["extra_test"] = {
            "baseline": summary(YOLO(str(baseline_file), task="detect").val(**extra, name="baseline-extra-test")),
            "fine_tuned_onnx": summary(YOLO(str(model_file), task="detect").val(**extra, name="onnx-extra-test")),
        }
    (out / "held-out.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
