"""Import a trained Colab Pro YOLO11-SAR ZIP pack into StormSlice-5G and run local verification.

Usage:
    python scripts/import_trained_model.py [path/to/StormSlice5G_Trained_Model_Pack.zip]

If no path is passed, searches ~/Downloads and training/ for the newest
`StormSlice5G_Trained_Model_Pack*.zip`.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.edge_vision_codec import (
    CUSTOM_SAR_INT8_ONNX_PATH,
    CUSTOM_SAR_METRICS_PATH,
    CUSTOM_SAR_ONNX_PATH,
    MODELS_DIR,
    open_yolo_session,
    process_edge_vision_pipeline,
    reload_yolo_session,
)

FIG_OUT_DIR = ROOT / "submission" / "figures" / "training"
MODEL_TARGETS = {
    "stormslice_sar_yolo11.onnx": CUSTOM_SAR_ONNX_PATH,
    "stormslice_sar_yolo11_int8.onnx": CUSTOM_SAR_INT8_ONNX_PATH,
    "stormslice_sar_best.pt": MODELS_DIR / "stormslice_sar_best.pt",
    "stormslice_sar_metrics.json": CUSTOM_SAR_METRICS_PATH,
}
FIGURE_NAMES = {"results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "PR_curve.png", "val_batch0_pred.jpg"}


def find_default_zip() -> Path | None:
    candidates: list[Path] = []
    for folder in (Path.home() / "Downloads", ROOT / "training", ROOT):
        if folder.is_dir():
            candidates.extend(folder.glob("StormSlice5G_Trained_Model_Pack*.zip"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def import_pack(zip_path: Path) -> dict:
    if not zip_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy gói ZIP: {zip_path}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    extracted_models: list[str] = []
    extracted_figures: list[str] = []
    with tempfile.TemporaryDirectory(dir=MODELS_DIR) as temporary, zipfile.ZipFile(zip_path) as zf:
        staging = Path(temporary)
        entries = {}
        for member in zf.infolist():
            base = Path(member.filename).name
            if member.is_dir() or base not in MODEL_TARGETS.keys() | FIGURE_NAMES:
                continue
            if base in entries or member.file_size > 200 * 1024 * 1024:
                raise ValueError(f"Tệp bị trùng hoặc vượt 200 MB trong gói ZIP: {base}")
            entries[base] = member
            with zf.open(member) as src, (staging / base).open("wb") as stream:
                shutil.copyfileobj(src, stream)

        weights = [p for p in (CUSTOM_SAR_ONNX_PATH, CUSTOM_SAR_INT8_ONNX_PATH) if p.name in entries]
        if not weights:
            raise ValueError("Gói ZIP phải chứa mô hình ONNX SAR đã xuất.")
        if weights == [CUSTOM_SAR_INT8_ONNX_PATH] and CUSTOM_SAR_ONNX_PATH.is_file():
            raise ValueError("Gói cần có FP32 vì một mô hình FP32 đang được ưu tiên.")
        for destination in weights:
            open_yolo_session(staging / destination.name, custom=True, probe=True)

        metrics = staging / CUSTOM_SAR_METRICS_PATH.name
        if not metrics.exists():
            metrics.write_text("{}\n", encoding="utf-8")
        if not isinstance(json.loads(metrics.read_text(encoding="utf-8")), dict):
            raise ValueError("Tệp chỉ số của mô hình phải là một JSON object.")

        FIG_OUT_DIR.mkdir(parents=True, exist_ok=True)
        for name in sorted(FIGURE_NAMES & entries.keys()):
            shutil.copy2(staging / name, FIG_OUT_DIR / name)
            extracted_figures.append(name)
        updates = [(name, path) for name, path in reversed(MODEL_TARGETS.items())
                   if name in entries or path == CUSTOM_SAR_METRICS_PATH]
        backups = staging / "previous"
        backups.mkdir()
        for name, destination in updates:
            if destination.is_file():
                shutil.copy2(destination, backups / name)
        installed = []
        try:
            for name, destination in updates:
                (staging / name).replace(destination)
                installed.append((name, destination))
                extracted_models.append(f"{name} ({destination.stat().st_size / 1e6:.2f} MB)")
        except OSError:
            for name, destination in reversed(installed):
                backup = backups / name
                if backup.is_file():
                    backup.replace(destination)
                else:
                    destination.unlink(missing_ok=True)
            raise

    model_info = reload_yolo_session()
    vision = process_edge_vision_pipeline(
        operating_mode="SEMANTIC_700MHZ",
        packet_loss_pct=0.4,
        privacy_mask_enabled=True,
    )

    # Best-effort hot-reload on local running FastAPI server
    server_reloaded = False
    try:
        req = urllib.request.Request("http://127.0.0.1:8765/api/model/reload", method="POST")
        with urllib.request.urlopen(req, timeout=3) as resp:
            server_reloaded = resp.status == 200
    except Exception:
        pass

    return {
        "zipSource": str(zip_path),
        "extractedModels": extracted_models,
        "extractedFigures": extracted_figures,
        "activeModel": model_info,
        "localVerification": {
            "yoloInferenceMs": vision["yoloInferenceMs"],
            "yoloRawDetections": vision["yoloRawDetections"],
            "targetsDetected": len(vision["targets"]),
            "semanticTotalKb": vision["semanticTotalKb"],
            "realBandwidthReductionPct": vision["realBandwidthReductionPct"],
        },
        "runningServerHotReloaded": server_reloaded,
    }


def main() -> None:
    if len(sys.argv) >= 2:
        zip_path = Path(sys.argv[1]).expanduser().resolve()
    else:
        found = find_default_zip()
        if found is None:
            print(
                "Cách dùng: python scripts/import_trained_model.py <đường_dẫn_StormSlice5G_Trained_Model_Pack.zip>\n"
                "(Hoặc đặt file ZIP trong thư mục Downloads / training/ rồi chạy lại lệnh không cần tham số.)"
            )
            sys.exit(1)
        zip_path = found

    report = import_pack(zip_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
