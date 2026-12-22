"""Download & prepare verified open-source pretrained UAV/SAR models from Hugging Face.

Models included (open-source, AGPL-3.0, zero training required):
1. EdgeFirst/visdrone-yolo26-det (`visdrone_yolo26s_1344x768.onnx`, 38.5 MB):
   Pretrained native 1344x768 widescreen YOLO26s on VisDrone2019-DET (pedestrian, people, vehicles).
   Ultra-sharp on tiny overhead people (8-20 px) in a single pass!
2. dronefreak/seadronessee-yolov8s (`seadronessee_yolov8s_960.onnx`, ~44 MB):
   Pretrained YOLOv8s on SeaDronesSee Maritime Search & Rescue (swimmer/person in water, boat,
   jetski, life_saving_appliances, buoy).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PROJECT_ROOT = BASE_DIR.parent
TRAIN_VENV_PY = PROJECT_ROOT / "logs" / "uav-train" / "venv" / "Scripts" / "python.exe"

VISDRONE_URL = (
    "https://huggingface.co/EdgeFirst/visdrone-yolo26-det/resolve/main/"
    "1344x768/onnx/visdrone-yolo26s-det-fp32-1344x768.onnx"
)
SEADRONESSEE_PT_URL = (
    "https://huggingface.co/dronefreak/seadronessee-yolov8s/resolve/main/best.pt"
)


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"[SKIP] Already exists: {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"[DOWN] {dest.name} <- {url}")
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl:
        subprocess.run([curl, "-fL", "--retry", "2", "-o", str(dest), url], check=True)
    else:
        urllib.request.urlretrieve(url, dest)
    print(f"[ OK ] Saved {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")


def ensure_models() -> dict[str, Path]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    visdrone_onnx = MODELS_DIR / "visdrone_yolo26s_1344x768.onnx"
    download_file(VISDRONE_URL, visdrone_onnx)

    sds_onnx = MODELS_DIR / "seadronessee_yolov8s_960.onnx"
    if not (sds_onnx.is_file() and sds_onnx.stat().st_size > 1_000_000):
        sds_pt = MODELS_DIR / "seadronessee_yolov8s.pt"
        download_file(SEADRONESSEE_PT_URL, sds_pt)
        py_bin = str(TRAIN_VENV_PY) if TRAIN_VENV_PY.is_file() else sys.executable
        export_code = (
            "from ultralytics import YOLO; import json, shutil; "
            f"m = YOLO(r'{sds_pt}'); "
            f"open(r'{MODELS_DIR / 'seadronessee_classes.json'}', 'w', encoding='utf-8').write(json.dumps(m.names, indent=2)); "
            "out = m.export(format='onnx', imgsz=960, opset=17, simplify=False); "
            f"shutil.move(out, r'{sds_onnx}')"
        )
        print("[EXPORT] Converting SeaDronesSee YOLOv8s (.pt -> 960px .onnx)...")
        subprocess.run([py_bin, "-c", export_code], check=True)
        sds_pt.unlink(missing_ok=True)
        print(f"[ OK ] Exported {sds_onnx.name} ({sds_onnx.stat().st_size / 1e6:.2f} MB)")

    return {"visdrone_yolo26s": visdrone_onnx, "seadronessee_yolov8s": sds_onnx}


if __name__ == "__main__":
    ensure_models()
    print("ALL PRETRAINED OPEN-SOURCE MODELS READY.")
