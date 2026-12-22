"""Generate a syntactically validated Google Colab Pro Jupyter Notebook for StormSlice-5G YOLO11 SAR."""
from __future__ import annotations

import ast
import json
from pathlib import Path

OUT_NB = Path(__file__).resolve().parent / "StormSlice5G_ColabPro_YOLO11_SAR.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str) -> dict:
    # Strip Colab shell/magic lines before AST syntax verification
    py_only = "\n".join(
        line if not line.lstrip().startswith(("!", "%")) else "pass"
        for line in code.strip().splitlines()
    )
    ast.parse(py_only)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


CELLS = [
    md_cell(
        """# StormSlice-5G — Huấn Luyện Mô Hình AI Cứu Hộ Bão Lũ Từ UAV (`YOLO11-SAR`) trên Google Colab Pro

**Dành cho cuộc thi REV WIC 2026 — Đề tài StormSlice-5G**

### Điểm nổi bật của Notebook này:
1. **100% Dữ liệu UAV thật, công khai, KHÔNG cần API key / đăng nhập Kaggle hay Roboflow:**
   - **[AFO](https://huggingface.co/datasets/jgasienica/afo-dataset):** 3.641 ảnh UAV trên mặt nước, CC BY-NC-SA 3.0.
   - **[VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset):** ảnh UAV góc nhìn trên cao có nhãn người và phương tiện.
2. **Hợp nhất thành 3 lớp chuẩn cứu hộ bão lũ Việt Nam (`stormslice_sar.yaml`):**
   - `0: person` *(Người)*
   - `1: boat` *(Xuồng / thuyền / kayak)*
   - `2: vehicle` *(Phương tiện đường bộ)*
3. **Tối ưu riêng cho Google Colab Pro (`A100` / `L4` / `T4`):**
   - Cấu hình `batch` và kích thước ảnh theo VRAM, với ảnh mưa tổng hợp chỉ thêm vào tập train.
   - Xuất ONNX FP32, chỉ số val/test và đóng gói để nạp vào StormSlice5G. Gói chỉ kèm INT8 nếu ONNX Runtime chạy thử thành công.

> **Hướng dẫn chạy:** Chọn GPU trong `Runtime → Change runtime type`, rồi chọn `Run all`. Thời gian phụ thuộc GPU và tốc độ tải dữ liệu."""
    ),
    code_cell(
        """# Cell 1: Kiểm tra GPU Colab Pro & cài đặt thư viện chuẩn
!nvidia-smi
!pip -q install "ultralytics==8.4.227" huggingface_hub "onnx>=1.20,<2" "onnxruntime>=1.20,<2"

import os, torch
assert torch.cuda.is_available(), "Chưa bật GPU! Hãy chọn Runtime -> Change runtime type -> A100 / L4 GPU."
GPU_NAME = torch.cuda.get_device_name(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU sẵn sàng: {GPU_NAME} ({VRAM_GB:.1f} GB VRAM)")

# Cấu hình huấn luyện thông minh theo GPU Colab Pro
CONFIG = {
    "base_model": "yolo11n.pt",     # Đổi sang "yolo11s.pt" nếu muốn mAP cao hơn nữa (A100/L4 chạy rất nhanh!)
    "imgsz": 960 if VRAM_GB >= 20 else 640,  # 960px bắt người nhỏ từ UAV vượt trội hơn 640px
    "epochs": 45 if VRAM_GB >= 20 else 30,
    "batch": 32 if VRAM_GB >= 35 else (16 if VRAM_GB >= 20 else 12),
    "visdrone_train_limit": 3000,   # Đặt None để train full toàn bộ 6.471 ảnh VisDrone + 3.647 ảnh AFO (~10.100 ảnh!)
    "visdrone_val_limit": 500,
    "save_to_gdrive": False,        # Đổi thành True nếu muốn tự động lưu dự phòng lên Google Drive
}
print("Cấu hình đã chọn:", CONFIG)"""
    ),
    code_cell(
        """# Cell 2: Tùy chọn gắn Google Drive để lưu kết quả dự phòng (nếu save_to_gdrive=True)
if CONFIG["save_to_gdrive"]:
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs("/content/drive/MyDrive/StormSlice5G_Models", exist_ok=True)
    print("Đã gắn Google Drive: /content/drive/MyDrive/StormSlice5G_Models")
else:
    print("Bỏ qua Google Drive — gói kết quả sẽ tải trực tiếp về máy ở Cell cuối.")"""
    ),
    code_cell(
        """# Cell 3: Tải 2 bộ dữ liệu UAV công khai (AFO Water-SAR + VisDrone-DET) không cần API key
from pathlib import Path
from huggingface_hub import snapshot_download
import urllib.request, zipfile

WORK = Path("/content/stormslice_data")
AFO_DIR = WORK / "raw_afo"
VIS_DIR = WORK / "raw_visdrone"
WORK.mkdir(parents=True, exist_ok=True)

print("[1/2] Đang tải AFO (Aerial Dataset of Floating Objects) từ Hugging Face...")
snapshot_download(
    repo_id="jgasienica/afo-dataset",
    repo_type="dataset",
    local_dir=str(AFO_DIR),
    allow_patterns=["PART_1/PART_1/images/*", "PART_2/PART_2/images/*", "PART_3/PART_3/images/*",
                    "PART_1/PART_1/6categories/*", "PART_1/PART_1/train.txt",
                    "PART_1/PART_1/validation.txt", "PART_1/PART_1/test.txt"],
)
print("Đã tải xong AFO!")

print("[2/2] Đang tải VisDrone2019-DET (train & val) từ kho chính thức Ultralytics...")
VIS_DIR.mkdir(parents=True, exist_ok=True)
for split, url in [
    ("VisDrone2019-DET-train.zip", "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip"),
    ("VisDrone2019-DET-val.zip", "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip"),
    ("VisDrone2019-DET-test-dev.zip", "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip"),
]:
    zpath = VIS_DIR / split
    if not zpath.exists():
        print("  Tải", split, "...")
        urllib.request.urlretrieve(url, zpath)
        print(f"  Đã tải {split}: {zpath.stat().st_size / 1e6:.1f} MB")
    out_folder = VIS_DIR / split.replace(".zip", "")
    if not out_folder.exists():
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(VIS_DIR)
print("Đã tải & giải nén xong VisDrone2019-DET!")"""
    ),
    code_cell(
        """# Cell 4: Hợp nhất & chuẩn hóa nhãn sang chuẩn StormSlice-5G 3 lớp + Tăng cường ảnh mưa bão (Storm Rain)
import random, shutil, tempfile, cv2, numpy as np
from PIL import Image

OUT = Path(tempfile.mkdtemp(prefix="dataset_stormslice_sar-", dir=WORK))
for sp in ("train", "val", "test"):
    (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)

stats = {f"{source}_{split}": 0 for source in ("afo", "vis") for split in ("train", "val", "test")}
stats.update(storm_aug=0, boxes={0: 0, 1: 0, 2: 0})

# --- 4A. Chuyển đổi AFO (6categories: 0=human, 1=sup-board, 2=boat, 3=buoy, 4=sailboat, 5=kayak) ---
AFO_MAP = {0: 0, 2: 1, 4: 1, 5: 1}
afo_img_index = {}
for p in AFO_DIR.rglob("*"):
    if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
        afo_img_index[p.name] = p
afo_lbl_dir = AFO_DIR / "PART_1" / "PART_1" / "6categories"

def load_split_set(txt_path: Path) -> set[str]:
    return {Path(name).name for name in txt_path.read_text().split()}

split_dir = AFO_DIR / "PART_1" / "PART_1"
afo_splits = {}
for split, filename in (("train", "train.txt"), ("val", "validation.txt"), ("test", "test.txt")):
    for name in load_split_set(split_dir / filename):
        if name in afo_splits or name not in afo_img_index:
            raise ValueError(f"Ảnh AFO bị thiếu hoặc trùng tập: {name}")
        afo_splits[name] = split

for img_name, img_path in sorted(afo_img_index.items()):
    if img_name not in afo_splits:
        continue
    lbl_path = afo_lbl_dir / f"{img_path.stem}.txt"
    if not lbl_path.is_file():
        raise FileNotFoundError(lbl_path)
    mapped_lines = []
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        if cid in AFO_MAP:
            nc = AFO_MAP[cid]
            xc, yc, wn, hn = (float(v) for v in parts[1:5])
            xc = max(0.0, min(1.0, xc))
            yc = max(0.0, min(1.0, yc))
            wn = max(0.001, min(1.0, wn))
            hn = max(0.001, min(1.0, hn))
            mapped_lines.append(f"{nc} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            stats["boxes"][nc] += 1
    split = afo_splits[img_name]
    dst_stem = f"afo_{img_path.stem}"
    shutil.copy2(img_path, OUT / "images" / split / f"{dst_stem}.jpg")
    (OUT / "labels" / split / f"{dst_stem}.txt").write_text("\\n".join(mapped_lines))
    stats[f"afo_{split}"] += 1

# --- 4B. Chuyển đổi VisDrone-DET: người và phương tiện đường bộ ---
VIS_MAP = {1: 0, 2: 0, 4: 2, 5: 2, 6: 2, 9: 2}
rng = random.Random(2026)

def convert_visdrone_split(src_dir: Path, split: str, limit: int | None):
    img_dir = src_dir / "images"
    ann_dir = src_dir / "annotations"
    imgs = sorted(img_dir.glob("*.jpg"))
    rng.shuffle(imgs)
    if limit is not None:
        imgs = imgs[:limit]
    for img_p in imgs:
        ann_p = ann_dir / f"{img_p.stem}.txt"
        if not ann_p.is_file():
            continue
        with Image.open(img_p) as im:
            iw, ih = im.size
        lines = []
        for raw in ann_p.read_text().splitlines():
            cols = raw.strip().split(",")
            if len(cols) < 6:
                continue
            bx, by, bw, bh, score, cat = map(int, cols[:6])
            if score == 0 or cat not in VIS_MAP or bw <= 2 or bh <= 2:
                continue
            nc = VIS_MAP[cat]
            x1, y1, x2, y2 = max(0, bx), max(0, by), min(iw, bx+bw), min(ih, by+bh)
            if x2 <= x1 or y2 <= y1:
                continue
            xc, yc = (x1+x2)/(2*iw), (y1+y2)/(2*ih)
            wn, hn = (x2-x1)/iw, (y2-y1)/ih
            lines.append(f"{nc} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            stats["boxes"][nc] += 1
        dst_stem = f"vis_{img_p.stem}"
        shutil.copy2(img_p, OUT / "images" / split / f"{dst_stem}.jpg")
        (OUT / "labels" / split / f"{dst_stem}.txt").write_text("\\n".join(lines))
        stats[f"vis_{split}"] += 1

convert_visdrone_split(VIS_DIR / "VisDrone2019-DET-train", "train", CONFIG["visdrone_train_limit"])
convert_visdrone_split(VIS_DIR / "VisDrone2019-DET-val", "val", CONFIG["visdrone_val_limit"])
convert_visdrone_split(VIS_DIR / "VisDrone2019-DET-test-dev", "test", None)

# --- 4C. Tăng cường vật lý ảnh Mưa Bão & Ánh sáng u ám trên 400 ảnh AFO train ---
def add_tropical_storm_rain(bgr: np.ndarray, seed: int) -> np.ndarray:
    local_rng = np.random.default_rng(seed)
    h, w = bgr.shape[:2]
    # Làm tối bầu trời overcast + giảm tương phản sương mù mưa bão
    storm = np.clip(bgr.astype(np.float32) * 0.78 + 18.0, 0, 255).astype(np.uint8)
    rain_layer = np.zeros_like(storm)
    for _ in range(550):
        x = int(local_rng.integers(0, w))
        y = int(local_rng.integers(0, h))
        length = int(local_rng.integers(12, 26))
        cv2.line(rain_layer, (x, y), (x - 4, y + length), (210, 220, 230), 1)
    rain_layer = cv2.GaussianBlur(rain_layer, (3, 3), 0)
    return cv2.addWeighted(storm, 0.88, rain_layer, 0.35, 0)

afo_train_imgs = sorted((OUT / "images" / "train").glob("afo_*.jpg"))[:400]
for idx, p in enumerate(afo_train_imgs):
    bgr = cv2.imread(str(p))
    if bgr is None:
        continue
    aug = add_tropical_storm_rain(bgr, seed=2026 + idx)
    dst_stem = f"storm_{p.stem}"
    cv2.imwrite(str(OUT / "images" / "train" / f"{dst_stem}.jpg"), aug, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    shutil.copy2(OUT / "labels" / "train" / f"{p.stem}.txt", OUT / "labels" / "train" / f"{dst_stem}.txt")
    stats["storm_aug"] += 1

YAML_PATH = OUT / "stormslice_sar.yaml"
YAML_PATH.write_text(
    f\"\"\"path: {OUT}
train: images/train
val: images/val
test: images/test
names:
  0: person
  1: boat
  2: vehicle
\"\"\"
)
total_train = stats["afo_train"] + stats["vis_train"] + stats["storm_aug"]
total_val = stats["afo_val"] + stats["vis_val"]
print(f"HỢP NHẤT HOÀN TẤT: Train = {total_train} ảnh | Val = {total_val} ảnh")
print("Chi tiết:", stats)
assert total_train >= 1000 and total_val >= 200 and stats["vis_test"] and stats["afo_test"], f"Thiếu dữ liệu: {stats}" """
    ),
    code_cell(
        """# Cell 5: Huấn luyện YOLO11-SAR trên GPU Colab Pro (A100 / L4 / T4) — tự tiếp tục checkpoint nếu đã có
from ultralytics import YOLO

run_dir = Path("/content/stormslice_runs/yolo11_sar_v1")
last_pt = run_dir / "weights" / "last.pt"
if last_pt.is_file():
    print(f"Phát hiện checkpoint có sẵn tại {last_pt} -> tiếp tục huấn luyện (resume=True)")
    model = YOLO(str(last_pt))
    train_results = model.train(resume=True, device=0)
else:
    model = YOLO(CONFIG["base_model"])
    train_results = model.train(
        data=str(YAML_PATH),
        epochs=CONFIG["epochs"],
        imgsz=CONFIG["imgsz"],
        batch=CONFIG["batch"],
        device=0,
        workers=8,
        amp=True,
        cos_lr=True,
        patience=12,
        # Tăng cường dữ liệu phù hợp góc nhìn UAV bão lũ
        hsv_h=0.02,
        hsv_s=0.65,
        hsv_v=0.45,
        degrees=15.0,
        scale=0.55,
        mosaic=1.0,
        mixup=0.12,
        close_mosaic=8,
        project="/content/stormslice_runs",
        name="yolo11_sar_v1",
        exist_ok=True,
    )"""
    ),
    code_cell(
        """# Cell 6: Đánh giá chi tiết trên tập Validation (mAP@50, mAP@50-95, Precision, Recall theo từng lớp)
import json, time
best_pt = Path("/content/stormslice_runs/yolo11_sar_v1/weights/best.pt")
best_model = YOLO(str(best_pt))
val_metrics = best_model.val(data=str(YAML_PATH), split="val", imgsz=CONFIG["imgsz"], device=0)
test_metrics = best_model.val(data=str(YAML_PATH), split="test", imgsz=CONFIG["imgsz"], device=0)

class_names = {0: "person", 1: "boat", 2: "vehicle"}
per_class = {}
for idx, class_id in enumerate(val_metrics.box.ap_class_index):
    per_class[class_names[int(class_id)]] = {
        "mAP50": round(float(val_metrics.box.ap50[idx]), 4),
        "mAP50_95": round(float(val_metrics.box.ap[idx]), 4),
    }

test_per_class = {}
for idx, class_id in enumerate(test_metrics.box.ap_class_index):
    test_per_class[class_names[int(class_id)]] = {
        "mAP50": round(float(test_metrics.box.ap50[idx]), 4),
        "mAP50_95": round(float(test_metrics.box.ap[idx]), 4),
        "precision": round(float(test_metrics.box.p[idx]), 4),
        "recall": round(float(test_metrics.box.r[idx]), 4),
    }

summary = {
    "modelName": f"StormSlice-SAR-{CONFIG['base_model'].replace('.pt', '')}",
    "baseWeights": CONFIG["base_model"],
    "gpuUsed": GPU_NAME,
    "imgsz": CONFIG["imgsz"],
    "epochs": CONFIG["epochs"],
    "datasetSources": [
        "AFO (Aerial Dataset of Floating Objects - jgasienica/afo-dataset)",
        "VisDrone2019-DET (Ultralytics Official)",
        f"Tropical Storm Rain Synthetic Augmentation ({stats['storm_aug']} frames)",
    ],
    "trainImages": total_train,
    "valImages": total_val,
    "testImages": stats["afo_test"] + stats["vis_test"],
    "totalBoundingBoxes": stats["boxes"],
    "metrics": {
        "mAP50": round(float(val_metrics.box.map50), 4),
        "mAP50_95": round(float(val_metrics.box.map), 4),
        "precision": round(float(val_metrics.box.mp), 4),
        "recall": round(float(val_metrics.box.mr), 4),
    },
    "perClass": per_class,
    "testMetrics": {
        "mAP50": round(float(test_metrics.box.map50), 4),
        "mAP50_95": round(float(test_metrics.box.map), 4),
        "precision": round(float(test_metrics.box.mp), 4),
        "recall": round(float(test_metrics.box.mr), 4),
        "perClass": test_per_class,
    },
    "classes": class_names,
    "trainedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
print(json.dumps(summary, ensure_ascii=False, indent=2))"""
    ),
    code_cell(
        """# Cell 7: Xuất sang ONNX (FP32 + INT8 Quantized cho Edge UAV) & đóng gói ZIP tải về máy
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort

EXPORT_DIR = Path(tempfile.mkdtemp(prefix="stormslice_export-", dir="/content"))

# 1. Xuất ONNX chuẩn opset 17 tương thích 100% với StormSlice-5G local (ONNX Runtime 1.32)
onnx_path = Path(best_model.export(format="onnx", imgsz=CONFIG["imgsz"], opset=17, batch=1,
                                  simplify=False, dynamic=False, nms=False, device="cpu"))
fp32_dst = EXPORT_DIR / "stormslice_sar_yolo11.onnx"
shutil.copy2(onnx_path, fp32_dst)
shutil.copy2(best_pt, EXPORT_DIR / "stormslice_sar_best.pt")

# 2. Lượng tử hóa Dynamic INT8 phục vụ Edge UAV tiết kiệm tài nguyên
int8_dst = EXPORT_DIR / "stormslice_sar_yolo11_int8.onnx"
dummy = np.zeros((1, 3, CONFIG["imgsz"], CONFIG["imgsz"]), dtype=np.float32)
try:
    quantize_dynamic(str(fp32_dst), str(int8_dst), weight_type=QuantType.QUInt8)
    quantized = ort.InferenceSession(str(int8_dst), providers=["CPUExecutionProvider"])
    output = quantized.run(None, {quantized.get_inputs()[0].name: dummy})[0]
    if output.shape[:2] != (1, 7) or not np.isfinite(output).all():
        raise ValueError("ONNX INT8 có đầu ra không hợp lệ")
    print(f"FP32: {fp32_dst.stat().st_size/1e6:.2f} MB -> INT8: {int8_dst.stat().st_size/1e6:.2f} MB")
except Exception as exc:
    int8_dst.unlink(missing_ok=True)
    print("Bỏ qua INT8 quantize (vẫn có bản FP32 chuẩn):", exc)

# 3. Kiểm thử nhanh ONNX Runtime trên CPU để đo tốc độ suy luận thật
sess = ort.InferenceSession(str(fp32_dst), providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
fp32_output = sess.run(None, {inp_name: dummy})[0]
assert fp32_output.shape[:2] == (1, 7) and np.isfinite(fp32_output).all()
t0 = time.perf_counter()
for _ in range(5):
    _ = sess.run(None, {inp_name: dummy})
cpu_ms = round(((time.perf_counter() - t0) / 5.0) * 1000.0, 1)
summary["onnxFp32SizeMb"] = round(fp32_dst.stat().st_size / 1e6, 2)
summary["onnxCpuLatencyMs"] = cpu_ms
if int8_dst.exists():
    summary["onnxInt8SizeMb"] = round(int8_dst.stat().st_size / 1e6, 2)

(EXPORT_DIR / "stormslice_sar_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

# Sao chép các biểu đồ khoa học (Confusion Matrix, PR Curve, Training Curves) cho báo cáo WIC-02 / WIC-03
run_dir = Path("/content/stormslice_runs/yolo11_sar_v1")
for fig_name in ("results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "PR_curve.png", "val_batch0_pred.jpg"):
    fp = run_dir / fig_name
    if fp.is_file():
        shutil.copy2(fp, EXPORT_DIR / fig_name)

zip_out = Path("/content/StormSlice5G_Trained_Model_Pack.zip")
shutil.make_archive(str(zip_out.with_suffix("")), "zip", str(EXPORT_DIR))
print(f"HOÀN TẤT ĐÓNG GÓI: {zip_out} ({zip_out.stat().st_size/1e6:.2f} MB)")

if CONFIG["save_to_gdrive"]:
    shutil.copy2(zip_out, "/content/drive/MyDrive/StormSlice5G_Models/StormSlice5G_Trained_Model_Pack.zip")
    print("Đã sao lưu lên Google Drive!")

from google.colab import files
files.download(str(zip_out))"""
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "A100"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
    },
    "cells": CELLS,
}

for index, cell in enumerate(CELLS):
    cell["id"] = f"sar-{index:02d}"

OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Generated validated Colab Pro notebook: {OUT_NB} ({OUT_NB.stat().st_size} bytes, {len(CELLS)} cells)")
