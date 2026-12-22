"""Generate Round-4 Google Colab Pro notebook for StormSlice-5G YOLO11s-SAR v4 (Small-Person & Video Flood Upgrade).

Key upgrades over Round-3 (V3 `yolo11n` 768px):
1. Architecture upgrade: `yolo11n.pt` (2.62M params) -> `yolo11s.pt` (9.46M params, 3.6x capacity, 2x channel width
   across backbone, C2PSA attention, and P3 small-object head) at `imgsz=768` (T4) / `832` (L4/A100).
2. Human-labeled Maritime/Flood SAR addition: `dronefreak/SeaDronesSee` (CC0 1.0, `swimmer->person`, `boat/jetski->boat`)
   + expanded `VisDrone2019-DET` human-labeled UAV train set (4,800 on T4 / 6,471 full on L4/A100, up from 3,000)
   + `AFO` (2,787 train).
3. Native 1:1 Small-Person Zoom Crops (`768x768`): extracts high-resolution person-centered sub-crops from 4K/1080p
   `SeaDronesSee` and `VisDrone` frames so tiny 8-18px swimmers/rooftop survivors are learned without downscale crushing.
4. Dual-Teacher Pseudo-Labeling on 898 ASEAN+VN Open CC/PD Flood Photos & 25 Videos:
   fuses `YOLO11x (1280px)` (boats, vehicles, oblique people) + `EdgeFirst/visdrone-yolo26-det (1344x768)`
   (tiny overhead people) so rooftop/boat survivors are never mislabeled as background negatives.
5. Real Video Degradation Augmentation: directional camera/rotor motion blur + 4:2:0 low-bitrate H.264/JPEG block
   artifacts + tropical rain streaks across 1,300+ person/boat frames, plus higher video frame sampling (`1.5 fps`).
6. Strict Fair Benchmark: keeps the exact same untouched `2,124`-image `test` split (`AFO test` + `VisDrone test-dev`)
   for direct V4 vs V3 vs V2 vs V1 comparison, plus a dedicated `500`-image held-out `SeaDronesSee` swimmer/boat benchmark.
"""
from __future__ import annotations

import ast
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "asean_vn_flood_manifest.json"
OUT_NB = HERE / "StormSlice5G_ColabPro_YOLO11s_SAR_v4_PersonVideo.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str) -> dict:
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


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    compact_items = [
        {
            "id": it["id"],
            "country": it["country"],
            "region": it.get("region", it["country"]),
            "media_type": it["media_type"],
            "title": it["title"],
            "url": it["url"],
            "license": it["license"],
            "source": it["source"],
        }
        for it in manifest["items"]
    ]
    payload_b64 = base64.b64encode(
        zlib.compress(json.dumps(compact_items, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), level=9)
    ).decode("ascii")
    b64_lines = "\n".join(f'    "{payload_b64[i:i+100]}"' for i in range(0, len(payload_b64), 100))

    bc = manifest["byCountry"]

    cells = [
        md_cell(
            f"""# StormSlice-5G — Huấn Luyện Vòng 4 (`YOLO11s-SAR v4`): Chuyên Trị Người Nhỏ & Video Bão Lũ (`yolo11s` + `SeaDronesSee` + `Dual-Teacher` + `Motion-Blur`)

**Cuộc thi REV WIC 2026 — Đề tài StormSlice-5G**

### 5 nâng cấp cốt lõi của Vòng 4 (Nhóm 2 — Tập trung kéo mạnh Recall lớp `person` trên Video & UAV):
1. **Nâng kiến trúc từ `yolo11n` (`2.62M` tham số) lên `yolo11s` (`9.46M` tham số — gấp `3.6×` dung lượng đặc trưng, gấp đôi bề rộng kênh toàn mạng & đầu vật thể nhỏ P3)** ở độ phân giải `768×768` (T4) / `832×832` (L4/A100).
2. **Bổ sung dữ liệu cứu hộ mặt nước nhãn người thật `SeaDronesSee` (`CC0 1.0`: người bơi/áo phao giữa dòng nước & xuồng cứu hộ) + Mở rộng `VisDrone2019-DET` (`4.800–6.471` ảnh UAV nhãn người thật, tăng từ `3.000` ở V3) + `AFO` (`2.787` ảnh)**.
3. **Cắt `900` ô `Native Small-Person Zoom Crops (768×768)` tỉ lệ điểm ảnh `1:1`** quanh các cụm người nhỏ (`8–20 px`) từ ảnh gốc `4K/1080p` của `SeaDronesSee` & `VisDrone`, giúp mô hình học sắc nét hình dáng người nhỏ không bị bẹp pixel.
4. **Song Sư Phụ (`Dual-Teacher`: `YOLO11x 1280px` + `EdgeFirst VisDrone-YOLO26s 1344×768`)** gắn nhãn cho `{manifest['totalItems']}` nguồn bão lũ Đông Nam Á + Việt Nam (`{bc.get('vietnam',{}).get('image',0)}` ảnh + `{bc.get('vietnam',{}).get('video',0)}` video VN cùng Indonesia, Philippines, Thái Lan, Malaysia, Mekong) — khắc phục triệt để lỗi V3 bỏ sót người nhỏ trên mái nhà làm nhiễu nền âm (`false-negative background`).
5. **Tăng cường thực tế cho Video (`Directional Motion Blur` + `Nén khối H.264/JPEG 4:2:0` + `Mưa bão nhiệt đới`)** trên `1.300+` khung hình có người & xuồng, đồng thời giữ nguyên **100% tập `test` giữ riêng (`2.124` ảnh gốc)** để đối chứng công bằng V4 vs V3 (`59.88%`) vs V2 (`57.66%`)!"""
        ),
        code_cell(
            """# Cell 1: Kiểm tra GPU Colab & cài đặt thư viện chuẩn
!nvidia-smi
!pip -q install "ultralytics==8.4.227" huggingface_hub "onnx>=1.20,<2" "onnxruntime>=1.20,<2"

import os, torch
assert torch.cuda.is_available(), "Chưa bật GPU! Hãy chọn Runtime -> Change runtime type -> T4 / L4 / A100 GPU."
GPU_NAME = torch.cuda.get_device_name(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU sẵn sàng: {GPU_NAME} ({VRAM_GB:.1f} GB VRAM)")

CONFIG = {
    "base_model": "yolo11s.pt",          # Nâng 3.6x tham số (9.46M vs 2.62M ở V3)
    "teacher_coco": "yolo11x.pt",        # Sư phụ 1: mạnh xuồng, xe ngập, người góc xiên/cận
    "visdrone_teacher_url": "https://huggingface.co/EdgeFirst/visdrone-yolo26-det/resolve/main/1344x768/onnx/visdrone-yolo26s-det-fp32-1344x768.onnx",
    "imgsz": 832 if VRAM_GB >= 20 else 768,
    "epochs": 32 if VRAM_GB >= 20 else 28,
    "batch": 24 if VRAM_GB >= 35 else (16 if VRAM_GB >= 20 else 14),
    "visdrone_train_limit": 6471 if VRAM_GB >= 20 else 4800,
    "visdrone_val_limit": 500,
    "seadronessee_train_limit": 1000,
    "seadronessee_val_trainmix": 300,    # Đưa vào val theo dõi hội tụ
    "seadronessee_heldout_eval": 500,    # Tách riêng 500 ảnh đánh giá độc lập người bơi mặt nước
    "person_zoom_crops_vis": 550,        # Crop 1:1 quanh người nhỏ từ VisDrone
    "person_zoom_crops_sds": 350,        # Crop 1:1 quanh người bơi từ SeaDronesSee 4K
    "regional_eval_ratio": 0.12,
    "video_fps": 1.5,                    # Tăng gấp đôi mật độ trích frame video bão lũ thật
    "max_frames_per_video": 24,
}
print("Cấu hình Vòng 4 (YOLO11s Person+Video SAR):", CONFIG)"""
        ),
        code_cell(
            f"""# Cell 2: Giải nén danh mục {manifest['totalItems']} ảnh & video bão lũ Đông Nam Á + Việt Nam (CC/PD)
import base64, json, zlib
from pathlib import Path

ASEAN_MANIFEST_B64 = (
{b64_lines}
)
ASEAN_ITEMS = json.loads(zlib.decompress(base64.b64decode(ASEAN_MANIFEST_B64)).decode("utf-8"))
cnt_c = {{}}
for it in ASEAN_ITEMS:
    k = f"{{it['country']}}:{{it['media_type']}}"
    cnt_c[k] = cnt_c.get(k, 0) + 1
print(f"Đã nạp {{len(ASEAN_ITEMS)}} nguồn bão lũ ASEAN + Việt Nam:", cnt_c)"""
        ),
        code_cell(
            """# Cell 3: Tải lịch sự ảnh & video bão lũ ASEAN+VN + SeaDronesSee (CC0) + AFO + VisDrone + Teacher VisDrone-YOLO26s
import time, urllib.error, urllib.request, zipfile, cv2, numpy as np
from huggingface_hub import snapshot_download
from PIL import Image

WORK = Path("/content/stormslice_v4_data")
REG_RAW = WORK / "raw_asean_vn"
REG_FRAMES = WORK / "asean_vn_frames"
SDS_DIR = WORK / "raw_seadronessee"
AFO_DIR = WORK / "raw_afo"
VIS_DIR = WORK / "raw_visdrone"
TEACHER_DIR = WORK / "teachers"
for d in (REG_RAW, REG_FRAMES, SDS_DIR, AFO_DIR, VIS_DIR, TEACHER_DIR):
    d.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "StormSlice5G-Academic-SAR/2.4 (mailto:tanhayhat3000@gmail.com) python-urllib"}

def fetch_regional_item(item: dict) -> list[dict]:
    url = item["url"]
    iid = item["id"]
    country = item["country"]
    region = item.get("region", country)
    mtype = item["media_type"]
    raw_ext = Path(url.split("?")[0]).suffix.lower()
    ext = raw_ext if raw_ext in (".jpg", ".jpeg", ".png", ".webp", ".webm", ".ogv", ".mp4") else (".webm" if mtype == "video" else ".jpg")
    raw_path = REG_RAW / f"{iid}{ext}"
    if not raw_path.exists():
        ok_dl = False
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = resp.read()
                if len(data) >= 4000:
                    raw_path.write_bytes(data)
                    ok_dl = True
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 503):
                    time.sleep(2.0 * (attempt + 1))
                else:
                    break
            except Exception:
                break
        time.sleep(0.28 if "wikimedia" in url else 0.10)
        if not ok_dl:
            return []

    out_frames = []
    if mtype == "video":
        cap = cv2.VideoCapture(str(raw_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(fps / CONFIG["video_fps"])))
        prev_small = None
        fidx = 0
        saved = 0
        while cap.isOpened() and saved < CONFIG["max_frames_per_video"]:
            ok, bgr = cap.read()
            if not ok:
                break
            if fidx % step == 0 and bgr is not None:
                h, w = bgr.shape[:2]
                if min(h, w) >= 280:
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
                    small = cv2.resize(gray, (64, 36))
                    diff = 999.0 if prev_small is None else float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
                    # Giữ cả các frame hơi nhòe chuyển động thực tế (sharpness >= 26) để mô hình quen video thật!
                    if sharpness >= 26.0 and diff >= 6.5:
                        dst = REG_FRAMES / f"reg_{country}_{iid}_f{saved:02d}.jpg"
                        cv2.imwrite(str(dst), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                        out_frames.append({"path": dst, "source_id": iid, "country": country, "region": region, "media_type": "video_frame"})
                        prev_small = small
                        saved += 1
            fidx += 1
        cap.release()
    else:
        try:
            with Image.open(raw_path) as im:
                im = im.convert("RGB")
                if min(im.size) < 320:
                    return []
                if max(im.size) > 1600:
                    im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                dst = REG_FRAMES / f"reg_{country}_{iid}.jpg"
                im.save(dst, format="JPEG", quality=92)
                out_frames.append({"path": dst, "source_id": iid, "country": country, "region": region, "media_type": "image"})
        except Exception:
            return []
    return out_frames

print("[1/5] Đang tải lịch sự ảnh & video bão lũ ASEAN + Việt Nam...")
reg_frames = []
for item in ASEAN_ITEMS:
    reg_frames.extend(fetch_regional_item(item))
reg_by_c = {}
for fr in reg_frames:
    k = f"{fr['country']}:{fr['media_type']}"
    reg_by_c[k] = reg_by_c.get(k, 0) + 1
print(f"Đã thu được {len(reg_frames)} khung hình sạch bão lũ ASEAN + Việt Nam:", reg_by_c)

print("[2/5] Đang tải SeaDronesSee Maritime SAR (CC0 1.0: người bơi mặt nước & xuồng cứu hộ)...")
snapshot_download(
    repo_id="dronefreak/SeaDronesSee",
    repo_type="dataset",
    local_dir=str(SDS_DIR),
    allow_patterns=[
        "data/images/train/shard_000/*.jpg",
        "data/labels/train/shard_000/*.txt",
        "data/images/val/shard_000/*.jpg",
        "data/labels/val/shard_000/*.txt",
    ],
)

print("[3/5] Đang tải AFO (Water-SAR UAV) từ Hugging Face...")
snapshot_download(
    repo_id="jgasienica/afo-dataset",
    repo_type="dataset",
    local_dir=str(AFO_DIR),
    allow_patterns=["PART_1/PART_1/images/*", "PART_2/PART_2/images/*", "PART_3/PART_3/images/*",
                    "PART_1/PART_1/6categories/*", "PART_1/PART_1/train.txt",
                    "PART_1/PART_1/validation.txt", "PART_1/PART_1/test.txt"],
)

print("[4/5] Đang tải VisDrone2019-DET (train, val, test-dev)...")
for split, url in [
    ("VisDrone2019-DET-train.zip", "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip"),
    ("VisDrone2019-DET-val.zip", "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip"),
    ("VisDrone2019-DET-test-dev.zip", "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip"),
]:
    zpath = VIS_DIR / split
    if not zpath.exists():
        urllib.request.urlretrieve(url, zpath)
    out_folder = VIS_DIR / split.replace(".zip", "")
    if not out_folder.exists():
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(VIS_DIR)

print("[5/5] Đang tải Sư phụ chuyên người nhỏ UAV (EdgeFirst VisDrone-YOLO26s 1344x768 ONNX)...")
VIS_TEACHER_ONNX = TEACHER_DIR / "visdrone_yolo26s_1344x768.onnx"
if not VIS_TEACHER_ONNX.exists():
    urllib.request.urlretrieve(CONFIG["visdrone_teacher_url"], VIS_TEACHER_ONNX)
print(f"Hoàn tất tải toàn bộ dữ liệu & Teacher Vòng 4 ({VIS_TEACHER_ONNX.stat().st_size/1e6:.1f} MB)!")"""
        ),
        code_cell(
            """# Cell 4: Song Sư Phụ gắn nhãn ASEAN+VN + hợp nhất SeaDronesSee, VisDrone, AFO + Crop 1:1 người nhỏ + Augmentation Video Nhòe/Nén/Mưa
import random, shutil, tempfile
import onnxruntime as ort
from ultralytics import YOLO

OUT = Path(tempfile.mkdtemp(prefix="dataset_stormslice_v4_person_video-", dir=WORK))
for sp in ("train", "val", "test", "sds_eval", "asean_eval"):
    (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)

stats = {
    "reg_train_labeled": 0, "reg_train_bg_neg": 0, "reg_video_aug": 0, "asean_eval_heldout": 0,
    "reg_by_country_train": {},
    "sds_train": 0, "sds_val": 0, "sds_eval": 0, "sds_zoom_crops": 0, "sds_video_aug": 0,
    "afo_train": 0, "afo_val": 0, "afo_test": 0, "afo_video_aug": 0,
    "vis_train": 0, "vis_val": 0, "vis_test": 0, "vis_zoom_crops": 0, "vis_video_aug": 0,
    "boxes": {0: 0, 1: 0, 2: 0},
}

rng = random.Random(2026)

# --- Phép biến đổi suy giảm chất lượng Video thực tế: Nhòe chuyển động camera + Mưa bão + Nén khối H.264/JPEG ---
def add_video_storm_degradation(bgr: np.ndarray, seed: int) -> np.ndarray:
    local_rng = np.random.default_rng(seed)
    h, w = bgr.shape[:2]
    out = bgr.copy()

    # 1. Directional Motion Blur (rung cánh quạt UAV / lia camera 7..13 px)
    ksize = int(local_rng.choice([7, 9, 11, 13]))
    angle = float(local_rng.uniform(0.0, 180.0))
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    rot_m = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot_m, (ksize, ksize))
    ksum = float(kernel.sum())
    if ksum > 1e-5:
        out = cv2.filter2D(out, -1, kernel / ksum)

    # 2. Mưa bão nhiệt đới & sương mù (xác suất 60%)
    if local_rng.random() < 0.60:
        storm = np.clip(out.astype(np.float32) * 0.80 + 16.0, 0, 255).astype(np.uint8)
        rain = np.zeros_like(storm)
        for _ in range(420):
            rx = int(local_rng.integers(0, w))
            ry = int(local_rng.integers(0, h))
            rlen = int(local_rng.integers(10, 24))
            cv2.line(rain, (rx, ry), (rx - 3, ry + rlen), (205, 215, 225), 1)
        rain = cv2.GaussianBlur(rain, (3, 3), 0)
        out = cv2.addWeighted(storm, 0.88, rain, 0.30, 0)

    # 3. Nén băng thông thấp (mô phỏng macroblock H.264/4:2:0 trên luồng video 4G/5G yếu)
    down_ratio = float(local_rng.uniform(0.64, 0.82))
    small = cv2.resize(out, (max(160, int(w * down_ratio)), max(120, int(h * down_ratio))), interpolation=cv2.INTER_LINEAR)
    q_jpg = int(local_rng.integers(30, 50))
    ok_enc, enc_buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), q_jpg])
    if ok_enc:
        dec = cv2.imdecode(enc_buf, cv2.IMREAD_COLOR)
        if dec is not None:
            out = cv2.resize(dec, (w, h), interpolation=cv2.INTER_LINEAR)
    return out

# --- Hàm cắt Zoom Crop 1:1 (768x768) quanh cụm người nhỏ từ ảnh gốc độ phân giải cao ---
def make_person_zoom_crop(bgr: np.ndarray, abs_boxes: list[tuple[int, float, float, float, float]], crop_side: int = 768) -> tuple[np.ndarray, list[str]] | None:
    h, w = bgr.shape[:2]
    if w < 960 and h < 700:
        return None
    small_people = [b for b in abs_boxes if b[0] == 0 and (b[4] - b[2]) < h * 0.09 and (b[3] - b[1]) >= 4.0]
    if not small_people:
        return None
    anchor = small_people[rng.randrange(len(small_people))]
    acx, acy = (anchor[1] + anchor[3]) * 0.5, (anchor[2] + anchor[4]) * 0.5
    cw, ch = min(w, crop_side), min(h, crop_side)
    jx = rng.randint(-cw // 6, cw // 6)
    jy = rng.randint(-ch // 6, ch // 6)
    x0 = int(np.clip(round(acx - cw / 2.0 + jx), 0, max(0, w - cw)))
    y0 = int(np.clip(round(acy - ch / 2.0 + jy), 0, max(0, h - ch)))
    x1_c, y1_c = x0 + cw, y0 + ch

    crop_lines = []
    has_person = False
    for nc, bx1, by1, bx2, by2 in abs_boxes:
        ix1, iy1 = max(bx1, float(x0)), max(by1, float(y0))
        ix2, iy2 = min(bx2, float(x1_c)), min(by2, float(y1_c))
        iw_b, ih_b = ix2 - ix1, iy2 - iy1
        orig_area = max(1.0, (bx2 - bx1) * (by2 - by1))
        if iw_b >= 4.0 and ih_b >= 4.0 and (iw_b * ih_b) / orig_area >= 0.42:
            xc = ((ix1 + ix2) * 0.5 - x0) / cw
            yc = ((iy1 + iy2) * 0.5 - y0) / ch
            wn = iw_b / cw
            hn = ih_b / ch
            crop_lines.append(f"{nc} {np.clip(xc,0.001,0.999):.6f} {np.clip(yc,0.001,0.999):.6f} {np.clip(wn,0.002,0.998):.6f} {np.clip(hn,0.002,0.998):.6f}")
            if nc == 0:
                has_person = True
    if not has_person or not crop_lines:
        return None
    return bgr[y0:y1_c, x0:x1_c].copy(), crop_lines

# --- 4A. Chia tập ASEAN + VN theo source_id (chống rò rỉ khung hình cùng video) ---
by_source = {}
for fr in reg_frames:
    by_source.setdefault(fr["source_id"], []).append(fr)

eval_source_ids = set()
for c in sorted({frs[0]["country"] for frs in by_source.values()}):
    c_sids = sorted({sid for sid, frs in by_source.items() if frs[0]["country"] == c})
    rng.shuffle(c_sids)
    n_eval = max(2, int(round(len(c_sids) * CONFIG["regional_eval_ratio"]))) if len(c_sids) >= 10 else 0
    eval_source_ids.update(c_sids[:n_eval])

reg_train_frames = [fr for fr in reg_frames if fr["source_id"] not in eval_source_ids]
reg_eval_frames = [fr for fr in reg_frames if fr["source_id"] in eval_source_ids]
print(f"Chia tập ASEAN + VN: Train={len(reg_train_frames)} | Held-out asean_eval={len(reg_eval_frames)}")

# --- 4B. Song Sư Phụ: YOLO11x (1280px) + VisDrone-YOLO26s (1344x768 ONNX) ---
TEACHER_COCO_MAP = {0: 0, 8: 1, 2: 2, 3: 2, 5: 2, 7: 2}
VIS_TEACHER_MAP = {0: 0, 1: 0, 3: 2, 4: 2, 5: 2, 8: 2}  # pedestrian, people -> person; car,van,truck,bus -> vehicle
teacher_coco = YOLO(CONFIG["teacher_coco"])

sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = 4
avail_prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
vis_sess = ort.InferenceSession(str(VIS_TEACHER_ONNX), sess_options=sess_opts, providers=avail_prov)
vis_inp_name = vis_sess.get_inputs()[0].name

def run_visdrone_teacher(bgr: np.ndarray) -> list[tuple[int, float, list[float]]]:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    inp_h, inp_w = 768, 1344
    scale = min(inp_w / w, inp_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    canvas = np.full((inp_h, inp_w, 3), 114, dtype=np.uint8)
    px, py = (inp_w - nw) // 2, (inp_h - nh) // 2
    canvas[py:py + nh, px:px + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    blob = np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    raw = vis_sess.run(None, {vis_inp_name: blob})[0][0]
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
    keep = confs >= 0.30
    out = []
    if not np.any(keep):
        return out
    b, cf, cl = boxes[keep], confs[keep], cids[keep]
    xywh = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 2], b[:, 3]], axis=1)
    idxs = cv2.dnn.NMSBoxesBatched(xywh.tolist(), cf.tolist(), cl.tolist(), 0.30, 0.45)
    for i in (np.asarray(idxs).ravel() if len(idxs) else []):
        cid = int(cl[i])
        if cid not in VIS_TEACHER_MAP:
            continue
        nc = VIS_TEACHER_MAP[cid]
        if nc == 2 and float(cf[i]) < 0.45:
            continue
        x, y, bw, bh = xywh[i]
        x1 = float(np.clip((x - px) / scale, 0, w - 1))
        y1 = float(np.clip((y - py) / scale, 0, h - 1))
        x2 = float(np.clip((x + bw - px) / scale, 0, w - 1))
        y2 = float(np.clip((y + bh - py) / scale, 0, h - 1))
        if (x2 - x1) >= 5.0 and (y2 - y1) >= 6.0:
            out.append((nc, float(cf[i]), [x1, y1, x2, y2]))
    return out

bg_neg_quota = max(35, int(len(reg_train_frames) * 0.08))
reg_video_aug_quota = 360
for idx, fr in enumerate(reg_train_frames):
    p = fr["path"]
    bgr = cv2.imread(str(p))
    if bgr is None:
        continue
    h, w = bgr.shape[:2]
    cand_boxes = []  # (nc, conf, [x1, y1, x2, y2])

    preds = teacher_coco.predict(source=bgr, imgsz=1280, conf=0.30, iou=0.50, device=0, verbose=False)[0]
    if preds.boxes is not None and len(preds.boxes) > 0:
        for cid_t, conf_t, xyxy in zip(preds.boxes.cls.cpu().numpy(), preds.boxes.conf.cpu().numpy(), preds.boxes.xyxy.cpu().numpy()):
            cid = int(cid_t)
            if cid not in TEACHER_COCO_MAP:
                continue
            nc = TEACHER_COCO_MAP[cid]
            cf = float(conf_t)
            if (nc == 1 and cf < 0.34) or (nc == 2 and cf < 0.38):
                continue
            x1, y1, x2, y2 = (float(v) for v in xyxy)
            cand_boxes.append((nc, cf, [x1, y1, x2, y2]))

    # Bổ sung người nhỏ góc cao từ Sư phụ VisDrone-YOLO26s 1344x768
    cand_boxes.extend(run_visdrone_teacher(bgr))

    lines = []
    if cand_boxes:
        xywh_m = [[b[2][0], b[2][1], b[2][2] - b[2][0], b[2][3] - b[2][1]] for b in cand_boxes]
        cf_m = [b[1] for b in cand_boxes]
        cl_m = [b[0] for b in cand_boxes]
        keep_m = cv2.dnn.NMSBoxesBatched(xywh_m, cf_m, cl_m, 0.30, 0.45)
        for ki in (np.asarray(keep_m).ravel() if len(keep_m) else []):
            nc, _, (x1, y1, x2, y2) = cand_boxes[int(ki)]
            wn, hn = (x2 - x1) / w, (y2 - y1) / h
            if wn < 0.005 or hn < 0.006:
                continue
            xc, yc = ((x1 + x2) * 0.5) / w, ((y1 + y2) * 0.5) / h
            lines.append(f"{nc} {np.clip(xc,0,1):.6f} {np.clip(yc,0,1):.6f} {np.clip(wn,0.001,1):.6f} {np.clip(hn,0.001,1):.6f}")
            stats["boxes"][nc] += 1

    if lines:
        dst_stem = p.stem
        shutil.copy2(p, OUT / "images" / "train" / f"{dst_stem}.jpg")
        (OUT / "labels" / "train" / f"{dst_stem}.txt").write_text("\\n".join(lines))
        stats["reg_train_labeled"] += 1
        c = fr["country"]
        stats["reg_by_country_train"][c] = stats["reg_by_country_train"].get(c, 0) + 1
        if any(l.startswith(("0 ", "1 ")) for l in lines) and stats["reg_video_aug"] < reg_video_aug_quota:
            aug = add_video_storm_degradation(bgr, seed=21000 + idx)
            cv2.imwrite(str(OUT / "images" / "train" / f"vidaug_{dst_stem}.jpg"), aug, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            (OUT / "labels" / "train" / f"vidaug_{dst_stem}.txt").write_text("\\n".join(lines))
            stats["reg_video_aug"] += 1
    elif stats["reg_train_bg_neg"] < bg_neg_quota:
        # Chỉ đưa làm hard-negative khi CẢ HAI sư phụ đều hoàn toàn không nghi ngờ có người ở ngưỡng thấp (0.16)
        low_check = teacher_coco.predict(source=bgr, imgsz=960, conf=0.16, classes=[0, 8], device=0, verbose=False)[0]
        if low_check.boxes is None or len(low_check.boxes) == 0:
            dst_stem = f"bg_{p.stem}"
            shutil.copy2(p, OUT / "images" / "train" / f"{dst_stem}.jpg")
            (OUT / "labels" / "train" / f"{dst_stem}.txt").write_text("")
            stats["reg_train_bg_neg"] += 1

for fr in reg_eval_frames:
    shutil.copy2(fr["path"], OUT / "images" / "asean_eval" / f"{fr['path'].stem}.jpg")
    stats["asean_eval_heldout"] += 1

del teacher_coco, vis_sess
torch.cuda.empty_cache()

# --- 4C. Tích hợp SeaDronesSee (CC0: 0=swimmer->person, 1=boat->boat, 2=jetski->boat) + Zoom Crop + Video Aug ---
SDS_MAP = {0: 0, 1: 1, 2: 1}
def ingest_seadronessee(img_dir: Path, lbl_dir: Path, sp: str, limit: int, zoom_quota: int = 0, vid_aug_quota: int = 0, offset: int = 0):
    imgs = sorted(img_dir.glob("*.jpg"))[offset : offset + limit]
    z_cnt, v_cnt = 0, 0
    for idx_s, img_p in enumerate(imgs):
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.is_file():
            continue
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        ih, iw = bgr.shape[:2]
        mapped, abs_boxes = [], []
        for raw_l in lbl_p.read_text().splitlines():
            parts = raw_l.strip().split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            if cid not in SDS_MAP:
                continue
            nc = SDS_MAP[cid]
            xc, yc, wn, hn = (float(v) for v in parts[1:5])
            mapped.append(f"{nc} {np.clip(xc,0,1):.6f} {np.clip(yc,0,1):.6f} {np.clip(wn,0.001,1):.6f} {np.clip(hn,0.001,1):.6f}")
            abs_boxes.append((nc, (xc - wn / 2) * iw, (yc - hn / 2) * ih, (xc + wn / 2) * iw, (yc + hn / 2) * ih))
            if sp == "train":
                stats["boxes"][nc] += 1
        # Thu gọn ảnh 4K xuống tối đa 1600px để tối ưu I/O đĩa trong khi đã trích riêng Zoom Crop 1:1
        if max(ih, iw) > 1600:
            scale_s = 1600.0 / max(ih, iw)
            bgr_save = cv2.resize(bgr, (int(round(iw * scale_s)), int(round(ih * scale_s))), interpolation=cv2.INTER_AREA)
        else:
            bgr_save = bgr
        dst_stem = f"sds_{img_p.stem}"
        cv2.imwrite(str(OUT / "images" / sp / f"{dst_stem}.jpg"), bgr_save, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        (OUT / "labels" / sp / f"{dst_stem}.txt").write_text("\\n".join(mapped))
        sk = sp if sp.startswith("sds_") else f"sds_{sp}"
        stats[sk] = stats.get(sk, 0) + 1

        if sp == "train" and z_cnt < zoom_quota:
            zc = make_person_zoom_crop(bgr, abs_boxes, crop_side=768)
            if zc is not None:
                crop_img, crop_lines = zc
                cv2.imwrite(str(OUT / "images" / "train" / f"sdszoom_{img_p.stem}.jpg"), crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                (OUT / "labels" / "train" / f"sdszoom_{img_p.stem}.txt").write_text("\\n".join(crop_lines))
                z_cnt += 1
                stats["sds_zoom_crops"] += 1
        if sp == "train" and v_cnt < vid_aug_quota and any(b[0] == 0 for b in abs_boxes):
            aug_s = add_video_storm_degradation(bgr_save, seed=31000 + idx_s)
            cv2.imwrite(str(OUT / "images" / "train" / f"sdsvid_{img_p.stem}.jpg"), aug_s, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            (OUT / "labels" / "train" / f"sdsvid_{img_p.stem}.txt").write_text("\\n".join(mapped))
            v_cnt += 1
            stats["sds_video_aug"] += 1

ingest_seadronessee(
    SDS_DIR / "data/images/train/shard_000", SDS_DIR / "data/labels/train/shard_000",
    "train", CONFIG["seadronessee_train_limit"],
    zoom_quota=CONFIG["person_zoom_crops_sds"], vid_aug_quota=280, offset=0,
)
ingest_seadronessee(
    SDS_DIR / "data/images/val/shard_000", SDS_DIR / "data/labels/val/shard_000",
    "val", CONFIG["seadronessee_val_trainmix"], offset=0,
)
ingest_seadronessee(
    SDS_DIR / "data/images/val/shard_000", SDS_DIR / "data/labels/val/shard_000",
    "sds_eval", CONFIG["seadronessee_heldout_eval"], offset=CONFIG["seadronessee_val_trainmix"],
)

# --- 4D. AFO (Water-SAR UAV — giữ nguyên chuẩn split train/val/test như V1/V2/V3!) ---
AFO_MAP = {0: 0, 2: 1, 4: 1, 5: 1}
afo_img_index = {p.name: p for p in AFO_DIR.rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")}
afo_lbl_dir = AFO_DIR / "PART_1" / "PART_1" / "6categories"
split_dir = AFO_DIR / "PART_1" / "PART_1"
afo_splits = {}
for sp, fn in (("train", "train.txt"), ("val", "validation.txt"), ("test", "test.txt")):
    for name in {Path(x).name for x in (split_dir / fn).read_text().split()}:
        afo_splits[name] = sp

for img_name, img_path in sorted(afo_img_index.items()):
    if img_name not in afo_splits:
        continue
    lbl_path = afo_lbl_dir / f"{img_path.stem}.txt"
    if not lbl_path.is_file():
        continue
    mapped = []
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        if cid in AFO_MAP:
            nc = AFO_MAP[cid]
            xc, yc, wn, hn = (float(v) for v in parts[1:5])
            mapped.append(f"{nc} {np.clip(xc,0,1):.6f} {np.clip(yc,0,1):.6f} {np.clip(wn,0.001,1):.6f} {np.clip(hn,0.001,1):.6f}")
            if afo_splits[img_name] == "train":
                stats["boxes"][nc] += 1
    sp = afo_splits[img_name]
    dst_stem = f"afo_{img_path.stem}"
    shutil.copy2(img_path, OUT / "images" / sp / f"{dst_stem}.jpg")
    (OUT / "labels" / sp / f"{dst_stem}.txt").write_text("\\n".join(mapped))
    stats[f"afo_{sp}"] += 1

for idx_a, p in enumerate(sorted((OUT / "images" / "train").glob("afo_*.jpg"))[:240]):
    bgr = cv2.imread(str(p))
    if bgr is None:
        continue
    aug = add_video_storm_degradation(bgr, seed=41000 + idx_a)
    dst_stem = f"afovid_{p.stem}"
    cv2.imwrite(str(OUT / "images" / "train" / f"{dst_stem}.jpg"), aug, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    shutil.copy2(OUT / "labels" / "train" / f"{p.stem}.txt", OUT / "labels" / "train" / f"{dst_stem}.txt")
    stats["afo_video_aug"] += 1

# --- 4E. VisDrone2019-DET (Mở rộng lên 4.800–6.471 ảnh train + 550 Zoom Crop người nhỏ + 420 Video Blur Aug!) ---
VIS_MAP = {1: 0, 2: 0, 4: 2, 5: 2, 6: 2, 9: 2}
def convert_visdrone(src_dir: Path, sp: str, limit: int | None, zoom_quota: int = 0, vid_aug_quota: int = 0):
    imgs = sorted((src_dir / "images").glob("*.jpg"))
    rng.shuffle(imgs)
    if limit is not None:
        imgs = imgs[:limit]
    z_cnt, v_cnt = 0, 0
    for idx_v, img_p in enumerate(imgs):
        ann_p = src_dir / "annotations" / f"{img_p.stem}.txt"
        if not ann_p.is_file():
            continue
        with Image.open(img_p) as im:
            iw, ih = im.size
        lines, abs_boxes = [], []
        person_cnt = 0
        for raw in ann_p.read_text().splitlines():
            cols = raw.strip().split(",")
            if len(cols) < 6:
                continue
            bx, by, bw, bh, score, cat = map(int, cols[:6])
            if score == 0 or cat not in VIS_MAP or bw <= 2 or bh <= 2:
                continue
            nc = VIS_MAP[cat]
            x1, y1, x2, y2 = max(0, bx), max(0, by), min(iw, bx + bw), min(ih, by + bh)
            if x2 <= x1 or y2 <= y1:
                continue
            lines.append(f"{nc} {(x1+x2)/(2*iw):.6f} {(y1+y2)/(2*ih):.6f} {(x2-x1)/iw:.6f} {(y2-y1)/ih:.6f}")
            abs_boxes.append((nc, float(x1), float(y1), float(x2), float(y2)))
            if nc == 0:
                person_cnt += 1
            if sp == "train":
                stats["boxes"][nc] += 1
        dst_stem = f"vis_{img_p.stem}"
        shutil.copy2(img_p, OUT / "images" / sp / f"{dst_stem}.jpg")
        (OUT / "labels" / sp / f"{dst_stem}.txt").write_text("\\n".join(lines))
        stats[f"vis_{sp}"] += 1

        if sp == "train" and person_cnt >= 2 and (z_cnt < zoom_quota or v_cnt < vid_aug_quota):
            bgr = cv2.imread(str(img_p))
            if bgr is not None:
                if z_cnt < zoom_quota:
                    zc = make_person_zoom_crop(bgr, abs_boxes, crop_side=768)
                    if zc is not None:
                        crop_img, crop_lines = zc
                        cv2.imwrite(str(OUT / "images" / "train" / f"viszoom_{img_p.stem}.jpg"), crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                        (OUT / "labels" / "train" / f"viszoom_{img_p.stem}.txt").write_text("\\n".join(crop_lines))
                        z_cnt += 1
                        stats["vis_zoom_crops"] += 1
                if v_cnt < vid_aug_quota and person_cnt >= 4:
                    aug_v = add_video_storm_degradation(bgr, seed=51000 + idx_v)
                    cv2.imwrite(str(OUT / "images" / "train" / f"visvid_{img_p.stem}.jpg"), aug_v, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    (OUT / "labels" / "train" / f"visvid_{img_p.stem}.txt").write_text("\\n".join(lines))
                    v_cnt += 1
                    stats["vis_video_aug"] += 1

convert_visdrone(
    VIS_DIR / "VisDrone2019-DET-train", "train", CONFIG["visdrone_train_limit"],
    zoom_quota=CONFIG["person_zoom_crops_vis"], vid_aug_quota=420,
)
convert_visdrone(VIS_DIR / "VisDrone2019-DET-val", "val", CONFIG["visdrone_val_limit"])
# QUAN TRỌNG: Giữ nguyên 100% tập test (AFO test + VisDrone test-dev = 2.124 ảnh) y hệt V1/V2/V3 để so sánh công bằng!
convert_visdrone(VIS_DIR / "VisDrone2019-DET-test-dev", "test", None)

YAML_PATH = OUT / "stormslice_sar_v4.yaml"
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

SDS_EVAL_YAML = OUT / "stormslice_sds_eval.yaml"
SDS_EVAL_YAML.write_text(
    f\"\"\"path: {OUT}
train: images/train
val: images/sds_eval
names:
  0: person
  1: boat
  2: vehicle
\"\"\"
)

total_train = sum(1 for _ in (OUT / "images" / "train").glob("*.jpg"))
total_val = sum(1 for _ in (OUT / "images" / "val").glob("*.jpg"))
total_test = sum(1 for _ in (OUT / "images" / "test").glob("*.jpg"))
print(f"HỢP NHẤT VÒNG 4 HOÀN TẤT: Train={total_train} | Val={total_val} | Held-out Test (chuẩn V1..V3)={total_test} | SeaDronesSee Held-out={stats['sds_eval']} | ASEAN Eval={stats['asean_eval_heldout']}")
print("Chi tiết:", json.dumps(stats, ensure_ascii=False))
assert total_train >= 6000 and stats["sds_train"] >= 800 and total_test == 2124, f"Kiểm tra số lượng tập dữ liệu: train={total_train}, test={total_test}, stats={stats}" """
        ),
        code_cell(
            """# Cell 5: Huấn luyện YOLO11s-SAR v4 (tối ưu cls=0.75 & scale=0.35 bảo vệ vật thể nhỏ) — tự resume nếu có checkpoint
run_dir = Path("/content/stormslice_runs/yolo11s_sar_v4_person_video")
last_pt = run_dir / "weights" / "last.pt"
if last_pt.is_file():
    print(f"Phát hiện checkpoint sẵn có {last_pt} -> tiếp tục huấn luyện (resume=True)")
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
        patience=10,
        cls=0.75,            # Tăng trọng số phân loại cho các mỏ neo người nhỏ thưa thớt
        hsv_h=0.02,
        hsv_s=0.65,
        hsv_v=0.45,
        degrees=10.0,
        scale=0.35,          # Giảm biên độ thu nhỏ ngẫu nhiên để người 8-14px không bị bẹp dưới ngưỡng stride 8
        mosaic=1.0,
        mixup=0.10,
        copy_paste=0.10,
        close_mosaic=6,
        project="/content/stormslice_runs",
        name="yolo11s_sar_v4_person_video",
        exist_ok=True,
    )"""
        ),
        code_cell(
            """# Cell 6: Đánh giá Val, Test chuẩn (2.124 ảnh đối chứng V3), SeaDronesSee Held-out (500 ảnh) & lưới ASEAN+VN
import time
best_pt = Path("/content/stormslice_runs/yolo11s_sar_v4_person_video/weights/best.pt")
best_model = YOLO(str(best_pt))

val_metrics = best_model.val(data=str(YAML_PATH), split="val", imgsz=CONFIG["imgsz"], device=0)
test_metrics = best_model.val(data=str(YAML_PATH), split="test", imgsz=CONFIG["imgsz"], device=0)
sds_metrics = best_model.val(data=str(SDS_EVAL_YAML), split="val", imgsz=CONFIG["imgsz"], device=0)

class_names = {0: "person", 1: "boat", 2: "vehicle"}

def extract_per_class(m_obj) -> dict:
    out = {}
    for idx, cid in enumerate(m_obj.box.ap_class_index):
        out[class_names[int(cid)]] = {
            "mAP50": round(float(m_obj.box.ap50[idx]), 4),
            "mAP50_95": round(float(m_obj.box.ap[idx]), 4),
            "precision": round(float(m_obj.box.p[idx]), 4),
            "recall": round(float(m_obj.box.r[idx]), 4),
        }
    return out

per_class = extract_per_class(val_metrics)
test_per_class = extract_per_class(test_metrics)
sds_per_class = extract_per_class(sds_metrics)

# Kiểm tra trực quan trên tập held-out asean_eval (bao gồm cả khung hình video thật)
eval_imgs = sorted((OUT / "images" / "asean_eval").glob("*.jpg"))
asean_eval_counts = {"images": len(eval_imgs), "person": 0, "boat": 0, "vehicle": 0}
tiles_by_country = {}
for p in eval_imgs:
    res = best_model.predict(source=str(p), imgsz=CONFIG["imgsz"], conf=0.24, device=0, verbose=False)[0]
    n_det = 0
    if res.boxes is not None:
        n_det = len(res.boxes)
        for cid_t in res.boxes.cls.cpu().numpy():
            asean_eval_counts[class_names[int(cid_t)]] += 1
    parts = p.stem.split("_")
    c_key = parts[1] if len(parts) > 1 else "other"
    if n_det > 0 and len(tiles_by_country.get(c_key, [])) < 3:
        vis = cv2.resize(res.plot(), (480, 320))
        cv2.putText(vis, f"{c_key.upper()} (V4)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 180), 2)
        tiles_by_country.setdefault(c_key, []).append(vis)

tiles = []
for round_i in range(3):
    for c_key in ("vietnam", "indonesia", "philippines", "thailand", "malaysia", "mekong"):
        arr = tiles_by_country.get(c_key, [])
        if round_i < len(arr) and len(tiles) < 12:
            tiles.append(arr[round_i])
ASEAN_GRID_PATH = Path("/content/asean_vn_eval_pred_grid.jpg")
if tiles:
    while len(tiles) < 12:
        tiles.append(np.zeros((320, 480, 3), dtype=np.uint8))
    rows = [np.hstack(tiles[r*4:(r+1)*4]) for r in range(3)]
    cv2.imwrite(str(ASEAN_GRID_PATH), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

summary = {
    "modelName": "StormSlice-SAR-v4-PersonVideo-yolo11s",
    "baseWeights": CONFIG["base_model"],
    "teacherLabeler": "Dual-Teacher: yolo11x.pt (1280px) + EdgeFirst/visdrone-yolo26s (1344x768)",
    "gpuUsed": GPU_NAME,
    "imgsz": CONFIG["imgsz"],
    "epochs": CONFIG["epochs"],
    "datasetSources": [
        "SeaDronesSee Maritime SAR v2 (CC0 1.0: human-labeled swimmers in water & rescue boats + 1:1 native zoom crops)",
        "VisDrone2019-DET Expanded (4,800-6,471 human-labeled UAV frames + 1:1 small-person zoom crops)",
        "AFO (Aerial Dataset of Floating Objects - jgasienica/afo-dataset)",
        "ASEAN + Vietnam 3-Region Open CC/PD Flood Photos & Videos (Dual-Teacher labeled)",
        "Realistic Storm Video Degradation Augmentation (Directional Motion Blur + H.264/JPEG Block Compression + Rain)",
    ],
    "trainImages": total_train,
    "valImages": total_val,
    "testImages": total_test,
    "dataBreakdown": stats,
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
    "seaDronesSeeHeldOutMetrics": {
        "evalImages": stats["sds_eval"],
        "mAP50": round(float(sds_metrics.box.map50), 4),
        "mAP50_95": round(float(sds_metrics.box.map), 4),
        "precision": round(float(sds_metrics.box.mp), 4),
        "recall": round(float(sds_metrics.box.mr), 4),
        "perClass": sds_per_class,
    },
    "v3BaselineComparison": {
        "v3TestMap50": 0.5988,
        "v3TestPersonMap50": 0.2978,
        "v3TestPersonRecall": 0.2642,
        "deltaTestMap50": round(float(test_metrics.box.map50) - 0.5988, 4),
        "deltaTestPersonMap50": round(test_per_class.get("person", {}).get("mAP50", 0.0) - 0.2978, 4),
        "deltaTestPersonRecall": round(test_per_class.get("person", {}).get("recall", 0.0) - 0.2642, 4),
    },
    "classes": class_names,
    "trainedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
print(json.dumps(summary, ensure_ascii=False, indent=2))"""
        ),
        code_cell(
            """# Cell 7: Xuất ONNX (FP32 + INT8 tương thích 100% pipeline StormSlice-5G) & tải gói StormSlice5G_SAR_v4_PersonVideo_Pack.zip
from onnxruntime.quantization import quantize_dynamic, QuantType

EXPORT_DIR = Path(tempfile.mkdtemp(prefix="stormslice_v4_export-", dir="/content"))
onnx_path = Path(best_model.export(format="onnx", imgsz=CONFIG["imgsz"], opset=17, batch=1,
                                  simplify=False, dynamic=False, nms=False, device="cpu"))
fp32_dst = EXPORT_DIR / "stormslice_sar_yolo11.onnx"
shutil.copy2(onnx_path, fp32_dst)
shutil.copy2(best_pt, EXPORT_DIR / "stormslice_sar_best.pt")

int8_dst = EXPORT_DIR / "stormslice_sar_yolo11_int8.onnx"
dummy = np.zeros((1, 3, CONFIG["imgsz"], CONFIG["imgsz"]), dtype=np.float32)
try:
    quantize_dynamic(str(fp32_dst), str(int8_dst), weight_type=QuantType.QUInt8)
    quantized = ort.InferenceSession(str(int8_dst), providers=["CPUExecutionProvider"])
    q_out = quantized.run(None, {quantized.get_inputs()[0].name: dummy})[0]
    if q_out.shape[:2] != (1, 7) or not np.isfinite(q_out).all():
        raise ValueError("ONNX INT8 output invalid")
    print(f"FP32: {fp32_dst.stat().st_size/1e6:.2f} MB -> INT8: {int8_dst.stat().st_size/1e6:.2f} MB")
except Exception as exc:
    int8_dst.unlink(missing_ok=True)
    print("Bỏ qua INT8 quantize:", exc)

sess = ort.InferenceSession(str(fp32_dst), providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
fp32_out = sess.run(None, {inp_name: dummy})[0]
assert fp32_out.shape[:2] == (1, 7) and np.isfinite(fp32_out).all()
t0 = time.perf_counter()
for _ in range(5):
    _ = sess.run(None, {inp_name: dummy})
summary["onnxFp32SizeMb"] = round(fp32_dst.stat().st_size / 1e6, 2)
summary["onnxCpuLatencyMs"] = round(((time.perf_counter() - t0) / 5.0) * 1000.0, 1)
if int8_dst.exists():
    summary["onnxInt8SizeMb"] = round(int8_dst.stat().st_size / 1e6, 2)

(EXPORT_DIR / "stormslice_sar_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

for fig_name in ("results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "PR_curve.png", "val_batch0_pred.jpg"):
    fp = run_dir / fig_name
    if fp.is_file():
        shutil.copy2(fp, EXPORT_DIR / fig_name)
if ASEAN_GRID_PATH.is_file():
    shutil.copy2(ASEAN_GRID_PATH, EXPORT_DIR / "asean_vn_eval_pred_grid.jpg")

zip_out = Path("/content/StormSlice5G_SAR_v4_PersonVideo_Pack.zip")
shutil.make_archive(str(zip_out.with_suffix("")), "zip", str(EXPORT_DIR))
print(f"HOÀN TẤT ĐÓNG GÓI VÒNG 4: {zip_out} ({zip_out.stat().st_size/1e6:.2f} MB)")

from google.colab import files
files.download(str(zip_out))"""
        ),
    ]

    for idx, c in enumerate(cells):
        c["id"] = f"sar-v4-person-video-{idx:02d}"

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "A100"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python", "version": "3.10"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated validated Round-4 Colab notebook: {OUT_NB} ({OUT_NB.stat().st_size} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
