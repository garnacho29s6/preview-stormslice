"""Generate Round-3 Google Colab Pro notebook for StormSlice-5G YOLO11-SAR v3 (ASEAN + Vietnam Floods, imgsz=768/960).

Embeds the curated, license-audited `asean_vn_flood_manifest.json` (898 open CC/PD images & 25 real flood videos
across Vietnam 3 regions, Indonesia, Philippines, Thailand, Malaysia, Cambodia/Laos/Myanmar + USCG flood boats).
"""
from __future__ import annotations

import ast
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "asean_vn_flood_manifest.json"
OUT_NB = HERE / "StormSlice5G_ColabPro_YOLO11_SAR_ASEAN_v3.ipynb"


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
            f"""# StormSlice-5G — Huấn Luyện Vòng 3 (`YOLO11-SAR v3`): Bão Lũ Khu Vực Đông Nam Á + Việt Nam 3 Miền (`imgsz=768/960`)

**Cuộc thi REV WIC 2026 — Đề tài StormSlice-5G**

### Nâng cấp đột phá của Vòng 3 (`{manifest['totalItems']}` nguồn mở `CC0 / PD / CC-BY / CC-BY-SA / CC-BY-NC`, không vi phạm bản quyền):
1. **Mở rộng bão lũ toàn khu vực Đông Nam Á & gió mùa nhiệt đới (`{manifest['totalImages']}` ảnh + `{manifest['totalVideos']}` video `.webm/.ogv` thật):**
   - **Việt Nam (3 miền Bắc·Trung·Nam):** `{bc.get('vietnam',{}).get('image',0)}` ảnh + `{bc.get('vietnam',{}).get('video',0)}` video
   - **Indonesia (Jakarta, Sumatra, Java, Kalimantan):** `{bc.get('indonesia',{}).get('image',0)}` ảnh + `{bc.get('indonesia',{}).get('video',0)}` video
   - **Philippines (Manila, Haiyan/Yolanda, Ketsana/Ondoy):** `{bc.get('philippines',{}).get('image',0)}` ảnh + `{bc.get('philippines',{}).get('video',0)}` video
   - **Thái Lan (Bangkok, Ayutthaya):** `{bc.get('thailand',{}).get('image',0)}` ảnh
   - **Malaysia (Kelantan, Selangor):** `{bc.get('malaysia',{}).get('image',0)}` ảnh + `{bc.get('malaysia',{}).get('video',0)}` video
   - **Campuchia / Lào / Myanmar:** `{bc.get('mekong_neighbors',{}).get('image',0)}` ảnh + `{bc.get('uscg_rescue_ref',{}).get('video',0)}` video xuồng cứu hộ Public Domain (USCG)
2. **Nâng độ phân giải suy luận lên `768×768` trên T4 (`+44%` điểm ảnh so với `640px`) hoặc `960×960` trên L4/A100** để tăng mạnh khả năng phát hiện người nhỏ từ UAV (`person recall`) và xuồng cứu hộ (`boat recall`).
3. **Giữ đủ Replay Buffer nhãn người thật (`3.000` VisDrone + `2.787` AFO) & giữ nguyên 100% tập `test` giữ riêng (`2.124` ảnh)** để so sánh công bằng trực tiếp V3 vs V2 vs V1 vs COCO!"""
        ),
        code_cell(
            """# Cell 1: Kiểm tra GPU Colab & cài đặt thư viện chuẩn
!nvidia-smi
!pip -q install "ultralytics==8.4.227" huggingface_hub "onnx>=1.20,<2" "onnxruntime>=1.20,<2"

import os, torch
assert torch.cuda.is_available(), "Chưa bật GPU! Hãy chọn Runtime -> Change runtime type -> A100 / L4 / T4 GPU."
GPU_NAME = torch.cuda.get_device_name(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU sẵn sàng: {GPU_NAME} ({VRAM_GB:.1f} GB VRAM)")

CONFIG = {
    "base_model": "yolo11n.pt",
    "teacher_model": "yolo11x.pt",
    # Nâng lên 768px trên T4 (+44% diện tích điểm ảnh so với 640px) hoặc 960px trên L4/A100!
    "imgsz": 960 if VRAM_GB >= 20 else 768,
    "epochs": 35 if VRAM_GB >= 20 else 30,
    "batch": 24 if VRAM_GB >= 35 else (16 if VRAM_GB >= 20 else 12),
    "visdrone_train_limit": 3000,
    "visdrone_val_limit": 500,
    "regional_eval_ratio": 0.12,
    "video_fps": 0.8,
    "max_frames_per_video": 14,
    "save_to_gdrive": False,
}
print("Cấu hình Vòng 3 (ASEAN + VN):", CONFIG)"""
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
            """# Cell 3: Tải song song ảnh & video bão lũ ASEAN + Việt Nam (tách khung hình video) + tải AFO & VisDrone
import concurrent.futures, urllib.request, zipfile, cv2, numpy as np
from huggingface_hub import snapshot_download
from PIL import Image

WORK = Path("/content/stormslice_v3_data")
REG_RAW = WORK / "raw_asean_vn"
REG_FRAMES = WORK / "asean_vn_frames"
AFO_DIR = WORK / "raw_afo"
VIS_DIR = WORK / "raw_visdrone"
for d in (REG_RAW, REG_FRAMES, AFO_DIR, VIS_DIR):
    d.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "StormSlice5G-Academic-SAR/2.3 (mailto:tanhayhat3000@gmail.com) python-urllib"}

def fetch_regional_item(item: dict) -> list[dict]:
    import time, urllib.error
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
        time.sleep(0.30 if "wikimedia" in url else 0.12)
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
                if min(h, w) >= 300:
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
                    small = cv2.resize(gray, (64, 36))
                    diff = 999.0 if prev_small is None else float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
                    if sharpness >= 50.0 and diff >= 8.0:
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

print("[1/3] Đang tải lịch sự (chống 429) ảnh & video bão lũ ASEAN + Việt Nam...")
reg_frames = []
for item in ASEAN_ITEMS:
    reg_frames.extend(fetch_regional_item(item))

reg_by_c = {}
for fr in reg_frames:
    k = f"{fr['country']}:{fr['media_type']}"
    reg_by_c[k] = reg_by_c.get(k, 0) + 1
print(f"Đã thu được {len(reg_frames)} khung hình sạch bão lũ ASEAN + Việt Nam:", reg_by_c)

print("[2/3] Đang tải AFO (Water-SAR UAV) từ Hugging Face...")
snapshot_download(
    repo_id="jgasienica/afo-dataset",
    repo_type="dataset",
    local_dir=str(AFO_DIR),
    allow_patterns=["PART_1/PART_1/images/*", "PART_2/PART_2/images/*", "PART_3/PART_3/images/*",
                    "PART_1/PART_1/6categories/*", "PART_1/PART_1/train.txt",
                    "PART_1/PART_1/validation.txt", "PART_1/PART_1/test.txt"],
)

print("[3/3] Đang tải VisDrone2019-DET (train, val, test-dev)...")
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
print("Hoàn tất tải toàn bộ nguồn dữ liệu Vòng 3!")"""
        ),
        code_cell(
            """# Cell 4: Teacher YOLO11x gắn nhãn giả tin cậy cao cho ASEAN + VN + trộn đủ Replay Buffer (AFO + 3000 VisDrone)
import random, shutil, tempfile
from ultralytics import YOLO

OUT = Path(tempfile.mkdtemp(prefix="dataset_stormslice_v3_asean-", dir=WORK))
for sp in ("train", "val", "test", "asean_eval"):
    (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)

stats = {
    "reg_train_labeled": 0, "reg_train_bg_neg": 0, "reg_train_rain_aug": 0, "asean_eval_heldout": 0,
    "reg_by_country_train": {},
    "afo_train": 0, "afo_val": 0, "afo_test": 0,
    "vis_train": 0, "vis_val": 0, "vis_test": 0,
    "afo_storm_aug": 0,
    "boxes": {0: 0, 1: 0, 2: 0},
}

# --- 4A. Chia tập ASEAN + VN theo source_id (không rò rỉ khung hình cùng video) ---
rng = random.Random(2026)
by_source = {}
for fr in reg_frames:
    by_source.setdefault(fr["source_id"], []).append(fr)

eval_source_ids = set()
countries = sorted({frs[0]["country"] for frs in by_source.values()})
for c in countries:
    c_sids = sorted({sid for sid, frs in by_source.items() if frs[0]["country"] == c})
    rng.shuffle(c_sids)
    n_eval = max(2, int(round(len(c_sids) * CONFIG["regional_eval_ratio"]))) if len(c_sids) >= 10 else 0
    eval_source_ids.update(c_sids[:n_eval])

reg_train_frames = [fr for fr in reg_frames if fr["source_id"] not in eval_source_ids]
reg_eval_frames = [fr for fr in reg_frames if fr["source_id"] in eval_source_ids]
print(f"Chia tập ASEAN + VN (theo nguồn/video): Train candidates={len(reg_train_frames)} | Held-out asean_eval={len(reg_eval_frames)}")

# --- 4B. Teacher YOLO11x (0=person, 8->1=boat, 2/3/5/7->2=vehicle gồm xe máy Đông Nam Á) ---
TEACHER_MAP = {0: 0, 8: 1, 2: 2, 3: 2, 5: 2, 7: 2}
teacher = YOLO(CONFIG["teacher_model"])

def add_tropical_storm_rain(bgr: np.ndarray, seed: int) -> np.ndarray:
    local_rng = np.random.default_rng(seed)
    h, w = bgr.shape[:2]
    storm = np.clip(bgr.astype(np.float32) * 0.78 + 18.0, 0, 255).astype(np.uint8)
    rain_layer = np.zeros_like(storm)
    for _ in range(550):
        x = int(local_rng.integers(0, w))
        y = int(local_rng.integers(0, h))
        length = int(local_rng.integers(12, 26))
        cv2.line(rain_layer, (x, y), (x - 4, y + length), (210, 220, 230), 1)
    rain_layer = cv2.GaussianBlur(rain_layer, (3, 3), 0)
    return cv2.addWeighted(storm, 0.88, rain_layer, 0.35, 0)

bg_neg_quota = max(40, int(len(reg_train_frames) * 0.12))
rain_aug_quota = 320  # Tăng cường mưa bão chọn lọc để không làm loãng tỷ lệ UAV
for idx, fr in enumerate(reg_train_frames):
    p = fr["path"]
    preds = teacher.predict(source=str(p), imgsz=960, conf=0.36, iou=0.55, device=0, verbose=False)[0]
    lines = []
    if preds.boxes is not None and len(preds.boxes) > 0:
        for cid_t, xywhn in zip(preds.boxes.cls.cpu().numpy(), preds.boxes.xywhn.cpu().numpy()):
            cid = int(cid_t)
            if cid not in TEACHER_MAP:
                continue
            nc = TEACHER_MAP[cid]
            xc, yc, wn, hn = (float(v) for v in xywhn)
            if wn < 0.007 or hn < 0.007:
                continue
            lines.append(f"{nc} {max(0.0,min(1.0,xc)):.6f} {max(0.0,min(1.0,yc)):.6f} {max(0.001,min(1.0,wn)):.6f} {max(0.001,min(1.0,hn)):.6f}")
            stats["boxes"][nc] += 1
    if lines:
        dst_stem = p.stem
        shutil.copy2(p, OUT / "images" / "train" / f"{dst_stem}.jpg")
        (OUT / "labels" / "train" / f"{dst_stem}.txt").write_text("\\n".join(lines))
        stats["reg_train_labeled"] += 1
        c = fr["country"]
        stats["reg_by_country_train"][c] = stats["reg_by_country_train"].get(c, 0) + 1
        # Tăng cường mưa bão trên tối đa 320 ảnh có nhiều thuyền/người
        has_boat_or_person = any(l.startswith(("0 ", "1 ")) for l in lines)
        if has_boat_or_person and stats["reg_train_rain_aug"] < rain_aug_quota:
            bgr = cv2.imread(str(p))
            if bgr is not None:
                aug = add_tropical_storm_rain(bgr, seed=12000 + idx)
                cv2.imwrite(str(OUT / "images" / "train" / f"rain_{dst_stem}.jpg"), aug, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                (OUT / "labels" / "train" / f"rain_{dst_stem}.txt").write_text("\\n".join(lines))
                stats["reg_train_rain_aug"] += 1
    elif stats["reg_train_bg_neg"] < bg_neg_quota:
        dst_stem = f"bg_{p.stem}"
        shutil.copy2(p, OUT / "images" / "train" / f"{dst_stem}.jpg")
        (OUT / "labels" / "train" / f"{dst_stem}.txt").write_text("")
        stats["reg_train_bg_neg"] += 1

for fr in reg_eval_frames:
    shutil.copy2(fr["path"], OUT / "images" / "asean_eval" / f"{fr['path'].stem}.jpg")
    stats["asean_eval_heldout"] += 1

del teacher
torch.cuda.empty_cache()

# --- 4C. Replay Buffer nhãn người thật: AFO (Water-SAR) ---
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
            mapped.append(f"{nc} {max(0.0,min(1.0,xc)):.6f} {max(0.0,min(1.0,yc)):.6f} {max(0.001,min(1.0,wn)):.6f} {max(0.001,min(1.0,hn)):.6f}")
            stats["boxes"][nc] += 1
    sp = afo_splits[img_name]
    dst_stem = f"afo_{img_path.stem}"
    shutil.copy2(img_path, OUT / "images" / sp / f"{dst_stem}.jpg")
    (OUT / "labels" / sp / f"{dst_stem}.txt").write_text("\\n".join(mapped))
    stats[f"afo_{sp}"] += 1

# --- 4D. Replay Buffer nhãn người thật: VisDrone2019-DET (giữ đủ 3.000 train như V1!) ---
VIS_MAP = {1: 0, 2: 0, 4: 2, 5: 2, 6: 2, 9: 2}
def convert_visdrone(src_dir: Path, sp: str, limit: int | None):
    imgs = sorted((src_dir / "images").glob("*.jpg"))
    rng.shuffle(imgs)
    if limit is not None:
        imgs = imgs[:limit]
    for img_p in imgs:
        ann_p = src_dir / "annotations" / f"{img_p.stem}.txt"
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
            x1, y1, x2, y2 = max(0, bx), max(0, by), min(iw, bx + bw), min(ih, by + bh)
            if x2 <= x1 or y2 <= y1:
                continue
            lines.append(f"{nc} {(x1+x2)/(2*iw):.6f} {(y1+y2)/(2*ih):.6f} {(x2-x1)/iw:.6f} {(y2-y1)/ih:.6f}")
            stats["boxes"][nc] += 1
        dst_stem = f"vis_{img_p.stem}"
        shutil.copy2(img_p, OUT / "images" / sp / f"{dst_stem}.jpg")
        (OUT / "labels" / sp / f"{dst_stem}.txt").write_text("\\n".join(lines))
        stats[f"vis_{sp}"] += 1

convert_visdrone(VIS_DIR / "VisDrone2019-DET-train", "train", CONFIG["visdrone_train_limit"])
convert_visdrone(VIS_DIR / "VisDrone2019-DET-val", "val", CONFIG["visdrone_val_limit"])
convert_visdrone(VIS_DIR / "VisDrone2019-DET-test-dev", "test", None)

# --- 4E. Tăng cường mưa bão trên 300 ảnh AFO train ---
for idx, p in enumerate(sorted((OUT / "images" / "train").glob("afo_*.jpg"))[:300]):
    bgr = cv2.imread(str(p))
    if bgr is None:
        continue
    aug = add_tropical_storm_rain(bgr, seed=15000 + idx)
    dst_stem = f"storm_{p.stem}"
    cv2.imwrite(str(OUT / "images" / "train" / f"{dst_stem}.jpg"), aug, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    shutil.copy2(OUT / "labels" / "train" / f"{p.stem}.txt", OUT / "labels" / "train" / f"{dst_stem}.txt")
    stats["afo_storm_aug"] += 1

YAML_PATH = OUT / "stormslice_sar_v3.yaml"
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
total_train = stats["reg_train_labeled"] + stats["reg_train_bg_neg"] + stats["reg_train_rain_aug"] + stats["afo_train"] + stats["vis_train"] + stats["afo_storm_aug"]
total_val = stats["afo_val"] + stats["vis_val"]
total_test = stats["afo_test"] + stats["vis_test"]
print(f"HỢP NHẤT VÒNG 3 HOÀN TẤT: Train={total_train} | Val={total_val} | Held-out Test={total_test} | ASEAN Eval={stats['asean_eval_heldout']}")
print("Chi tiết:", json.dumps(stats, ensure_ascii=False))
assert total_train >= 2500 and stats["reg_train_labeled"] >= 150 and total_test >= 2000, f"Thiếu dữ liệu: {stats}" """
        ),
        code_cell(
            """# Cell 5: Huấn luyện YOLO11-SAR v3 (ASEAN + VN, imgsz=768/960) — tự resume nếu có checkpoint
run_dir = Path("/content/stormslice_runs/yolo11_sar_v3_asean")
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
        patience=12,
        hsv_h=0.02,
        hsv_s=0.65,
        hsv_v=0.45,
        degrees=15.0,
        scale=0.55,
        mosaic=1.0,
        mixup=0.12,
        close_mosaic=8,
        project="/content/stormslice_runs",
        name="yolo11_sar_v3_asean",
        exist_ok=True,
    )"""
        ),
        code_cell(
            """# Cell 6: Đánh giá Val, Test giữ riêng (2.124 ảnh AFO+VisDrone) & xuất lưới kiểm chứng ASEAN + VN
import time
best_pt = Path("/content/stormslice_runs/yolo11_sar_v3_asean/weights/best.pt")
best_model = YOLO(str(best_pt))
val_metrics = best_model.val(data=str(YAML_PATH), split="val", imgsz=CONFIG["imgsz"], device=0)
test_metrics = best_model.val(data=str(YAML_PATH), split="test", imgsz=CONFIG["imgsz"], device=0)

class_names = {0: "person", 1: "boat", 2: "vehicle"}
per_class = {}
for idx, cid in enumerate(val_metrics.box.ap_class_index):
    per_class[class_names[int(cid)]] = {
        "mAP50": round(float(val_metrics.box.ap50[idx]), 4),
        "mAP50_95": round(float(val_metrics.box.ap[idx]), 4),
    }

test_per_class = {}
for idx, cid in enumerate(test_metrics.box.ap_class_index):
    test_per_class[class_names[int(cid)]] = {
        "mAP50": round(float(test_metrics.box.ap50[idx]), 4),
        "mAP50_95": round(float(test_metrics.box.ap[idx]), 4),
        "precision": round(float(test_metrics.box.p[idx]), 4),
        "recall": round(float(test_metrics.box.r[idx]), 4),
    }

# Kiểm tra trực quan đa quốc gia ASEAN + VN trên tập held-out asean_eval (chọn đa dạng mỗi nước)
eval_imgs = sorted((OUT / "images" / "asean_eval").glob("*.jpg"))
asean_eval_counts = {"images": len(eval_imgs), "person": 0, "boat": 0, "vehicle": 0}
tiles_by_country = {}
for p in eval_imgs:
    res = best_model.predict(source=str(p), imgsz=CONFIG["imgsz"], conf=0.25, device=0, verbose=False)[0]
    n_det = 0
    if res.boxes is not None:
        n_det = len(res.boxes)
        for cid_t in res.boxes.cls.cpu().numpy():
            asean_eval_counts[class_names[int(cid_t)]] += 1
    parts = p.stem.split("_")
    c_key = parts[1] if len(parts) > 1 else "other"
    if n_det > 0 and len(tiles_by_country.get(c_key, [])) < 3:
        vis = cv2.resize(res.plot(), (480, 320))
        cv2.putText(vis, c_key.upper(), (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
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
    "modelName": "StormSlice-SAR-v3-ASEAN-VN-yolo11n",
    "baseWeights": CONFIG["base_model"],
    "teacherLabeler": f"{CONFIG['teacher_model']} (conf>=0.36, ASEAN+VN train only)",
    "gpuUsed": GPU_NAME,
    "imgsz": CONFIG["imgsz"],
    "epochs": CONFIG["epochs"],
    "datasetSources": [
        "ASEAN + Vietnam 3-Region Open CC/PD Flood Photos & Videos (Vietnam, Indonesia, Philippines, Thailand, Malaysia, Cambodia/Laos/Myanmar + USCG flood rescue boats)",
        "AFO (Aerial Dataset of Floating Objects - jgasienica/afo-dataset)",
        "VisDrone2019-DET (Ultralytics Official)",
        "Tropical Storm Rain Physical Augmentation (ASEAN+VN + AFO)",
    ],
    "trainImages": total_train,
    "valImages": total_val,
    "testImages": total_test,
    "aseanVnStats": {
        "regionalTrainLabeled": stats["reg_train_labeled"],
        "regionalTrainRainAug": stats["reg_train_rain_aug"],
        "regionalTrainBgNeg": stats["reg_train_bg_neg"],
        "byCountryTrain": stats["reg_by_country_train"],
        "aseanHeldOutEval": asean_eval_counts,
    },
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
            """# Cell 7: Xuất ONNX (FP32 + INT8 ở imgsz=768/960) & đóng gói StormSlice5G_ASEAN_VN_v3_Model_Pack.zip
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort

EXPORT_DIR = Path(tempfile.mkdtemp(prefix="stormslice_v3_export-", dir="/content"))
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

zip_out = Path("/content/StormSlice5G_ASEAN_VN_v3_Model_Pack.zip")
shutil.make_archive(str(zip_out.with_suffix("")), "zip", str(EXPORT_DIR))
print(f"HOÀN TẤT ĐÓNG GÓI VÒNG 3: {zip_out} ({zip_out.stat().st_size/1e6:.2f} MB)")

from google.colab import files
files.download(str(zip_out))"""
        ),
    ]

    for idx, c in enumerate(cells):
        c["id"] = f"sar-asean-v3-{idx:02d}"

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
    print(f"Generated validated Round-3 ASEAN + VN Colab notebook: {OUT_NB} ({OUT_NB.stat().st_size} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
