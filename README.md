> **Full source bundle (20/12/2026):** Xem [START_HERE.md](START_HERE.md) để chạy Engineering Lab, Live UAV v4, C5 Scene Lab và AI Bridge v3 trong cùng repository.
# StormSlice-5G v2.3 — PoC Cuộc Thi REV WIC 2026

**Bài toán trọng tâm:** *Duy trì luồng thông tin tìm kiếm và cứu hộ từ UAV đến trung tâm chỉ huy trong điều kiện mạng di động bị quá tải hoặc suy giảm do bão lũ*

**Nhóm chủ đề:** Nông thôn thông minh và hòa nhập số (Ứng phó thiên tai, cứu hộ cứu nạn)

---

## 1. Kiến Trúc Công Nghệ Cốt Lõi (v2.3 — Đồng Bộ 100% Với `benchmark_summary.json`)

* **Cụm Lõi 5G Standalone Thật 15 Container (`infra/open5gs-lab/` + `core/open5gs_live_bridge.py`):**
  * Vận hành thực tế trên `WSL2 Ubuntu 24.04 + Docker`: **Open5GS 2.7.2** (`AMF, SMF, UPF, NRF, SCP, UDR, UDM, AUSF, PCF, BSF, NSSF, MongoDB`) + **UERANSIM 3.2.6** (`nr-gnb`, `nr-ue`) + **MEC `iperf3`**.
  * **Nối thẳng `CAMARA QoD` → `Open5GS + tc/netem` Controller:** Bật/tắt QoD qua `POST/DELETE /qod/v0/sessions` vừa gửi bản tin nhị phân **`UDP 3GPP TS 29.244 PFCP`**, vừa tùy chọn áp đặt luật kiểm soát băng thông thật trên `uesimtun0` (`C1–C6`, `4G LTE`, `Wi-Fi`).
  * Đo thực tế qua đường hầm **`uesimtun0 -> GTP-U -> UPF ogstun -> MEC 10.33.0.50`**:
    * `C1 (5G ổn định)`: **`43.04 Mbps`** | `RTT = 14.45 ms` | **`0% loss`**
    * `C2 / B4 (CAMARA QoD 5QI=70)`: **`26.06 Mbps`** | `RTT = 21.06 ms` | **`0% loss`**
    * `C3 (700 MHz n28 thấp)`: **`0.61 Mbps`** | `RTT = 46.20 ms` | **`0% loss`**
    * `C4 (4G LTE nghẽn)`: **`0.47 Mbps`** | `RTT = 156.78 ms`
    * `C5 (Mạng cực yếu)`: **`0.29 Mbps`** | `RTT = 347.03 ms` | **`20% loss`**
    * `B1 (Nghẽn Roaming)`: **`0.27 Mbps`** | `RTT = 746.64 ms` | **`40% loss`**
* **Đầu Vào Hợp Nhất & AI Biên Thích Ứng 6 Cấp `C1–C6` (`core/edge_vision_codec.py`, `core/adaptive_controller.py`, `core/text_scene_codec.py`, `core/geo_projector.py`):**
  * **Pipeline dùng chung:** Hỗ trợ đồng thời **Camera trực tiếp (Webcam / Camera điện thoại)** và **Video UAV bão lũ (`.mp4` Replay)** qua `/api/vision/frame`.
  * **Hồ sơ YOLO11 ONNX (mặc định V4 + tiền nhiệm V3):** **`YOLO11s-SAR v4` 768px Person+Video** (`FP32 37.97 MB` & `INT8 9.92 MB`, huấn luyện trên `11.761` ảnh gồm `SeaDronesSee` CC0 + `4.800` VisDrone + AFO + `898` nguồn ảnh/`25` video bão lũ ASEAN & VN 3 miền gán nhãn Song Sư Phụ + `900` Zoom Crop `1:1` + tăng cường nhòe video/H.264/mưa: **Val `mAP50 = 81.34%` / `mAP50-95 = 51.78%`**, **Test giữ riêng 2.124 ảnh `mAP50 = 66.39%` · `Recall = 61.73%`**, `boat = 84.73%`, `vehicle = 78.41%`, `person = 36.02%`, **SeaDronesSee 500 ảnh `mAP50 = 84.09%`**) kèm **`Dual-Pass + SmartZoom + ByteTrack-lite`** trên video, **`SAHI Fusion v4`**, và bản tiền nhiệm **`YOLO11-SAR v3` (`10.70 MB`, `Test 59.88%`)** (các bản cũ V1/V2/thử nghiệm lưu tại `model_archive/`).
  * **Nén thích ứng động & Bảo vệ quyền riêng tư NĐ 13/2023 (trên mọi nguồn ảnh):**
    * `C2 ROI (Q72)`: **`19.93 KB`** (PSNR `33.07 dB` vs FFmpeg H.264 380 kbps `24.16 dB`, `-99.66%` BW)
    * `C3 ROI (Q48)`: **`10.01 KB`**
    * `C4 ROI (Q30)`: **`5.39 KB`**
    * `C5 Text-Only`: **`0.55 KB` (`568 B`, `-99.991%` BW)** → Dashboard dựng lại video **Ảnh Nhiệt FLIR** hoặc **Phối cảnh 3D Isometric** (`web/reconstructor.js`)!
  * **Dự báo sập mạng & Pre-Drop Summary Report + C6 Store-and-Forward:** Tự động chốt báo cáo tổng hợp từ đầu phiên (`<1.5 KB`) khi tín hiệu có nguy cơ sập, và lưu đệm cục bộ đồng bộ bù khi mất kết nối hoàn toàn.
  * **Định vị `GeoProjector`:** Chiếu tọa độ đất từ telemetry UAV kèm bán kính sai số `CEP (m)` và đối chiếu chống giả GPS qua **CAMARA Location Verification** (không gán tọa độ giả khi thiếu telemetry).

---

## 2. Khởi Chạy & Kiểm Chứng Tự Động

```powershell
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy toàn bộ bộ kiểm thử tự động pytest
python -m pytest -v

# 3. Xuất nguồn số liệu duy nhất (benchmark_summary.json + 4 file CSV) & 3 biểu đồ 300-DPI
python benchmark.py
python scripts/generate_figures.py

# 4. Xuất hồ sơ Word WIC-01 & WIC-02 (<= 5 trang, đồng bộ 100% từ benchmark_summary.json)
python scripts/export_docx.py

# 5. Khởi chạy Dashboard (kèm Open5GS Lab hoặc chỉ FastAPI)
.\start_all.ps1
# hoặc: python server.py
```

Mở trình duyệt:
- **Dashboard Chỉ huy Cứu hộ (Live Cam / Video Replay / C1–C6 / C5 3D):** `http://127.0.0.1:8765`
- **Tài liệu tương tác GSMA CAMARA OpenAPI (`/docs`):** `http://127.0.0.1:8765/docs`

---

## 3. Kết Quả Đối Chứng Khoa Học (`python benchmark.py` — 30 Lượt Monte Carlo)

### 3.1. Thí Nghiệm Ablation `B1–B4` (Cùng điều kiện nghẽn `650 UE, 2.1 km, mưa 85 mm/h`)

| Phương án | QoD | AI ROI | PRB SAR | Uplink | Trễ E2E | Mất gói | Recall AI | Đúng hạn | SOS Dân | Dữ liệu (MB/p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1 — Baseline** | Không | Không | `2/273` | `0.55 Mbps` | `597.4 ms` | `31.65%` | `11.6%` | `2.6%` | `78.32%` | `187.50` |
| **B2 — Network only** | Có | Không | `63/273` | `25.81 Mbps` | `18.8 ms` | `0.20%` | `96.3%` | `99.8%` | `99.96%` | `187.50` |
| **B3 — AI only** | Không | Có | `2/273` | `0.57 Mbps` | `380.7 ms` | `16.70%` | `74.5%` | `58.4%` | `78.92%` | `4.67` |
| **B4 — StormSlice** | **Có** | **Có** | **`18/273`** | **`25.81 Mbps`** | **`16.2 ms`** | **`0.14%`** | **`96.6%`** | **`99.9%`** | **`99.96%`** | **`4.67 (-97.5%)`** |

### 3.2. Tài Liệu Chiến Lược & Kế Hoạch Vòng 1–3
- Bộ phiếu phỏng vấn xác thực người dùng (15đ): [docs/USER_VALIDATION_INTERVIEW_KIT.md](docs/USER_VALIDATION_INTERVIEW_KIT.md)
- Phương án thiết kế phần cứng, dự trù kinh phí (BOM) & quản trị rủi ro (10đ): [docs/HARDWARE_ROADMAP_AND_BOM.md](docs/HARDWARE_ROADMAP_AND_BOM.md)
- Mô hình kỹ thuật 5G & CAMARA: [docs/ARCHITECTURE_5G_MODEL.md](docs/ARCHITECTURE_5G_MODEL.md)
- Hồ sơ đề xuất Vòng 1 & Kịch bản Video Demo: [submission/WIC-02-StormSlice-5G-Proposal.md](submission/WIC-02-StormSlice-5G-Proposal.md), [submission/DEMO_VIDEO_SCRIPT_2M30S.md](submission/DEMO_VIDEO_SCRIPT_2M30S.md)

## 4. Cam Kết Tuân Thủ Tần Số & Đạo Đức AI
- Toàn bộ mô phỏng và cụm `Open5GS/UERANSIM` vận hành 100% trên phần mềm / giao diện ảo cô lập `PLMN 999-70`, **tuyệt đối không tự ý phát sóng vô tuyến điện hay bay UAV trái phép**.
- Áp dụng che mặt Gaussian tại biên trên **mọi nguồn ảnh** theo **Nghị định 13/2023/NĐ-CP** và quy trình **Human-in-the-Loop**.
