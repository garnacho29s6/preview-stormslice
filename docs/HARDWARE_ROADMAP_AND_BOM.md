# Phương Án Thiết Kế Phần Cứng, Dự Trù Kinh Phí (BOM) & Quản Trị Rủi Ro (Tiêu Chí "Kế Hoạch Phát Triển" — 10/100 Điểm)

> **Nguyên tắc giai đoạn Vòng Sơ loại (V1):** Không đầu tư mua phần cứng vật lý chưa trực tiếp phục vụ chấm điểm Vòng 1. Toàn bộ phần mềm PoC `StormSlice-5G v2.3` được tách lớp theo 5 giao diện mô-đun cố định để sang Vòng Bán kết / Chung kết chỉ cần gắn phần cứng vào đúng chuẩn giao tiếp mà **không sửa kiến trúc lõi**.

---

## 1. Cấu Hình Kiểm Thử Vòng 1 (Sơ Loại — Chi Phí Phát Sinh: `0 VNĐ`)

| Thành phần hệ thống | Phương án Vòng 1 | Giao diện chuẩn sang Vòng 2–3 |
| :--- | :--- | :--- |
| **Thiết bị xử lý AI biên** | Laptop sẵn có của đội (CPU ONNX Runtime, ~45 ms/frame) | `EdgeVisionEngine` (giữ nguyên ONNX INT8 `3.01 MB`) |
| **Camera & Đầu vào UAV** | Webcam / Camera điện thoại (Live) + Video UAV bão lũ `.mp4` (Replay) | `FrameSource` → thay bằng RTSP/USB/MAVLink UAV |
| **Mạng lõi & Trạm 5G** | Cụm 15 container **Open5GS 2.7.2 + UERANSIM 3.2.6** (WSL2, PLMN `999-70`) | `Transport & QoD Controller` → thay bằng Modem 5G + Open Gateway Sandbox |
| **Giả lập nghẽn / suy hao** | Linux kernel `tc/netem` + `tbf` (đủ 6 cấp `C1–C6`, `4G LTE`, `Wi-Fi`) | Đo thực tế trên trạm 5G SA / xe phát sóng cơ động COW |
| **Trung tâm chỉ huy** | Web Dashboard (FastAPI + WebSocket + Leaflet + Canvas Thermal/3D) | Triển khai nguyên trạng trên máy chủ biên 5G MEC |
| **Kết nối 5G vật lý / UAV** | **Chưa cần ở Vòng 1** (tuân thủ tuyệt đối quy định tần số & bay) | Kích hoạt từ Giai đoạn 2 sau khi qua Top 20 |

---

## 2. Thiết Kế Phần Cứng & Bảng Dự Trù Kinh Phí (BOM) Cho Giai Đoạn 2–3 (Nếu Vào Bán Kết / Chung Kết)

### 2.1. Hộp Xử Lý Biên Gắn UAV / Xuồng Cứu Hộ (Giai đoạn Bán kết — Ngày 01–45)

Kiến trúc hộp biên gọn nhẹ (**khối lượng mục tiêu < 280 g**, tiêu thụ điện `< 12 W`, gắn được lên UAV công nghiệp hoặc lắp cố định trên mui xuồng cứu hộ):

| Hạng mục phần cứng | Thông số đề xuất | Vai trò trong kiến trúc | Đơn giá dự kiến (VNĐ) | Ghi chú giai đoạn |
| :--- | :--- | :--- | :---: | :--- |
| **Máy tính nhúng AI biên** | **Raspberry Pi 5 (8GB)** + AI HAT+ (Hailo-8L 13 TOPS) *hoặc* Jetson Orin Nano 8GB | Chạy `YOLO11-SAR INT8 (3.01 MB)` + nén WebP ROI + `C5` Text Codec ở `15–25 FPS` | `4.200.000 – 6.800.000` | Chưa mua V1; triển khai V2 |
| **Modem 5G hỗ trợ Dual-Band VN** | **Quectel RM520N-GL / SIM8262E-M2** + Adapter M.2→USB3 + 4 ăng-ten FPC (`n78 3.7GHz`, `n41 2.6GHz`, `n28 700MHz`, LTE B3) | Kết nối 5G SA thương mại & tự chuyển băng tần `n78/n41 ↔ 700 MHz n28` | `4.500.000 – 5.800.000` | Bắt buộc hỗ trợ Band `n28 (700 MHz)` |
| **Module định vị GNSS + IMU** | u-blox M10 GNSS + kết nối MAVLink từ Flight Controller | Cung cấp `(uav_lat, uav_lon, alt, pitch, heading)` thật cho `core/geo_projector.py` | `650.000` | Tích hợp trực tiếp với `GeoProjector` |
| **Camera RGB góc rộng & Nguồn** | Camera USB/CSI 1080p góc rộng + mạch hạ áp UBEC 5V/5A + thẻ nhớ chịu nhiệt 128GB (lưu đệm `C6`) | Đầu vào hình ảnh & bộ nhớ đệm cục bộ `Store-and-Forward` | `1.150.000` | Tận dụng pin LiPo UAV sẵn có |
| **TỔNG DỰ TRÙ BỘ EDGE BOX (V2)** | *Cấu hình chuẩn Raspberry Pi 5 + Modem 5G Dual-Band* | **Sẵn sàng gắn lên xuồng CNCH hoặc UAV khảo sát có phép** | **`10.500.000 – 14.400.000`** | **Thấp hơn 10–15× hệ thống vệ tinh chuyên dụng** |

### 2.2. Nâng Cấp Tùy Chọn Giai Đoạn 3 — Thí Điểm Hiện Trường (Tạm Hoãn Ở V1–V2)

| Hạng mục tạm hoãn ở V1 | Thời điểm triển khai | Dự trù kinh phí (VNĐ) | Lý do tạm hoãn ở V1 |
| :--- | :--- | :---: | :--- |
| **UAV vật lý (tải trọng ≥ 800 g)** | Giai đoạn 3 (hoặc mượn/thuê từ đối tác/CLB có giấy phép bay) | `25.000.000 – 45.000.000` *(hoặc thuê theo buổi ~2–3 triệu)* | Chưa cần bay thực tế để chứng minh kiến trúc 5G + AI ở V1 |
| **Camera nhiệt vật lý (LWIR)** | Giai đoạn 3 (FLIR Lepton 3.5 / Boson hoặc UAV có sẵn camera nhiệt) | `7.500.000 – 18.000.000` | V1 đã có chế độ mô phỏng FLIR & tái tạo nhiệt từ gói Text `C5` |
| **PCB nguồn chống rung & Vỏ chống nước IP67** | Giai đoạn 3 (khi thí điểm thực địa dưới mưa) | `2.500.000 – 4.000.000` | Chỉ thiết kế cơ khí sau khi khóa cứng linh kiện V2 |

---

## 3. Lộ Trình Kiểm Chứng 30–60–90 Ngày (Từ Top 20 → Chung Kết)

1. **Ngày 01–30 (Chuẩn bị Bán kết — Mở rộng 5G SA Lab & Prototype Raspberry Pi):**
   - Nâng cụm 15 container `Open5GS + UERANSIM` lên kịch bản **đa UE cạnh tranh thực** (1 UE cứu hộ `5QI=70` + nhiều UE dân sự `5QI=9` chạy đồng thời qua cùng `UPF`).
   - Đóng gói `EdgeVisionEngine` + `AdaptiveController` lên Raspberry Pi 5 + Modem 5G Dual-Band (`n78/n41/n28`), đo kiểm E2E latency & tiêu thụ điện thực tế.
2. **Ngày 31–60 (Thử nghiệm AI & Định vị thực tế):**
   - Tinh chỉnh thêm tập dữ liệu bão lũ Việt Nam trên model `YOLO11-SAR INT8 (3.01 MB)` với cơ chế lát cắt (tiling) cho mục tiêu nhỏ trên mái nhà/mặt nước.
   - Hiệu chuẩn phép chiếu `GeoProjector` bằng dữ liệu bay có log GPS/gimbal thật để giảm bán kính sai số định vị `CEP < 8 m`.
3. **Ngày 61–90 (Hướng tới Chung kết & Kết nối Nhà mạng):**
   - Đề xuất Ban Tổ chức REV WIC 2026 kết nối **Sandbox GSMA Open Gateway / CAMARA QoD** của Viettel, VNPT hoặc MobiFone để thử nghiệm API `POST /qod/v0/sessions` trên hạ tầng thử nghiệm nhà mạng.
   - Phối hợp Ban Chỉ huy PCTT&TKCN cấp huyện thí điểm có kiểm soát (gắn hộp biên trên xuồng cứu hộ / điểm cao, tuyệt đối tuân thủ giấy phép bay & tần số).

---

## 4. Ma Trận Quản Trị Rủi Ro & Biện Pháp Giảm Thiểu

| Nhóm rủi ro | Mô tả rủi ro thực tế | Mức độ | Biện pháp giảm thiểu đã tích hợp trong thiết kế |
| :--- | :--- | :---: | :--- |
| **Hạ tầng mạng** | Trạm khu vực bão lũ mới chỉ là 5G NSA hoặc 4G, chưa mở CAMARA QoD / Network Slicing. | Cao | Hệ thống tự động lùi về **`C4 (4G ROI Q30)`** và **`C5 (Text 0.55 KB → Dựng hình Nhiệt/3D)`** hoạt động độc lập hoàn toàn với lõi mạng. |
| **Mất điện diện rộng** | Toàn bộ trạm BTS trong xã mất điện, không có sóng ở hẻm núi sâu. | Cao | Tương thích xe phát sóng lưu động **COW 5G/4G** và chế độ **`C6 Store-and-Forward`** lưu đệm cục bộ + tự đẩy **Pre-Drop Report** ngay trước khi mất sóng. |
| **Sai sót AI (FP/FN)** | AI bỏ sót người quá nhỏ hoặc báo nhầm vật nổi/áo màu cam là người. | Trung bình | Triển khai **2 hồ sơ AI theo độ cao bay** (`COCO` góc xiên + `YOLO11-SAR` bay cao), quy trình **Human-in-the-Loop** hiển thị ảnh cắt ROI + độ tin cậy cho chỉ huy duyệt, và luôn giữ nhánh xem luồng gốc. |
| **Quyền riêng tư & An toàn** | Rò rỉ hình ảnh cá nhân nạn nhân hoặc giả mạo tọa độ SOS (GPS spoofing). | Trung bình | Tự động che mờ mặt bằng Gaussian Blur tại biên trên **mọi nguồn ảnh** (Nghị định 13/2023/NĐ-CP) + xác thực vị trí qua **CAMARA Location Verification** + mã hóa gói tin. |
| **Pháp lý tần số & bay** | Phát sóng thử nghiệm trái phép hoặc bay UAV không phép. | Bắt buộc | V1–V2 vận hành 100% trong mạng lõi ảo cô lập `PLMN 999-70` (zero RF emission); mọi thử nghiệm ngoài trời chỉ dùng thiết bị thương mại hợp chuẩn và có giấy phép theo quy định. |
