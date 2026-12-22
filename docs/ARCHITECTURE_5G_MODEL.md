# StormSlice-5G — Mô Hình Kỹ Thuật 5G, CAMARA QoD & Edge Semantic Fallback

## 1. Bài Toán Cốt Lõi: "Nghịch Lý Nghẽn Mạng Khi Roaming Thảm Họa"
- **Dữ liệu thực chứng tại Việt Nam (Cục Viễn thông — Bão Yagi 09/2024):**
  - **6.285 trạm BTS** mất liên lạc do mất điện diện rộng; **27 cột ăng-ten** gãy đổ; 19 tuyến cáp quang liên tỉnh/nội tỉnh bị đứt.
  - Ba nhà mạng **Viettel, VNPT, MobiFone** kích hoạt **Roaming chia sẻ sóng khẩn cấp miễn phí**. Hệ quả tất yếu về mặt vô tuyến: toàn bộ thuê bao của cả 3 mạng trong bán kính $3–8\text{ km}$ dồn tải vào **1 trạm BTS còn sống (hoặc xe phát sóng lưu động COW)**.
  - Trên kênh vô tuyến *Best-Effort (`5QI=9`)*, hàng trăm luồng gọi video/livestream hoảng loạn chiếm trọn khối tài nguyên vô tuyến chiều lên (**Uplink PRB > 98%**), làm tê liệt luồng video trinh sát của UAV/xuồng cứu hộ tìm người mắc kẹt trên mái nhà và điểm sạt lở.

## 2. Mô Hình Kênh Vô Tuyến Đa Tầng (Theo Quy Hoạch Cục Tần Số Vô Tuyến Điện)

| Thông số kỹ thuật | Tầng Cao Dung Lượng (`Band n41 / n78`) | Tầng Phủ Rộng Xuyên Bão (`Band n28`) | Mạng 4G Nghẽn (`LTE Band 3`) | Wi-Fi Hiện Trường (`802.11ax`) | LoRaWAN / NB-IoT |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Dải tần tại VN** | `2500–2600 MHz` (Viettel) / `3700–3800 MHz` (VNPT) | `700 MHz` (Viettel, VNPT — khối B1/B2) | `1800 MHz` | `2.4 / 5 GHz` (Unlicensed) | `920–923 MHz` / LTE In-band |
| **Độ rộng băng thông** | `100 MHz` TDD (`273 PRBs`, SCS 30kHz) | `10–20 MHz` FDD (`52–106 PRBs`, SCS 15kHz) | `20 MHz` FDD (`100 PRBs`) | `20–80 MHz` | `125 kHz` / `180 kHz` |
| **Bán kính phủ thực tế mưa bão** | $1.2 – 3.5\text{ km}$ (suy hao mưa/vật cản cao hơn ~12 dB) | **$5.0 – 12.0\text{ km}$** (xuyên mưa lớn $<0.01\text{ dB/km}$) | $2.0 – 4.5\text{ km}$ | $< 150\text{ m}$ (mất sóng ngoài trời) | $3.0 – 10.0\text{ km}$ |
| **Thông lượng Uplink khả dụng** | **$25 – 60\text{ Mbps/UE}$** (khi có QoD Slice) | $0.25 – 1.8\text{ Mbps/UE}$ ở rìa vùng phủ | $< 0.8\text{ Mbps}$ khi nghẽn Roaming | Rớt gói khi chuyển vùng $>300\text{ ms}$ | $0.3 – 60\text{ kbps}$ (Không gửi được ảnh/video) |
| **Độ trễ E2E tới Biên (MEC)** | **$14 – 24\text{ ms}$** (`5QI=70`, 5G SA + Local UPF) | $35 – 65\text{ ms}$ | $450 – 850\text{ ms}$ khi nghẽn hàng đợi | Không ổn định | $1.5 – 10\text{ s}$ |
| **Cơ chế ưu tiên thảm họa** | **5G SA Dynamic Slice + CAMARA QoD (`ARP=1`)** | Ưu tiên gói tin `Semantic Burst 15KB` & SOS | Best-effort (dễ sập khi quá tải) | CSMA/CA tranh chấp kênh | Không phù hợp luồng cứu hộ thị giác |

## 3. Luồng Tích Hợp Chuẩn GSMA Open Gateway / CAMARA `Quality-on-Demand (QoD)` API
Thay vì giả định mọi thiết bị tự động có sẵn Network Slicing trên mạng công cộng, **StormSlice-5G** tuân thủ đúng kiến trúc thương mại mà **Viettel, VNPT, MobiFone** đã ký kết triển khai cùng GSMA:
1. **Kích hoạt theo sự kiện khẩn cấp:** Sở Chỉ huy Cứu hộ xác thực danh tính thiết bị cứu nạn (UAV/Bodycam/Xuồng cứu hộ) và gọi `POST /qod/v0/sessions` với cấu hình `qosProfile: "QOS_MISSION_CRITICAL_SAR"` (tương ứng `5QI=70`, `ARP=1`, `GBR_UL=25Mbps`).
2. ** Ánh xạ vào Lõi 5G (3GPP TS 23.501 & TS 29.522):** API đi qua `NEF (Network Exposure Function)` tới `PCF (Policy Control Function)` để áp đặt luật PCC ưu tiên lên `SMF/UPF` (giao diện N4 PFCP), bảo đảm tối đa `40%` tài nguyên PRB chiều lên cho lực lượng cứu hộ, đồng thời điều tiết lưu lượng video giải trí dân sự (`5QI=9`) để giữ nguyên **99.9% tỉ lệ gửi thành công bản tin SOS/SMS khẩn cấp (`5QI=5/69`)** của người dân.

## 4. Cơ Chế Thích Ứng 6 Cấp `C1–C6` (Graceful Degradation) & Tiền Cứu Hộ Trước Khi Mất Sóng
- **C1 — 5G SA ổn định:** Video đầy đủ (`Full HD`, `183 MB/phút`, trễ `32.5 ms`, đúng hạn `99.4%`).
- **C2 — 5G nghẽn Roaming (`650 UE`):** Kích hoạt **CAMARA QoD (`5QI=70, ARP=1`) + WebP ROI động (`Q72`, `19.93 KB/frame`)** → giảm `97.5%` dữ liệu (`4.67 MB/phút`), chỉ tốn `18/273 PRB`, giữ độ trễ `16.2 ms`, đúng hạn `99.9%` và bảo toàn `99.96%` SOS dân sinh (`5QI=69`).
- **C3 — 5G băng thông thấp (`700 MHz Band n28`, `7.5 km` mưa lớn):** Chuyển giao mượt sang `700 MHz`, hạ WebP ROI xuống `Q48` (`10.01 KB`, `1.17 MB/phút`, trễ `42.0 ms`, đúng hạn `99.5%`, che mặt NĐ 13/2023).
- **C4 — Chỉ còn 4G LTE (`không QoD`):** Hạ ROI siêu nén `Q30` (`5.39 KB`) + Metadata vị trí (`0.32 MB/phút`, giữ Recall `90.0%`, đúng hạn `91.3%`).
- **C5 — Mạng cực yếu (`<80 kbps`, nguy cơ sập sóng):** Tự động chốt **Pre-Drop Summary Report (`<1.5 KB`)** tổng hợp toàn bộ mục tiêu từ đầu chuyến bay và chuyển sang chỉ gửi **gói Text `0.55 KB` (`568 bytes`, giảm `99.991%` BW)** để Dashboard dựng lại luồng ảnh dạng **nhiệt FLIR hoặc phối cảnh 3D Isometric** (`0.032 MB/phút`, đúng hạn `88.6%`).
- **C6 — Mất kết nối hoàn toàn (`>9.5 km` hẻm núi sâu):** Lưu cục bộ (*Store-and-Forward* `logs/offline_store_forward.jsonl`) và tự động đồng bộ bù ngay khi bắt lại búp sóng `700 MHz`.
