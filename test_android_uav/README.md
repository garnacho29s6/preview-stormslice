# Thư Mục Kiểm Thử Thực Địa Android & Video UAV (`test_android_uav/`)

Thư mục độc lập phục vụ kiểm thử **StormSlice-5G** bằng **điện thoại Android thật** (dùng trực tiếp **Camera sau + IP thật + GPS thật + La bàn/Góc nghiêng**) hoặc **Video mẫu UAV (`.mp4`)** để:
1. Nhận diện người / xuồng / phương tiện bằng **YOLO11n COCO** hoặc **YOLO11-SAR 3 lớp / INT8** (kèm che mặt tự động theo **Nghị định 13/2023/NĐ-CP**).
2. Đo **khoảng cách từ UAV (điện thoại) tới từng người** (khoảng cách xiên 3D `slant_distance_m`, khoảng cách mặt đất `ground_distance_m`, và khoảng cách thị giác `visual_distance_m`).
3. Tính **tọa độ WGS-84 ước lượng của từng người (`±CEP`)** và **đối chiếu sai số thực tế (Haversine, mét)** với điểm tọa độ chuẩn đặt trên bản đồ vệ tinh Leaflet + xác thực qua **CAMARA Location Verification**.
4. Xuất toàn bộ nhật ký kiểm thử sang file `.CSV` để đưa trực tiếp vào báo cáo thực nghiệm.

---

## Cách 1 — Kết Nối Điện Thoại Android Qua Wi-Fi / Phát Hotspot (Nhanh nhất, không cần cài app)

1. Cho laptop và điện thoại Android kết nối **cùng Wi-Fi** (hoặc bật điểm phát sóng di động trên Android cho laptop bắt).
2. Mở PowerShell tại `d:\01.Hackathon\stormslice-5g\test_android_uav` và chạy:
   ```powershell
   .\start_android_test.ps1
   ```
   *(Script tự dùng OpenSSL tạo chứng chỉ HTTPS nội bộ theo đúng IP Wi-Fi của laptop để Chrome trên Android cấp quyền Camera & GPS.)*
3. Trên **laptop**, mở trình duyệt vào `https://127.0.0.1:8766/` (chọn *Nâng cao → Tiếp tục*).
4. Trên **điện thoại Android**, mở Chrome vào đường dẫn **`ANDROID WI-FI`** in trên màn hình (ví dụ `https://192.178.4.101:8766/mobile`), chọn *Nâng cao → Tiếp tục*, cấp quyền **Camera & Vị trí (GPS)**, rồi bấm **`BẮT ĐẦU PHÁT UAV`**.

> **Lưu ý Windows Firewall:** Nếu điện thoại không truy cập được qua Wi-Fi, chạy 1 lần lệnh mở cổng 8766 trong PowerShell (Run as Administrator):
> ```powershell
> New-NetFirewallRule -DisplayName "StormSlice Android Test 8766" -Direction Inbound -Protocol TCP -LocalPort 8766 -Action Allow
> ```

---

## Cách 2 — Cắm Cáp USB Trực Tiếp (0 cảnh báo SSL, đọc thêm IP/Pin/GPS phần cứng qua ADB)

1. Trên điện thoại Android: bật **Tùy chọn nhà phát triển (Developer Options)** → bật **Gỡ lỗi USB (USB Debugging)** → cắm cáp USB vào laptop và bấm *Cho phép*.
2. Nếu máy chưa có `adb`, tải nhanh bằng 1 lệnh (~6 MB từ Google):
   ```powershell
   .\install_adb.ps1
   ```
3. Khởi chạy chế độ USB:
   ```powershell
   .\start_android_test.ps1 -Usb
   ```
4. Trên **laptop** mở `http://127.0.0.1:8766/`, trên **Chrome Android** mở `http://127.0.0.1:8766/mobile` và bấm **`BẮT ĐẦU PHÁT UAV`**.

---

## Cách 3 — Dùng App *IP Webcam* Android Hoặc Chạy Video Mẫu UAV (`.mp4`)

- **App IP Webcam (Android):** Bật server trong app *IP Webcam* trên điện thoại → nhập `http://<IP-điện-thoại>:8080/video` vào ô **IP Webcam** ở cột trái trên Console laptop rồi bấm **`Nối`**.
- **Video mẫu UAV (`.mp4`):**
  - Bấm **`Chạy Video UAV Mẫu`** để chạy ngay video lũ tích hợp sẵn (`assets/scenes/flood_uav_demo.mp4`), **HOẶC**
  - Bấm **`Mở Video .MP4...`** để chọn bất kỳ video UAV bão lũ nào trên máy (hoặc chép sẵn các file `.mp4` vào thư mục `test_android_uav/sample_videos/`).

---

## Cách Kiểm Thử Khoảng Cách & Đối Chiếu Tọa Độ Thực Tế

1. **Test nhanh trong phòng / tại bàn:** Nhập độ cao máy **`1.6 m`** (tầm mắt) — hệ thống tự dùng công thức **ước lượng thị giác Pinhole (`OPTICAL_HEIGHT_PLUS_COMPASS`)** kết hợp la bàn điện thoại để đo khoảng cách người đứng trước camera (`2–15 m`) và chiếu tọa độ lên bản đồ.
2. **Test mô phỏng UAV từ tầng cao (tầng 3–5):** Mang điện thoại ra ban công/tầng cao, nhập đúng **độ cao tầng (VD `15 m`)** và hướng camera chúc xuống sân (`pitch ≈ -30° đến -60°`) — hệ thống tự chuyển sang **Chiếu mặt đất 3D (`GROUND_PLANE_PROJECTION`)** giống UAV bay thật!
3. **Đo sai số đối chiếu (Ground Truth):** Click trực tiếp lên vị trí thật của người đang đứng trên bản đồ vệ tinh Leaflet (hoặc nhập `Ref Lat / Ref Lon` rồi bấm **`Đặt điểm đối chiếu`**) → cột **`Sai số đối chiếu`** sẽ hiển thị sai lệch thực tế tính bằng **mét** theo thời gian thực. Bấm **`Xuất CSV Nhật ký`** để lưu toàn bộ số liệu đo.
