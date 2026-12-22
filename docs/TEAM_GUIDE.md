# Hướng Dẫn & Phân Công Nhóm 3 Người — Dự Án StormSlice-5G (REV WIC 2026)

> Tài liệu này giúp cả 3 anh em nắm rõ **dự án đang làm gì**, **tiến độ hiện tại đã xong tới đâu**, **còn bao nhiêu ngày tới hạn nộp**, **cách chạy thử ngay trên máy**, và **phân chia công việc cụ thể cho từng người**.

---

## 1. Dự án giải quyết bài toán gì? (Tóm tắt 1 phút)

Khi bão lũ lớn xảy ra (như bão Yagi), hàng nghìn trạm phát sóng mất điện/gãy đổ; người dân dồn sang số ít trạm còn sống khiến mạng 4G/5G bị nghẽn cứng chiều tải lên (**Uplink**). Drone (UAV) bay tìm người mắc kẹt **không thể truyền video HD về trung tâm**, vì truyền video nặng sẽ vỡ hình, đứng máy, mất dấu nạn nhân trong "giờ vàng".

**StormSlice-5G** giải quyết bằng 2 lớp kết hợp:
1. **Lớp Mạng 5G (`CAMARA QoD` + `Open5GS` + `tc/netem`):** Tự động xin cấp luồng ưu tiên băng thông 5G cho UAV cứu hộ (vẫn chừa kênh bảo vệ 99.96% tin nhắn SOS của người dân). Nếu sóng yếu dần từ `C1` → `C6`, hệ thống tự động hạ tải theo **6 nấc thích ứng**:
   - **Mạng tốt (`C1–C2`):** Truyền khung hình nét / vùng ưu tiên chất lượng cao.
   - **Mạng yếu (`C3–C4`):** Chỉ cắt và gửi ảnh nhỏ đúng vùng có người/xuồng (`WebP ROI`) + tự động làm mờ mặt bảo vệ quyền riêng tư theo Nghị định 13/2023.
   - **Mạng sắp sập (`C5`):** AI quét ảnh rồi chỉ gửi **gói văn bản/vector siêu nhẹ (`< 1.2 KB`)** về máy chủ để tự dựng lại cảnh bản đồ Nhiệt / mô hình 3D trực quan.
   - **Mất sóng hoàn toàn (`C6`):** Chốt báo cáo khẩn trước khi đứt sóng (`Pre-Drop Report`) và lưu đệm trên thiết bị (`Store-and-Forward`), có sóng lại tự động gửi bù.
2. **Lớp AI & Định vị trên UAV:** Nhận diện **người mắc kẹt, xuồng cứu hộ, phương tiện**, tính khoảng cách từ UAV tới mục tiêu và chiếu thẳng ra tọa độ GPS (`lat/lon` + bán kính sai số `CEP`) trên bản đồ vệ tinh.

---

## 2. Lộ trình Giải đấu & Đếm ngược Hạn nộp (Cập nhật ngày `05/12/2026`)

- **Tên cuộc thi:** Thách thức Đổi mới sáng tạo Ứng dụng Công nghệ Vô tuyến (**REV WIC 2026**) — Chủ đề: *Ứng dụng công nghệ 5G* (Hội Vô tuyến - Điện tử Việt Nam tổ chức; Bộ KH&CN & Cục Tần số bảo trợ; Viettel, Huawei, VNPT, MobiFone, Nokia tài trợ).
- **Cơ cấu giải thưởng:** Giải Nhất **20 triệu VNĐ**, 2 Giải Nhì **10 triệu VNĐ**, 3 Giải Ba **6 triệu VNĐ**, 4 Giải KK **3 triệu VNĐ** + 5 Giải phụ **1 triệu VNĐ**.

| Vòng thi | Hạn chót / Ngày thi | Quỹ thời gian (từ `05/12/2026`) | Sản phẩm cần nộp / Trình diễn |
| :--- | :---: | :---: | :--- |
| **Vòng 1 — Sơ loại** *(Quan trọng nhất hiện tại)* | **`31/12/2026`** | **Còn 26 ngày** *(Mục tiêu chốt xong nội bộ: `28/12`)* | Nộp online: Đơn đăng ký `WIC-01` + Thuyết minh ý tưởng `WIC-02` (**tối đa 05 trang**) + Link GitHub & Video Demo `2p30s` (ăn trọn điểm cộng PoC). |
| *Công bố Top 20 & Cố vấn chuyên gia* | `11/01/2027` – `26/02/2027` | Sau Vòng 1 | Làm việc trực tiếp cùng mentor chuyên gia từ nhà mạng & hãng công nghệ. |
| **Vòng 2 — Bán kết (Online)** | **`27/02/2027`** | Còn ~84 ngày | Báo cáo kỹ thuật sâu `WIC-03` + Bảo vệ & Demo trực tuyến. |
| **Vòng 3 — Chung kết (Offline Hà Nội)** | **`27/03/2027`** | Còn ~112 ngày | Báo cáo `WIC-04` + Demo trực tiếp tại Cục Tần số (10 phút trình bày + 5 phút hỏi đáp). |

---

## 3. Tiến độ Dự án Hiện tại (Đã đạt ~75–80% khối lượng Vòng 1)

### Phần ĐÃ LÀM XONG (Chạy thật ổn định, `23/23` bài kiểm thử tự động PASS):
- [x] **Khung hệ thống `v2.3` & Lõi Mạng 5G:** Đã dựng xong cụm 15 container `Open5GS + UERANSIM` trên WSL2, tích hợp 3 API chuẩn `GSMA CAMARA`, thuật toán chuyển nấc tự động `C1–C6`, `Pre-Drop Report`, nén ảnh `WebP ROI` và che mặt NĐ 13/2023.
- [x] **Dashboard điều hành & 2 Công cụ Test độc lập:**
  - Giao diện bản đồ vệ tinh trung tâm (`app/` & `web/`).
  - Công cụ kết nối **Điện thoại Android thật** (`test_android_uav/`): lấy Camera live + IP + GPS + góc nghiêng/la bàn để tính khoảng cách & chiếu tọa độ mục tiêu lên bản đồ.
  - Công cụ **So sánh 4 mô hình AI cạnh nhau** (`test_pretrained_uav/`): đọ sức trực quan giữa `VisDrone YOLO26s 1344px + COCO Boats`, `SeaDronesSee`, `SAHI Fusion`...
- [x] **Chuẩn bị sẵn Pipeline Train AI V3:** Đã dọn các bản model nháp cũ (`V1`, `V2`) sang kho riêng `model_archive/`, chuẩn bị xong notebook Google Colab **V3** (gộp dữ liệu bão lũ Việt Nam 3 miền + Indonesia/Đông Nam Á + AFO + VisDrone).
- [x] **Bản nháp Hồ sơ Vòng 1:** Đã dựng sẵn sườn nội dung, biểu đồ 300-DPI và bảng đo kiểm cho `WIC-01`, `WIC-02` (5 trang), bảng dự trù linh kiện (`BOM`), bộ câu hỏi khảo sát và kịch bản quay video `2p30s`.

### Phần ĐANG LÀM & CẦN HOÀN THIỆN NỐT (20–25% còn lại trong 26 ngày tới):
- [ ] **1. Chốt Model AI nhận diện thực chiến:** Hoàn tất train bản `V3` (VN + Indo/ASEAN) và tối ưu tốc độ kênh model hợp nhất (`VisDrone 1344px + COCO Boats`), chọn bản bắt người/thuyền từ xa chuẩn nhất, ít nhận nhầm nhất để cắm chính thức vào hệ thống.
- [ ] **2. Nâng cấp tính năng `C5: Vector Text → Dựng cảnh 3D`:** Cải tiến màn hình dựng cảnh 3D khi mạng yếu từ dạng khối hộp đơn giản hiện tại lên sa bàn 3D trực quan, giàu thông tin ngữ cảnh hơn.
- [ ] **3. Bổ sung tính năng ứng dụng thực tế & Đo kiểm ngoài trời:** Làm thêm cảnh báo tự động cho đội cứu hộ (Telegram Bot kèm link Google Maps), cầm điện thoại test thực địa ngoài trời để tinh chỉnh sai số khoảng cách/GPS và quay video thực tế.
- [ ] **4. Chốt Hồ sơ con người, Khảo sát thực tế & Dựng Video Demo:** Mời Giảng viên hướng dẫn, điền thông tin đội vào `WIC-01`, lấy 3–5 ý kiến khảo sát người dùng thật đưa vào `WIC-02`, dựng hoàn chỉnh video thuyết minh `2p30s`.

---

## 4. Phân chia Công việc Chi tiết cho Nhóm 3 Người

### Nguyên tắc phối hợp chung: **"Bàn chung → 1 người dựng chính → 2 người cùng test & chỉnh"**
- Trước mỗi tính năng, anh em trao đổi nhanh cách làm rồi **1 người code/triển khai chính** trên nhánh hoặc kênh test riêng.
- Khi lên hình xong, **2 người còn lại nhảy vào kiểm tra & góp ý chỉnh sửa**:
  - **Nguyễn Ngọc Tân (Đội trưởng) & Nguyễn Văn Hùng** rà chéo về thuật toán, tốc độ xử lý, mạng và độ chính xác.
  - **Nguyễn Tuấn Tú** rà dưới góc độ ứng dụng thực tế hiện trường, giao diện trực quan và kiểm thử bắt lỗi ngoài đời.

---

### A. Nguyễn Ngọc Tân (Đội trưởng) & Nguyễn Văn Hùng — Nhóm Kỹ thuật Lõi (AI, Text-to-3D, Mạng 5G & Định vị)

| Mảng kỹ thuật lõi | Người dựng chính | Đầu việc cụ thể & Phối hợp chỉnh chéo | File / Thư mục làm việc |
| :--- | :--- | :--- | :--- |
| **1. Huấn luyện AI YOLO SAR & Kênh hợp nhất Model** | **Nguyễn Ngọc Tân cầm trịch** *(Hùng cùng test & tối ưu tốc độ)* | - **Tân:** Chạy train bản **V3 (VN + Indo/ASEAN, `imgsz=960`)** trên Colab Pro và quản lý kênh đối chứng với bản hợp nhất mã nguồn mở (`VisDrone 1344px + COCO Boats`).<br>- **Hùng:** Kéo các bản model về test chéo trên tập ảnh khó, tinh chỉnh ngưỡng `conf/NMS` và tối ưu ONNX INT8/FP16 để hạ độ trễ từ `~900ms` xuống chạy mượt thời gian thực. | `training/StormSlice5G_ColabPro_YOLO11_SAR_ASEAN_v3.ipynb`<br>`test_pretrained_uav/`<br>`scripts/import_trained_model.py` |
| **2. AI Quét ảnh → Vector Text → Dựng cảnh 3D (`C5`)** | **Nguyễn Văn Hùng cầm trịch** *(Tân cùng thiết kế & tích hợp)* | - **Hùng:** Nghiên cứu và nâng cấp module quét ảnh xuất ra gói vector text siêu nhẹ (`< 1.2 KB`: tọa độ mục tiêu, người/thuyền, mái nhà, vùng nước ngập, độ cao ước lượng) để máy chủ dựng lại cảnh 3D sinh động (Three.js / Isometric nâng cao thay cho bản khối hộp thô hiện tại).<br>- **Tân:** Chốt chuẩn JSON với tầng mạng `C5` và cùng Hùng tối ưu hiển thị mượt trên Dashboard. | `core/edge_vision.py`<br>`web/index.html` |
| **3. Mạng 5G (`CAMARA QoD` + `Open5GS`), Dashboard `v2.3` & Định vị GPS** | **Nguyễn Ngọc Tân dựng khung** *(Hùng cùng bàn kịch bản & tinh chỉnh)* | - **Tân:** Giữ ổn định cụm Lab 5G WSL2, cổng `CAMARA QoD` và Dashboard điều hành trung tâm.<br>- **Cả hai cùng chỉnh:** Ngưỡng tự động chuyển bậc `C1 → C6` và công thức tính khoảng cách/chiếu tọa độ GPS từ góc nghiêng camera + la bàn điện thoại (`localization.py`) để giảm tối đa sai số `CEP`. | `core/camara_gateway.py`<br>`core/nr_phy_mac.py`<br>`infra/open5gs-lab/`<br>`test_android_uav/localization.py` |

---

### B. Nguyễn Tuấn Tú — Nhóm Công nghệ Ứng dụng Thực tế, Kiểm thử Hiện trường & Hồ sơ Giải đấu

Tập trung vào các tính năng **dễ code, thiết thực ngay ngoài hiện trường cứu hộ** và hoàn thiện bộ mặt sản phẩm đi thi:

1. **Làm tính năng Bot Cảnh báo Cứu hộ tự động (Telegram Bot + Google Maps) *(Dễ làm, cực thực tế)*:**
   - Viết 1 module Python gọn nhẹ gọi `Telegram Bot API`: ngay khi hệ thống phát hiện người mắc kẹt, tự động bắn tin nhắn về điện thoại đội xuồng cứu hộ gồm **Ảnh cắt vùng có nạn nhân + Khoảng cách + Link bấm mở thẳng Google Maps chỉ đường tới tọa độ đó**.
   - Dễ thực hiện nhưng khi demo trực tiếp trên điện thoại lúc bảo vệ sẽ tạo hiệu ứng thực tế rất mạnh.
2. **Chạy Đo đạc Thực địa ngoài trời bằng Điện thoại Android (`Field Test`):**
   - Chạy công cụ `test_android_uav/start_android_test.ps1`, cầm điện thoại lên tầng cao/ban công hoặc sân rộng quay thử mục tiêu thật ở các cự ly `10m – 20m – 30m`, chấm tọa độ thật trên bản đồ và bấm **"Xuất CSV Nhật ký"**.
   - Vừa thu được **video quay thực tế ngoài trời**, vừa lấy bảng số liệu thật cập nhật vào `docs/UAV_FIELD_VALIDATION.md` và báo lại chỗ lệch để Tân + Hùng chỉnh công thức.
3. **Sưu tầm dữ liệu bão lũ thực tế & Kiểm thử bắt lỗi AI (`QA thực chiến`):**
   - Tìm thêm ảnh/video flycam bão lũ thực tế tại Việt Nam bỏ vào `AnhMau/`, chạy thử trên `test_pretrained_uav/` để ghi nhận những ca AI còn bắt sót người ở xa hoặc nhận nhầm vật thể → chuyển cho Tân bổ sung vào tập train.
4. **Chỉnh sửa Giao diện Web trực quan (HTML/CSS nhẹ):**
   - Đóng vai người dùng/giám khảo lần đầu mở `web/index.html`: góp ý và chỉnh lại nhãn tiếng Việt, chú thích màu sắc, bố cục hiển thị trên màn hình laptop/máy chiếu cho rõ ràng, dễ hiểu nhất.
5. **Thủ tục Đội thi, Mời GVHD, Khảo sát thực tế, Hồ sơ `WIC-01/02` & Dựng Video Demo `2p30s`:**
   - Gom thông tin cá nhân 3 thành viên + cùng nhóm liên hệ mời **01 Giảng viên hướng dẫn** điền vào `submission/WIC-01-Registration-Draft.md`.
   - Khảo giá linh kiện thực tế tại VN cho bảng `docs/HARDWARE_ROADMAP_AND_BOM.md` và thực hiện 3–5 khảo sát người dùng nhanh theo bộ câu hỏi có sẵn `docs/USER_VALIDATION_INTERVIEW_KIT.md`.
   - Cắt ghép + lồng tiếng **Video Demo 2 phút 30 giây** theo kịch bản `submission/DEMO_VIDEO_SCRIPT_2M30S.md` và tổng hợp bộ câu hỏi Q&A để cả nhóm ôn trước vòng bảo vệ.

---

### Lộ trình chốt việc từ nay đến hạn `31/12/2026` (Chia làm 3 chặng gọn nhẹ)

- **Chặng 1 (`06/12 – 18/12` — Vừa ôn thi học kỳ vừa túc tắc chuẩn bị):**
  - **Tân & Hùng:** Chạy xong lượt train `V3` + phác thảo xong bản dựng `C5 Text-to-3D` mới trên nhánh test.
  - **Tú:** Đọc tài liệu này + `conversation.md` để nắm luồng hệ thống, bật chạy thử app trên máy cá nhân, chốt danh sách thông tin đội (`WIC-01`) & liên hệ GVHD.
- **Chặng 2 (`19/12 – 26/12` — Thi xong, tập trung lắp ghép & ra hiện trường):**
  - Ghép model AI ngon nhất + màn hình 3D mới của Hùng + Bot cảnh báo Telegram của Tú vào Dashboard chính.
  - Cầm điện thoại ra ngoài trời quay clip thực địa + xuất log CSV; Tú gom xong khảo sát người dùng và cập nhật số liệu mới nhất vào `WIC-02`.
- **Chặng 3 (`27/12 – 30/12` — Đóng gói & Nộp bài sớm):**
  - Dựng xong Video Demo `2p30s`, chạy `python scripts/export_docx.py` xuất file Word/PDF chuẩn tối đa 05 trang, cả 3 anh em rà lại lần cuối và nộp lên cổng `revwic.vn` trước ngày `31/12/2026`.

---

## 5. Cấu trúc thư mục & Lệnh chạy thử nhanh trên máy (Windows PowerShell)

```text
stormslice-5g/
├── app/ & web/                 # Ứng dụng chính (FastAPI + Dashboard giao diện web)
├── core/                       # "Bộ não" hệ thống: AI nhận diện, nén ROI, C1-C6, C5 3D, chiếu GPS, cầu nối 5G
├── infra/open5gs-lab/          # Lab mạng lõi 5G thật (15 container Open5GS + UERANSIM chạy trên WSL2)
├── training/                   # Notebook Google Colab Pro để train AI (V1, V2, V3 ASEAN+VN)
├── assets/models/              # Model AI đang cắm vào app chính
├── model_archive/              # Kho lưu trữ model tự train cũ (V1, V2, round03)
├── test_android_uav/           # Công cụ test thực địa bằng điện thoại Android thật (Camera + IP + GPS + la bàn)
├── test_pretrained_uav/        # Sandbox chạy thử & so sánh 4 model mã nguồn mở (VisDrone 1344px, SeaDronesSee...)
├── AnhMau/                     # Bộ ảnh & video bão lũ thực tế để team test AI
├── docs/                       # Tài liệu kiến trúc 5G, bảng BOM phần cứng, khảo sát người dùng, kiểm chứng thực địa
├── submission/                 # Hồ sơ nộp bài (WIC-01, WIC-02, bảng CSV benchmark, kịch bản video 2p30s)
├── conversation.md             # Toàn bộ lịch sử trao đổi thiết kế & xây dựng dự án từ đầu tới hiện tại
└── tests/                      # 23 bài kiểm thử tự động (pytest)
```

### Các lệnh bật chạy ngay:
1. **Chạy Dashboard chính của dự án:**
   ```powershell
   cd d:\01.Hackathon\stormslice-5g
   .\start_all.ps1
   ```
   *(Hoặc chạy `python -m uvicorn app.main:app --port 8000` rồi mở `http://127.0.0.1:8000`).*

2. **Chạy công cụ đo đạc thực địa với Điện thoại Android (chung Wi-Fi hoặc cáp USB):**
   ```powershell
   cd d:\01.Hackathon\stormslice-5g\test_android_uav
   .\start_android_test.ps1
   ```
   - Laptop mở bản đồ & bảng đo khoảng cách: `https://127.0.0.1:8765` (hoặc cổng hiển thị trên terminal).
   - Điện thoại mở trình duyệt gửi Camera + GPS về: `https://<IP-LAPTOP>:8765/mobile`.

3. **Chạy Sandbox so sánh 4 mô hình AI mã nguồn mở:**
   ```powershell
   cd d:\01.Hackathon\stormslice-5g\test_pretrained_uav
   .\start_pretrained_test.ps1
   ```
   - Mở `http://127.0.0.1:8767` (tự động tải model trong ~10 giây ở lần chạy đầu tiên).

4. **Kiểm tra toàn bộ code không bị lỗi sau khi chỉnh sửa:**
   ```powershell
   cd d:\01.Hackathon\stormslice-5g
   python -m pytest -v
   ```

---

## 6. Lưu ý nhỏ khi làm việc nhóm trên GitHub
- Repo GitHub: `https://github.com/ronaldobp223/stormslice-5g` (nhánh chính `main`; tính năng đang thử nghiệm nên tạo nhánh riêng hoặc kênh test riêng rồi gộp vào sau).
- Các file model mã nguồn mở nặng (`test_pretrained_uav/models/*.onnx`) đã được đưa vào `.gitignore` — ai mới kéo code về chỉ cần chạy `.\start_pretrained_test.ps1` là máy tự tải đầy đủ.
- Trước khi push code mới, nhớ chạy `git pull --rebase origin main` và `python -m pytest -v` để đảm bảo cả `23/23` bài test vẫn xanh.
