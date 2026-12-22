# StormSlice-5G — Full Source Bundle (20/12/2026)

Bản gộp đầy đủ từ source mới nhất đã gửi trong cuộc trò chuyện (v2.3), Live UAV v4, C5 Flood Awareness v2 và AI Bridge v3. Không cần giải nén thêm các bản vá cũ. Giữ nguyên bộ mô phỏng 5G, QoD, C1–C6, C5 baseline cũ, YOLO/SAR và các công cụ benchmark của đội.

## 1. Cài đặt và chạy

Giải nén ZIP vào thư mục mới, mở Terminal ngay trong thư mục `stormslice-5g-main`. Ưu tiên môi trường Python 3.12 đang chạy được của bạn. Nếu chưa có môi trường:

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python server.py
```

Windows PowerShell: dùng `py -3.12 -m venv .venv312`, sau đó `.\.venv312\Scripts\Activate.ps1`.
Nếu đã có venv chạy bản gốc thành công, dùng nó ngay, không cần cài lại. FFmpeg CLI cần có sẵn trong PATH nếu chạy benchmark mã hóa video; Docker/WSL2 chỉ cần khi chạy cụm 5G ảo. Không cần Docker để chạy web, live camera LAN hay C5 Scene Lab.

| Chức năng | Địa chỉ |
|---|---|
| Dashboard và mô phỏng 5G gốc | http://127.0.0.1:8765/ hoặc /lab |
| Command Center v4 | http://127.0.0.1:8765/command |
| UAV mobile | http://127.0.0.1:8765/uav (camera trên điện thoại cần HTTPS) |
| C5 Scene Lab — vector, 2.5D, flood awareness | http://127.0.0.1:8765/c5/ |
| Swagger CAMARA và API | http://127.0.0.1:8765/docs |

## 2. Demo điện thoại làm UAV

Dùng chứng chỉ HTTPS đang hoạt động và được điện thoại tin cậy của bạn (không có khóa riêng trong ZIP). Dừng server HTTP trước rồi chạy:

```bash
python server.py --host 0.0.0.0 --port 8765 --cert cert.pem --key key.pem
```

Mac: `ipconfig getifaddr en0` để tìm IP Wi-Fi (nếu trống, kiểm tra giao diện mạng thực tế).
Trên máy tính vào `https://<IP-Mac>:8765/command`, điện thoại cùng Wi-Fi vào `https://<IP-Mac>:8765/uav`. Chứng chỉ cần khớp địa chỉ đó. Bật GPS, kiểm tra ACK, rồi bật camera. Chọn LAN lúc đầu; thử 5–10 FPS, 960px nếu laptop Intel chậm. GPS có lựa chọn chu kỳ 5/10/30/60 giây theo UI. Sau đó chọn profile mạng yếu/mất mạng mô phỏng. Profile Theo Engineering Lab lấy dữ liệu từ lần gọi /api/simulate mới nhất (mở Lab và chạy mô phỏng).

Chỉ dùng trong LAN tin cậy; chưa có xác thực, chưa phải triển khai cứu hộ thật. Camera gửi JPEG vào laptop, laptop mới chạy AI; giới hạn đường truyền là mô phỏng tầng ứng dụng, không phải RF/5G thật.

## 3. Demo C5 trên cùng server HTTP

Mở /c5/ trên server HTTP chính. Bốn ngân sách 1200/600/300/160 byte có sẵn fixture tổng hợp. Để kiểm tra receiver, ở terminal khác:

```bash
curl -H 'Content-Type: application/json' --data-binary @web/c5/sample-1200.json http://127.0.0.1:8765/api/scene
```

Bấm **Nhận từ server**. Muốn AI nhận diện từ ảnh thật bằng YOLO có sẵn:

```bash
python scripts/c5_edge_scan.py --image AnhMau/Bao-Lu-Thanh-Hoa.jpg --objects-only --server http://127.0.0.1:8765/api/scene
```

Video (chỉ YOLO, không dựng địa hình giả):

```bash
python scripts/c5_edge_scan.py --video "AnhMau/Recording 2026-12-05 181020.mp4" --objects-only --fps 1 --budget 600 --server http://127.0.0.1:8765/api/scene
```

Nếu thích chạy C5 độc lập, dùng `python scripts/c5_scene_lab.py` và mở cổng 8770; scanner mặc định gửi 8770 khi bỏ --server. Để gửi packet tới HTTPS main, sử dụng URL HTTPS và chứng chỉ được môi trường Python tin cậy.

## 4. Train segmentation

Trong `training/StormSlice_C5_SegFormer_FloodNet.ipynb`: import vào Kaggle, bật GPU T4, thêm đúng FloodNet-Supervised indexed masks, chạy smoke rồi full training. Đọc `docs/C5_AI_QUICKSTART.md`. Tải model ZIP output, giải nén tại root; sau đó bỏ --objects-only. **Chưa có model SegFormer được train sẵn;** model YOLO/SAR trong source gốc đã được giữ đầy đủ.

C5 v2 là sandbox AI riêng, dùng cùng server/receiver nhưng chưa thay C5 baseline trong bộ điều khiển C1–C6 hay tự nhận live camera điện thoại. AI hiện chỉ nhận diện đối tượng và (khi có segmentation) vùng nghi có tiếp xúc nước, không đo độ sâu thực tế hoặc mức ngập người đã xác minh. Dữ liệu mẫu có độ sâu/độ cao tổng hợp, có nhãn minh họa.

## 5. Cấu trúc

- `app/`, `core/`, `web/`: FastAPI, 5G, YOLO, live streaming và C5.
- `assets/models/`: bốn file ONNX gốc và metadata; `assets/scenes/`, `AnhMau/`: dữ liệu mẫu gốc.
- `scripts/`, `training/`, `notebooks/`: scanner C5, scripts train/export, notebook YOLO và C5.
- `infra/open5gs-lab/`: Open5GS + UERANSIM.
- `tests/`: regression tests.
- `docs/`: tài liệu của đội, TEAM_GUIDE lịch sử 05/12, hướng dẫn C5.
- `test_android_uav/`, `test_pretrained_uav/`: hai sandbox gốc.

Kiểm thử sau khi cài đủ dependencies: `python -m pytest -q`. Xem BUNDLE_NOTES.md về mức kiểm tra bản gộp và các phần chưa có.
