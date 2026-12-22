# Thư Mục Test Mô Hình Mã Nguồn Mở Train Sẵn (`test_pretrained_uav/`)

Thư mục kiểm thử độc lập tích hợp **2 bộ trọng số mã nguồn mở đã được huấn luyện sẵn (AGPL-3.0)** từ Hugging Face (chạy thuần CPU bằng ONNX Runtime, không cần PyTorch khi chạy thử) để bạn thử nghiệm và **so sánh trực tiếp 4 mô hình cùng lúc** trên ảnh lũ thực tế, video `.mp4` hoặc Webcam.

---

## 1. Các Mô Hình Mã Nguồn Mở Đã Tích Hợp

| Mã chế độ | Mô hình & Nguồn công khai | Điểm mạnh thực tế |
| :--- | :--- | :--- |
| **`visdrone_yolo26s`** | **[EdgeFirst/visdrone-yolo26-det](https://huggingface.co/EdgeFirst/visdrone-yolo26-det)** (`1344×768` ONNX, `38.49 MB`, AGPL-3.0) | Độ phân giải gốc rộng 16:9 `1344×768`, chỉ cần **1 lượt chạy (~280 ms)** đã bắt rất nhạy người nhỏ (`8–20 px`) từ góc quay UAV trên cao; không báo giả vào mái nhà/logo TV. |
| **`seadronessee_yolov8s`** | **[dronefreak/seadronessee-yolov8s](https://huggingface.co/dronefreak/seadronessee-yolov8s)** (`960×960` ONNX, `44.94 MB`, AGPL-3.0) | Train sẵn trên tập cứu hộ hàng hải **SeaDronesSee** (`swimmer`, `boat`, `jetski`, `life_saving_appliances`, `buoy`) — phù hợp đối chứng cảnh mặt nước mở/biển/sông rộng. |
| **`opensource_sar_fusion`** | **Hợp nhất Mã nguồn mở** (`VisDrone YOLO26s 1344px` + `YOLO11n COCO`) | Kết hợp khả năng bắt người nhỏ từ trên cao của VisDrone 1344px + khả năng bắt xuồng/thuyền & người góc xiên của COCO (~450–500 ms). |
| **`stormslice_sahi`** | **StormSlice SAHI Fusion** (hiện tại của dự án) | Đặt sẵn để so sánh trực tiếp A/B cùng lúc trên 1 ảnh. |

---

## 2. Cách Chạy Thử (1 Lệnh)

```powershell
cd d:\01.Hackathon\stormslice-5g\test_pretrained_uav
.\start_pretrained_test.ps1
```

Mở trình duyệt tại **`http://127.0.0.1:8767`**:
- Bấm **`Tải ảnh thực tế...`** để thử bất kỳ ảnh lũ lụt nào từ máy.
- Bấm **`So sánh 4 mô hình cùng lúc`** để hiển thị song song 4 khung kết quả (số người, số thuyền, tốc độ ms) ngay trên một màn hình.
- Bấm **`Mở Video .MP4...`**, **`Video UAV Mẫu`** hoặc **`Webcam Trực Tiếp`** để thử nhận diện trực tiếp trên luồng động.
