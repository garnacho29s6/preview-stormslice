# Kho Lưu Trữ Mô Hình Cũ (`model_archive/`)

Thư mục này lưu trữ toàn bộ các thế hệ mô hình đã huấn luyện ở các vòng trước (đã được tháo khỏi giao diện chính để nhường chỗ cho bản **V4 — `YOLO11s-SAR v4`**):

- **`sar_v1/`**: Gói xuất từ Colab Vòng 1 (`StormSlice5G_Trained_Model_Pack.zip` — AFO + VisDrone2019-DET, `YOLO11n`, `640px`, Test mAP50 `57.70%`).
- **`sar_v2/`**: Bộ mô hình Colab Vòng 2 (`StormSlice-SAR-v2-VN3Regions-yolo11n` — bão lũ Việt Nam 3 miền, `640px`, Test mAP50 `57.66%`).
- **`sar_v3/`**: Bộ mô hình Colab Vòng 3 (`StormSlice-SAR-v3-ASEAN-VN-yolo11n` — bão lũ Đông Nam Á + Việt Nam 3 miền, `768px`, Test mAP50 `59.88%`) — được giữ bản FP32 tiền nhiệm tại `assets/models/sar_v3/` để đối chứng trực tiếp với V4.
- **`experimental_round03/`**: Bản fine-tune thử nghiệm 1 lớp `person` (`stormslice_uav_person_round03.onnx`, SeaDronesSee + HERIDAL).

Hiện tại pipeline chính của ứng dụng ([assets/models/sar_3class/](../assets/models/sar_3class/)) đang chạy trực tiếp **V4 (`YOLO11s-SAR v4`, `768px`, Test mAP50 `66.39%`, SeaDronesSee `84.09%`)** và giao diện chỉ hiển thị **V4** cùng **bản tiền nhiệm V3** (`sar_uav_v3`).
