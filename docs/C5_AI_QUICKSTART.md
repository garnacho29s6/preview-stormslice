> Bản Full Source: có thể dùng `python server.py` và mở `http://127.0.0.1:8765/c5/`. Thêm `--server http://127.0.0.1:8765/api/scene` vào các lệnh edge scan nếu dùng server chính; mặc định scanner vẫn gửi đến cổng 8770. Các phần dưới đây mô tả cách test độc lập ban đầu.

# C5 AI Bridge v3 — hướng dẫn thử nghiệm

Bản vá cho repository mới nhất + Flood Awareness v2. Không sửa server.py, app/main.py, model YOLO hay Open5GS. Không có trọng số SegFormer đã train trong ZIP. C5 receiver chỉ nhận JSON; edge chạy riêng, ảnh không rời khỏi tiến trình edge. Chạy trên một máy bằng loopback để test; đây chưa phải lưu lượng đi qua Open5GS.

## 1. Test thật với YOLO sẵn có

Terminal 1, trong project (đã cài requirements):
```
python scripts/c5_scene_lab.py
```
Terminal 2:
```
python scripts/c5_edge_scan.py --image AnhMau/Bao-Lu-Thanh-Hoa.jpg --objects-only
```
Mở http://127.0.0.1:8770 và bấm Nhận từ server. Không có địa hình vì chưa có model segmentation. Kiểm tra dòng `ack_bytes`, `bytes`, `det_ms` và số đối tượng. `--profile sar_uav_int8` mặc định, model hiện dùng được in ra, có thể fallback theo cơ chế sẵn có của repo. `--profile default` cũng được hỗ trợ. Không dùng detector hybrid với điểm demo giả. Các ID hiện chỉ tồn tại trong một snapshot.

## 2. Train trên Kaggle

Import `training/StormSlice_C5_SegFormer_FloodNet.ipynb`. Bật GPU T4 và Internet. Add Input FloodNet-Supervised v1.0 (ảnh và mask indexed PNG 0..9). Nguồn gốc: https://github.com/BinaLab/FloodNet-Supervised_v1.0 ; pretrained https://huggingface.co/nvidia/mit-b0 . Chọn đúng bản dataset có đủ train/val/test mask; không dùng VQA hoặc bản challenge thiếu nhãn. Nếu ảnh không có cặp mask, loader dừng để tránh train sai. Nếu cấu trúc khác, đặt DIRS bằng dict chứa 3 cặp đường dẫn thư mục ảnh/mask. Ví dụ `DIRS={'train':('/kaggle/input/.../train-org-img','/kaggle/input/.../train-label-img'), ...}` (điền đầy đủ val/test). Không dùng mask RGB. 255 là ignore. Nếu notebook báo lỗi thư viện sau pip, restart kernel rồi chạy từ cell cấu hình.

Run smoke trước (8 ảnh mỗi split, 1 epoch). Smoke chỉ kiểm tra luồng, không dùng trọng số smoke trong demo. Nếu ổn, đặt SMOKE=False, chạy lại từ cấu hình để chuyển OUT sang c5-full. Batch 4, 512px, 30 epochs, AMP, AdamW, cosine schedule, CE với trọng số cân bằng lớp. Giảm batch xuống 2 khi OOM. Checkpoint `last.pt` và `best.pt` có thể lưu bằng Kaggle output; nếu tiếp tục đúng cấu hình cùng số epoch tổng, copy cả hai checkpoint và history vào OUT, gọi `train(..., RESUME=True)` (không resume smoke). Test chỉ đánh giá sau khi chọn best theo val mIoU. Các metric được tính ở độ phân giải model 512, không phải kích thước ảnh UAV gốc. Tách split theo thư mục chính thức và kiểm tra trùng stem (chưa kiểm tra trùng ảnh khác tên). Đầu ra gồm model ONNX FP32, classes.json, metrics.json, history.json. Có đối chiếu logits PyTorch/ONNX trên một ảnh val.

## 3. Cắm model train thật

Tải `StormSlice-C5-SegFormer-Model.zip` từ `/kaggle/working/c5-full` (Output), giải nén ở root project. Rồi chạy:
```
python scripts/c5_edge_scan.py --image AnhMau/Bao-Lu-Thanh-Hoa.jpg
python scripts/c5_edge_scan.py --video 'AnhMau/Recording 2026-12-05 181020.mp4' --fps 1 --budget 600
```
Chạy từng lệnh riêng. Video replay lấy mẫu tuần tự, có thể chậm hơn thời gian thực khi inference/HTTP chậm; chưa có worker realtime/drop-frame. Có thể thử webcam máy tính `--camera 0` (quyền camera). `--no-send` chỉ lưu packet vào outputs/c5/latest.json. `--budget` 160/300/600/1200, `--max-frames` giới hạn thử nghiệm. Không gửi raw image/ảnh mask qua mạng. HTTP ACK xác nhận payload JSON, không phải toàn bộ byte trên dây.

## 4. Ý nghĩa kết quả

FloodNet 10 nhãn -> 8 loại địa hình SS-TXT-2. Pool, vehicle pixels và background chuyển về unknown (xe do YOLO cung cấp riêng); grass -> ground; water chỉ là vùng nước, không mặc định là nước lũ. Confidence segmentation <0.60 chuyển unknown. Mức này là ngưỡng thử nghiệm chưa hiệu chuẩn. Flooded road/building là nhãn phân loại, không phải đo độ sâu. `codec_miou` là IoU mask trước/sau mã hóa, không phải mIoU AI so với ground truth. Runtime dự đoán ở lưới nhỏ và có threshold, khác metric model trên Kaggle. `omitted` báo số vật thể không gửi được. Người chỉ có trạng thái unknown hoặc possible_contact dựa vào vùng nước cạnh đáy bbox; nếu trùng thuyền thì unknown. Chưa thể kết luận người ngập thực tế, ngập đến eo/ngực hay số mét. FloodNet không có nhãn đó. Không điền z/d bằng giá trị suy diễn. Muốn train ngập người: cần dữ liệu crop người và nhãn waterline/visibility riêng; kiểm tra split theo video/địa điểm, tránh leakage. Độ sâu thực tế cần dữ liệu đo hoặc hiệu chuẩn. UI 2.5D vẫn là sa bàn minh họa. Không dùng cho quyết định cứu hộ chưa xác minh.

## 5. Kiểm thử
```
python -m pytest -q tests/test_semantic_scene_v2.py tests/test_c5_ai_pipeline.py
```
Các test mới dùng logits/detection giả lập có kiểm soát để kiểm tra giao thức, không chứng minh chất lượng AI. Không thay đổi code cũ.
