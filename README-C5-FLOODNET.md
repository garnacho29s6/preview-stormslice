# StormSlice C5 — FloodNet terrain (demo patch)

## Cài trên Mac (Python 3.12, môi trường đang chạy StormSlice)
Giải nén nội dung ZIP vào **gốc project**, cùng cấp với server.py. Không ghi đè file cũ: patch chỉ thêm core/c5_floodnet.py, scripts/c5_floodnet_scan.py và assets/models/c5_floodnet/.
Không cần cài TensorFlow, không cần tải H5 lại. ONNX FP32 đã được chuyển từ trọng số H5 đã gửi (~23 MB).

Terminal 1, trong project:
```bash
python3 server.py
```

Mở http://127.0.0.1:8765/c5/ và bấm **Nhận từ server**. Terminal 2, cùng project, cùng môi trường Python:
```bash
python3 scripts/c5_floodnet_scan.py --image AnhMau/Bao-Lu-Thanh-Hoa.jpg --server http://127.0.0.1:8765/api/scene
```
Chờ model chạy. Terminal in det_ms, seg_ms, bytes, objects, ack_bytes và terrain_encoding.
Khi ACK hợp lệ, dashboard nhận gói SS-TXT-2. Hình kiểm tra tại outputs/c5/floodnet-preview.png (chỉ lưu tại biên, không gửi server).
Mạng yếu: thêm --budget 600 hoặc --budget 300. Nếu không đủ chỗ, giao thức hạ độ phân giải grid hoặc bỏ terrain; ưu tiên đối tượng. 
Để thử ảnh khác, thay đường dẫn --image. Để chạy webcam thử: --camera 0. Đây là suy luận nối tiếp, chưa tối ưu video.

Nếu chưa mở server mà muốn kiểm tra: thêm --no-send. Nếu đã thiếu thư viện, cài bằng python3 -m pip install -r requirements.txt trong đúng môi trường cũ; không cài lại nếu đã chạy.

## Model & giới hạn
Nguồn: Daniel Buscombe / Doodleverse FloodNet ResUNet v13, Zenodo DOI 10.5281/zenodo.7566810, 2023.
Ảnh RGB 512x768; model pretrained trên FloodNet. Adapter dùng standardize toàn ảnh rồi resize. Tài liệu Doodleverse minh họa thứ tự standardize → resize; chưa lấy được chính xác implementation preprocessing gốc để đối chiếu từng phép toán. ONNX FP32 sử dụng graph, kernel, bias và BN statistics gốc đã xuất trực tiếp từ H5 Keras 2.10 mixed float16; bỏ dropout ở inference, đổi NHWC thành NCHW, softmax đúng trục. Chưa so sánh số với TensorFlow gốc.

Đã nạp model và suy luận thật trên Linux ONNX Runtime 1.21 CPU, 2 threads: 1.80 giây/ảnh Thanh Hóa (chỉ model, không phải speed Mac). Output 1x10x512x768, finite và tổng xác suất theo lớp xấp xỉ 1. Đã kiểm tra cú pháp các file mới; chưa chạy trọn YOLO → HTTP → dashboard trên môi trường Mac của bạn. Ảnh kiểm tra kèm theo là kết quả terrain thật, chưa có YOLO overlay. 
Quan sát trên ảnh Thanh Hóa: mô hình nhầm nhiều nước đục thành đất/cỏ/đường; không được lấy kết quả này để xác nhận vùng an toàn. Đây là demo luồng truyền semantic, chưa phải chất lượng phân vùng cứu hộ chấp nhận được. Bản đồ chỉ biểu diễn tọa độ ảnh, không phải bản đồ địa lý/3D đo thực địa. Không có độ sâu nước theo mét. Mọi dấu hiệu tiếp xúc nước là ước lượng/unknown, không phải xác nhận người đang ngập.
Điều chỉnh --terrain-confidence 0.6 (mặc định); vùng dưới ngưỡng là unknown. Confidence không phải accuracy. codec_miou là độ giữ thông tin qua nén từ mask AI, không phải mIoU so ground truth.

Các module gốc (server.py, app/main.py, YOLO, Open5GS, QoD, Scene Lab) không bị sửa.
