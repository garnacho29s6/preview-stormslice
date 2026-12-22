# StormSlice C5 v5 — demo cho vòng loại

Giải nén vào thư mục gốc project đã có server.py và C5 v3/v4. Không cần TensorFlow, không cần train hoặc cài thư viện mới nếu v4 đã chạy. Kèm lại ONNX FloodNet v4 nguyên vẹn. Chỉ **app/c5_routes.py** được cập nhật trong các file gốc (thêm nguồn dữ liệu do client khai báo, API và JSON cũ vẫn tương thích). Sao lưu file này nếu đội đã chỉnh riêng. Không sửa server.py, app/main.py, UI cũ, YOLO, CAMARA, Open5GS.

## Chạy demo nhanh

Terminal 1:
```bash
python3 server.py
```
Mở http://127.0.0.1:8765/c5/v5.html → Nhận từ server. Terminal 2:

### Chế độ tự động (không có điểm người dùng)
```bash
python3 scripts/c5_scan_v5.py --image AnhMau/Bao-Lu-Thanh-Hoa.jpg
```
Tùy chọn --tta: trung bình xác suất ảnh gốc và ảnh lật ngang (chậm hơn). Không tự động coi màu nâu là nước.

### Demo hiệu chỉnh nước có người hỗ trợ (khuyên dùng để minh họa giao thức)
```bash
python3 scripts/c5_scan_v5.py --image AnhMau/Bao-Lu-Thanh-Hoa.jpg --seeds docs/c5-thanh-hoa-seeds.json
```
Điểm mẫu thủ công kèm sẵn chỉ áp dụng cho đúng ảnh JPG gốc trong project. Hash SHA256 được kiểm tra để tránh áp dụng nhầm ảnh. Nếu khác hash hoặc dùng ảnh khác:
1. Mở http://127.0.0.1:8765/c5/seeds-v5.html.
2. Chọn đúng ảnh. Đánh dấu nhiều điểm nước (tránh mép nước/bóng) và không phải nước (mái nhà, cây, mặt đất).
3. Tải seeds.json và chạy --seeds ~/Downloads/seeds.json. Chrome/Firefox localhost hỗ trợ Web Crypto để tính hash.
4. Xem nguồn "Có hiệu chỉnh từ điểm mẫu người dùng" trên dashboard. Không trình bày là AI tự động.

Kết quả local tại outputs/c5/v5/: baseline.png, terrain.png, reconstructed.png, latest.json, stats.json. Chỉ JSON được POST; header nguồn ngoài payload (không nằm trong số byte JSON). Dùng --no-send nếu thử offline.
Thử --budget 600/300/160 để thấy hạ độ phân giải/bỏ địa hình và giảm đối tượng. Các nút ngân sách trên UI vẫn là dữ liệu mẫu, không điều khiển edge đang chạy. Để xem ngân sách thật, chạy lại CLI và nhận snapshot mới.

## Cải tiến
- FloodNet gốc + TTA tùy chọn. Đã thử standardize toàn ảnh, theo kênh, resize trước, RGB 0..1, BGR, flip. Không có lựa chọn nào giải quyết được nhầm nước lũ đục; giữ preprocessing v4 làm mặc định. Chưa xác minh chính xác preprocessing gốc và parity TensorFlow–ONNX.
- Hiệu chỉnh water theo các prototype Lab/mức biến động sáng từ điểm mẫu, tách hẳn chế độ tự động. Không dùng seed ẩn/hardcode theo tên ảnh. Chưa đạt mô hình tự động dùng được thực địa.
- Adaptive codec: thử nhiều kích thước grid và outline polygon, ưu tiên IoU vùng nước so mask AI, chọn phương án vừa ngân sách. Nếu độ giữ thông tin quá thấp thì bỏ terrain thay vì giả vùng khô. Polygon chỉ chọn khi đủ phù hợp; ảnh phức tạp vẫn là grid.
- UI v5 riêng: gộp các ô cùng loại thành hình chữ nhật không đổi dữ liệu lớp, khối nhà minh họa (không đo), marker nhỏ và dịch tránh đè nhau với đường nối chỉ tọa độ thật trong ảnh. UI cũ /c5/ vẫn nguyên.
- Trạng thái nghi tiếp xúc nước: mask nước quanh chân bbox, không phải xác nhận ngập hay mức ngập. Dùng lại tiêu chí bảo thủ; người quá nhỏ/boat overlap là unknown. NMS bổ sung chỉ loại bbox cùng loại IoU >=.75; không suy ra số người thật.
- Độ sâu: adapter tùy chọn cho Depth Anything V2 Small ONNX; tải model riêng từ https://huggingface.co/open-noodle/depth-anything-v2-small (depth/model_int8.onnx hoặc depth/model.onnx); đặt vào assets/models/c5_depth/model.onnx rồi thêm --depth-model assets/models/c5_depth/model.onnx. Chỉ xuất relative-inverse-depth.png ở biên. Chưa có weights trong gói, chưa kiểm thử inference depth; không truyền trường z vì z là độ cao tương đối địa hình, không phải khoảng cách tới camera. Không có dữ liệu độ ngập mét nên tab độ cao vẫn có thể trống.

## Kiểm chứng
docs/c5-v5-test-report.json: kiểm tra trên ảnh Thanh Hóa thật, FloodNet và YOLO INT8 qua ORT Linux native. YOLO tiền xử lý Pillow và NMS NumPy tương đương logic dự án, có thể chênh với OpenCV/Mac. Không phải test trọn server UI trên Mac. Codec test độc lập 4/4 pass; JS node --check, Python py_compile pass. 
Ảnh thử với điểm mẫu thủ công: nước từ 0.63% lên 22.96% diện tích ảnh được dự đoán, 10 detection, 6 dấu hiệu nghi tiếp xúc nước chưa xác minh, gói 1.142 B ở mức 1.200 B. Không phải accuracy; cần mask ground truth và human validation. Gói docs/c5-v5-example-packet.json là một snapshot thử thật (nguồn operator-assisted), có thể nhập vào scene lab để xem không cần server; UI khi nhập JSON báo nguồn chưa khai báo.
Nguồn model FloodNet: Daniel Buscombe, Zenodo DOI 10.5281/zenodo.7566810; nguồn depth tùy chọn: Depth Anything V2 Small, Apache-2.0, ONNX export open-noodle.
