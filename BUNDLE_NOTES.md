# Ghi chú đóng gói

Nguồn đóng gói: stormslice-5g-main(1).zip (v2.3), StormSlice-Live-UAV-v4.zip, StormSlice-C5-Flood-Awareness-v2.zip (bao gồm toàn bộ file v1), StormSlice-C5-AI-Bridge-v3.zip, TEAM_GUIDE.md. Tham chiếu Live UAV v2 để khôi phục launcher HTTPS và hook mô phỏng; không dùng các file cũ ghi đè engine v2.3. Notebook C5 có sẵn trong AI Bridge v3.

Thay đổi tối thiểu cho bản gộp:
- app/main.py: đăng ký router Live + C5 trước static mount, chuyển metrics cuối cùng của /api/simulate sang Live Engine; không sửa thuật toán PHY/MAC, model, QoD hay adaptive controller.
- server.py: khôi phục tùy chọn --cert/--key từ bản Live v2.
- app/c5_routes.py + scripts/c5_scene_lab.py: dùng chung receiver SS-TXT-2 giữa main và standalone, snapshot riêng cho mỗi FastAPI app.
- web/command.html: thêm link C5; web/c5/scene.js: thông báo lỗi phù hợp cả hai cổng.
- Thêm hướng dẫn, tests/test_full_bundle.py và ignore cert/key, outputs. Không chép khóa riêng, venv, cache hay .git.

Kiểm tra trong môi trường đóng gói:
- AST parse mọi file Python, node --check tất cả JavaScript của web chính và C5.
- TestClient kiểm tra trực tiếp app C5 độc lập và router dùng static layout tương tự main: HTTP POST/GET, ACK số byte 849/510/299/148, giữ snapshot cuối khi lỗi, từ chối JSON lỗi và gói >1200 B, phục vụ HTML/JS/CSS. Không thay thế việc chạy main đủ dependencies.
- Kiểm tra metric training trên confusion matrix thử nghiệm.
- Launcher --help có tùy chọn host, port, cert, key.
- Kiểm tra CRC ZIP và giữ nguyên file model của source.
- Môi trường này thiếu OpenCV, ONNX Runtime, pytest, không cài được từ package index. Chưa chạy full regression, main app đầy đủ, YOLO inference, Open5GS, camera/GPS thật hoặc huấn luyện SegFormer. Các test bundle mới sẽ chạy khi cài đủ requirements.

Không có model SegFormer FloodNet đã train, dataset huấn luyện, cert/key, Docker images, thư mục submission và mẫu Word chính thức nếu chúng không có trong archive gốc. C5 semantic-v2 chưa được nối tự động vào live video/chuyển nấc C1–C6; bản gốc vẫn là baseline. Các số liệu trong tài liệu gốc là số liệu do nhóm báo cáo, không được tái kiểm định trong lần đóng gói này.
