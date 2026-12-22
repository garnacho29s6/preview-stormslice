# Kiểm thử nhận diện người từ UAV cứu hộ

[Notebook Google Colab](../notebooks/StormSlice5G_UAV_Person.ipynb) fine-tune YOLO11n RGB với một lớp `person`. Người cứu hộ và người cần cứu dùng cùng lớp. Người trực xác minh vai trò và tình trạng từ hình gốc. [YOLO11](https://docs.ultralytics.com/models/yolo11/)

[Danh sách nguồn dữ liệu từ Bộ Quốc phòng, lực lượng cứu hộ và các bộ ảnh đã cấp phép](UAV_DATA_SOURCES.md).

Lần chạy kiểm tra trên Colab T4 dùng 16 ảnh train, 8 ảnh val, 8 ảnh test-dev VisDrone và 1 epoch. Xuất ONNX `[1, 5, 8400]` và so đầu ra với PyTorch thành công. Ở ngưỡng 0,25, model thử bỏ sót cả 19 người được gắn nhãn trong 8 ảnh test-dev. Dùng lần chạy này để xác minh quy trình; dữ liệu đội cứu hộ cần một đợt fine-tune và đánh giá riêng.

## Chạy lại dữ liệu của một chuyến bay

Trên máy chạy StormSlice5G, dùng ảnh JPEG/PNG hoặc video ghi từ UAV. Tệp ONNX xuất từ Colab giữ đầu ra YOLO11 thô `[1, 5, N]`. Lệnh dưới đây chạy CPU bằng ONNX Runtime. Bỏ `--tile-size` để đo cả khung, sau đó thử lát cắt chồng lấn với cùng video và so độ trễ cũng như số người bỏ sót.

```powershell
python scripts/replay_uav.py D:\UAV\flight-001.mp4 `
  --model .\assets\models\experimental\stormslice_uav_person_round03.onnx `
  --conf 0.25 --every 1 --tile-size 960 `
  --output .\logs\flight-001.jsonl
```

Tạo thư mục `logs` nếu clone mới. Dùng ngưỡng đã chọn trên tập `val` của đội. Có thể truyền một ảnh hoặc thư mục nhiều ảnh/video vào cùng lệnh. Từng dòng JSONL có tên nguồn, số khung, thời điểm theo video nếu có, kích thước ảnh, danh sách box pixel và thời gian suy luận. Dòng `error` chỉ ra nguồn lỗi. Số lần phát hiện qua nhiều khung có thể cùng thuộc một người. Thời gian video là tương đối và có thể dùng FPS danh nghĩa làm dự phòng. Dùng timestamp từ thiết bị đã đồng bộ để ghép log bay.

## Notebook Colab GPU ba lớp và nạp mô hình

[Notebook ba lớp](../training/StormSlice5G_ColabPro_YOLO11_SAR.ipynb) dùng AFO và VisDrone cho `person`, `boat`, `vehicle`. Notebook xuất ONNX FP32 và chỉ số riêng cho validation và test. Khi hoàn thành một lượt GPU, tải `StormSlice5G_Trained_Model_Pack.zip` rồi chạy:

```powershell
python scripts/import_trained_model.py .\StormSlice5G_Trained_Model_Pack.zip
```

Bộ nạp kiểm tra cấu trúc đầu vào, số lớp và chạy suy luận ONNX trước khi cài trọng số vào máy. API `/api/health` báo mô hình đang chạy. Khi thiếu trọng số tùy chỉnh hợp lệ, giao diện dùng YOLO11n COCO. Trọng số một lớp vòng 3 dùng riêng với replay. Ảnh người dùng tải lên chỉ có box pixel và phát hiện cần xác minh, còn tọa độ dựng sẵn chỉ dành cho kịch bản demo.

## Thử trên dữ liệu của đội

| Bước | Dữ liệu và phép đo |
| --- | --- |
| Chuẩn bị | Giữ video gốc, dấu thời gian và mã chuyến. Gắn nhãn cả ảnh trống đã kiểm tra, các cảnh người nhỏ trên mái, sát dòng nước, che khuất, mờ và đổi góc. Tách `train`, `val`, `test` theo chuyến và giữ một địa điểm hoặc đợt lũ riêng cho test nếu có thể. |
| Chọn cấu hình | Dùng `val` để chọn ngưỡng và kích thước ảnh. So YOLO11n COCO và model fine-tune. Đo recall, precision, số bỏ sót và số báo giả trên 100 khung. Đánh dấu riêng người rất nhỏ và trường hợp người trực khó thấy. |
| Xác nhận ngoại tuyến | Khóa cấu hình, chạy model ONNX trên video test, so với nhãn và xem từng ca bỏ sót. Ghi tỷ lệ theo chuyến, theo camera và điều kiện bay. Đo P95 từ lúc nhận khung đến lúc hiển thị, FPS xử lý và tỷ lệ khung mất trên máy biên của đội. Độ trễ in từ replay chỉ bao gồm detector. |
| Thử hiện trường | Nhận dạng chạy song song với người trực, sau đó đối chiếu cảnh báo từ hai nguồn. Đội cứu hộ chốt recall tối thiểu, tải báo giả chấp nhận được và độ trễ theo quy trình trực. Lặp lại trong điều kiện camera rung, mặt nước phản chiếu, nén mạnh và mất kết nối. |

## Khi nối vào luồng trực tiếp

`Camera UAV → SDK/RTSP của bộ điều khiển → giải mã RGB và dấu thời gian → hàng đợi giới hạn → ONNX trên máy trạm → khung hình có box để người trực rà lại`.

Với SDK/RTSP cụ thể, lấy timestamp từ camera nếu có, gửi cùng `flight_id`, kết nối lại khi đứt luồng, và hiển thị số khung mất cùng tuổi khung cuối. Giữ một nhánh hiển thị video gốc để người trực vẫn quan sát được khi AI dừng. Replay hiện dùng tệp đã ghi. Tích hợp nguồn trực tiếp cần model UAV, bộ điều khiển và giao thức mà đội thực sự sử dụng.

Chỉ thêm vị trí bản đồ nếu log bay và hiệu chuẩn cho phép chiếu box ảnh xuống địa hình, kèm sai số. Giao diện mô phỏng hiện có tọa độ kịch bản dựng sẵn. Dùng pixel và timestamp để đối chiếu dữ liệu UAV thật. Với ảnh/video nhạy cảm, ưu tiên lưu và chạy trên thiết bị do đội kiểm soát. Dùng Colab có Drive cho dữ liệu đã được phép xử lý trên đám mây. [Cách Colab lưu notebook và chạy runtime](https://research.google.com/colaboratory/faq.html)
