# Nguồn ảnh UAV cho StormSlice5G

## Bộ Quốc phòng và lực lượng cứu hộ tại Việt Nam

| Nguồn | Tư liệu đã xác minh | Cách dùng trong dự án |
| --- | --- | --- |
| [Quân khu 2, Bộ Quốc phòng](https://baoqk2.mod.gov.vn/chien-dau-voi-giac-lu-thoi-binh-2/) · [Báo Quân đội nhân dân](https://www.qdnd.vn/xa-hoi/tin-tuc/tiep-tuc-tim-thay-nhung-nan-nhan-tu-vong-trong-vu-sat-lo-o-lang-nu-lao-cai-793953) | Hoạt động của Trung đoàn 98, Sư đoàn 316 tại Làng Nủ. Báo QĐND ghi nhận Sở Nông nghiệp và Phát triển nông thôn Lào Cai dùng flycam chụp địa hình phục vụ tìm kiếm. | Đầu mối xin bản ghi UAV gốc, ảnh khảo sát và xác nhận phạm vi được dùng. Các bài công khai chưa kèm bộ ảnh gắn nhãn người hoặc quyền dùng cho huấn luyện. |
| [Công an tỉnh Thanh Hóa](https://conganthanhhoa.gov.vn/tin-tuc-su-kien/tin-hoat-dong/trong-vung-tam-lu-am-tinh-nguoi-chien-si-cong-an.html) | Công an tỉnh Thanh Hóa sử dụng flycam cứu hộ trong lũ tại Nông Cống. | Đầu mối xin dữ liệu UAV từ đơn vị vận hành tại Công an tỉnh Thanh Hóa. Có thể hỏi qua Phòng Cảnh sát PCCC và CNCH và Đội Chữa cháy và CNCH khu vực 8 phối hợp tại Nông Cống. [Thông tin đơn vị](https://conganthanhhoa.gov.vn/pccc-va-cnch/hoat-dong-pccc-va-cnch/tuyen-truyen-huong-dan-pccc-va-cnch/ra-mat-mo-hinh-diem-ung-pho-thien-tai-va-cuu-nan-cuu-ho-cong-dong-tai-xa-nong-cong.html) |
| [Cục Cảnh sát PCCC và CNCH](https://canhsatpccc.gov.vn/vi/news/tin-tuc-pccc-va-cnch/doan-cong-tac-cnch-bo-cong-an-cuu-54-nguoi-bi-mac-ket-va-2-nguoi-bi-dong-nuoc-xiet-cuon-4997) | Cứu người bị mắc kẹt và bị cuốn trôi ở Tuyên Quang. Đoàn huy động thiết bị cứu hộ không người lái. | Đầu mối xác minh thiết bị nào lưu hình, góc quay nào dùng được và đơn vị nào giữ quyền cấp dữ liệu. |

Khi làm việc với đầu mối, đề nghị các clip đã được phép dùng để huấn luyện, mốc thời gian và mã chuyến, các khung có người được xác nhận, các cảnh trống, thông tin loại camera và điều kiện quay. Ưu tiên quay diễn tập có người tham gia đồng ý nếu bộ dữ liệu hiện trường có hạn chế chia sẻ. Chia tập đánh giá theo chuyến bay và địa điểm. [Kênh liên hệ công khai của Cục Cảnh sát PCCC và CNCH](https://canhsatpccc.gov.vn/vi/faq-contact)

## Nguồn có thể khai thác

| Nguồn | Đặc điểm và điều kiện |
| --- | --- |
| [SeaDronesSee ODv2](https://macvi.org/dataset) · [Bản dữ liệu CC0](https://huggingface.co/datasets/dronefreak/SeaDronesSee) | Ảnh UAV trên mặt nước, thu trong diễn tập có người bơi, có box `swimmer` và thông tin clip với một phần ảnh. Dùng `swimmer → person` để fine-tune trên miền mặt nước. Tư liệu ít đại diện cho người trên mái nhà, bờ suối và bùn đất. [Quy trình thu thập](https://seadronessee.cs.uni-tuebingen.de/dataacquisition) |
| [HERIDAL qua Aalto University](https://research.aalto.fi/en/datasets/heridal-dataset-in-keras-retinanet-pascal-voc-format/) | Ảnh UAV diễn tập tìm kiếm người trên cạn với box `person`, phát hành CC BY 3.0. Vòng tiếp theo dùng ảnh từ split train công bố để mở rộng địa hình và dành một mẫu từ split test công bố để đánh giá riêng. [Gói ảnh và nhãn](https://zenodo.org/records/5662351) |
| [Protezione Civile Sardegna và đội tình nguyện Soccorso S. Andrea](https://zenodo.org/records/5674820) | Video và ảnh UAV tại lũ bùn thực tế ở Bitti, Ý, giấy phép CC BY 4.0. Chưa có box người trong bản phát hành; cần chọn khung, gắn nhãn và ghi công. |
| [U.S. Coast Guard qua DVIDS](https://www.dvidshub.net/video/626635/air-station-elizabeth-city-saves-man-and-his-dog-lucky-roof-hoist-camera) | Video cứu người trên mái nhà sau bão Florence, được trang gắn nhãn Public Domain. Góc từ camera tời trực thăng. Hữu ích để kiểm tra khác biệt góc quay sau khi gắn nhãn tay. |
| [NITC Person Rescue](https://github.com/shubhasreeav/NITC-Person-Rescue) | Dữ liệu UAV chuyên về người mắc kẹt ở nhà và mái nhà trong ngập lụt. Nhóm tác giả yêu cầu xin quyền truy cập tệp. |

## Tái lập lần fine-tune trên SeaDronesSee

`scripts/prepare_seadronessee.py` lưu URL, clip và số khung của từng ảnh vào `manifest.csv`. Chỉ lấy ảnh có mã clip, lọc clip xuất hiện ở cả hai phần gốc, rồi chia các clip còn lại thành `train`, `val` và `test` tách biệt. Chương trình dùng tập `val` để chọn checkpoint và giữ `test` để so sánh YOLO11n gốc với bản ONNX đã fine-tune. Đây là một tập con tự chia từ ODv2, vì ban tổ chức giữ nhãn tập test chính thức. [Quy trình đánh giá MaCVi](https://macvi.org/dataset)

Trên môi trường Python có Pillow, PyTorch, Ultralytics, ONNX và ONNX Runtime, đặt checkpoint `yolo11n.pt` trong thư mục `logs/uav-train/` và chạy hai lệnh sau.

```powershell
python scripts/prepare_seadronessee.py logs/uav-train/seadronessee
python scripts/train_uav_person.py --data logs/uav-train/seadronessee/person.yaml `
  --weights logs/uav-train/yolo11n.pt --output logs/uav-train/round-02 `
  --epochs 6 --imgsz 640 --batch 8
```

## Kết quả lần huấn luyện tiếp theo

Do lượt này chưa có quyền truy cập Colab, lần fine-tune chạy local trên CPU và khởi tạo từ YOLO11n COCO chính thức. Dùng 121 ảnh train từ 5 clip, 64 ảnh val và 64 ảnh test. Tập test có 174 box người dưới nước từ 16 clip. Cả hai mô hình chạy ONNX Runtime CPU, đầu vào 640 × 640, batch 1.

| Kết quả trên tập test | YOLO11n COCO | Fine-tune SeaDronesSee |
| --- | ---: | ---: |
| mAP50 | 10,05% | 9,04% |
| mAP50–95 | 3,43% | 2,80% |
| Precision tại điểm F1 của trình đánh giá | 23,14% | 20,11% |
| Recall tại điểm F1 của trình đánh giá | 17,24% | 28,16% |

Hai mô hình có thể chọn ngưỡng F1 khác nhau. Bản fine-tune có mAP giảm trên tập test và được lưu riêng để thử nghiệm. [Kết quả test JSON](../logs/uav-train/round-02/held-out.json) · [ONNX fine-tune](../logs/uav-train/round-02/stormslice_uav_person.onnx)

Ba ảnh UAV lũ thật ở Bitti được giữ riêng và replay với lát cắt 960 px, ngưỡng 0,25. YOLO11n COCO trả 3, 11, 21 box; bản fine-tune trả 10, 15, 16 box theo thứ tự `DJI_0021.JPG`, `DJI_0029.JPG`, `DJI_0039.JPG`. Đây là số box máy đề xuất. Cần gắn nhãn tay để đo số phát hiện đúng và số người bỏ sót. [Tư liệu gốc của Regione Autonoma Della Sardegna, Protezione Civile và Soccorso S. Andrea, CC BY 4.0](https://zenodo.org/records/5674820)

## Vòng 3 với ảnh cứu hộ trên cạn

Tiếp tục từ `round-02/weights/best.pt` trong 5 epoch ở 640 px, AdamW với learning rate ban đầu 0,0002. Tập train có 121 ảnh SeaDronesSee và 43 ảnh HERIDAL với 122 nhãn người. Ảnh và nhãn của 64 ảnh val và 64 ảnh test SeaDronesSee được đối chiếu byte với vòng trước. Kho lưu trữ giới hạn tải nên vòng này dùng 43 ảnh train HERIDAL hoàn chỉnh và giữ riêng 11 ảnh từ split test HERIDAL với 33 nhãn.

| SeaDronesSee test, toàn khung, ONNX CPU | COCO | Vòng 2 | Vòng 3 |
| --- | ---: | ---: | ---: |
| mAP50 | 10,05% | 9,04% | 11,87% |
| mAP50–95 | 3,43% | 2,80% | 2,94% |
| Recall tại điểm F1 của từng mô hình | 17,24% | 28,16% | 30,46% |

| mAP50 theo cách suy luận | COCO | Vòng 2 | Vòng 3 |
| --- | ---: | ---: | ---: |
| SeaDronesSee, ô 640 px chồng 25% | 19,93% | 11,29% | 20,87% |
| HERIDAL, toàn khung | 10,71% | 14,28% | 25,01% |
| HERIDAL, ô 640 px chồng 25% | 20,81% | 7,99% | 16,09% |

Vòng 3 đạt mAP50 tốt nhất trên SeaDronesSee khi chia ô và trên mẫu HERIDAL khi chạy toàn khung. Ở cấu hình chia ô, COCO có mAP50–95 cao hơn trên cả hai tập. Vòng 3 trả 1, 3, 2 box trên ba ảnh Bitti với cấu hình replay như vòng 2. Các ảnh này chưa có nhãn tay để tính độ chính xác. Trọng số vòng 3 được lưu riêng để đánh giá thêm. [ONNX vòng 3](../assets/models/experimental/stormslice_uav_person_round03.onnx) · [Kết quả và SHA-256](../assets/models/experimental/round03_metrics.json)
