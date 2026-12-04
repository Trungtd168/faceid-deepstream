# Báo cáo dự án nhận diện khuôn mặt bằng NVIDIA DeepStream

**Ngày thực nghiệm:** 04/12/2026

**Phạm vi:** mô tả phiên bản đang chạy, cấu hình thực tế và kết quả đo thông lượng video.

## 1. Mục tiêu

Xây dựng ứng dụng C++ xử lý webcam/video trên GPU NVIDIA: phát hiện khuôn mặt, trích xuất đặc trưng, tìm danh tính trong tập đăng ký cục bộ và hiển thị kết quả cùng FPS. Tách chế độ phát theo thời gian thực khỏi chế độ xử lý nhanh nhất để tránh giới hạn FPS theo nguồn camera/video.

## 2. Kiến trúc xử lý

```mermaid
flowchart LR
    A[Webcam hoặc video] --> B[Giải mã]
    B --> C[nvvideoconvert / NVMM]
    C --> D[nvstreammux 640×640]
    D --> E[YOLOv8n-face / PGIE]
    E --> F[ArcFace / SGIE]
    F --> G[Embedding 512 chiều]
    G --> H[Chuẩn hóa và so khớp cosine]
    I[Gallery cục bộ] --> H
    H --> J[Tên hoặc Unknown]
    J --> K[nvdsosd]
    K --> L[Hiển thị hoặc fakesink]
```

### 2.1. Đầu vào

- Webcam: `v4l2src`, thiết bị `/dev/video0`, MJPEG 640×480, 30 FPS; giải mã JPEG, chuyển định dạng rồi đưa vào bộ nhớ NVMM.
- Video: đổi đường dẫn file thành URI, dùng `uridecodebin`, `queue`, `nvvideoconvert`; decoder được GStreamer lựa chọn theo plugin có trong môi trường.
- Streammux đặt batch 1 và kích thước 640×640. `live-source=1` cho webcam, `0` cho video. Webcam vẫn bị giới hạn bởi tốc độ camera.

### 2.2. Phát hiện khuôn mặt

PGIE dùng `yolov8n-face.onnx`, TensorRT FP16, batch 1. Mô hình một lớp, parser `NvDsInferParseYolo` từ thư viện DeepStream-Yolo. Cấu hình giữ tỷ lệ và padding đối xứng khi suy luận, scale đầu vào `1/255`, định dạng màu RGB.

Tham số phát hiện: `pre-cluster-threshold=0.45`, `nms-iou-threshold=0.45`, `topk=300`. Chúng độc lập với ngưỡng nhận diện danh tính.

### 2.3. Trích xuất đặc trưng

SGIE dùng ArcFace `arcface_w600k_r50.onnx`, FP16, batch cấu hình 16, đầu vào RGB 3×112×112. Scale `1/127.5`, trừ offset 127.5 trên từng kênh. SGIE áp dụng trên mặt do PGIE phát hiện; đối tượng có chiều rộng/cao dưới 40 pixel không đủ điều kiện suy luận theo cấu hình hiện tại.

Tensor đầu ra tên `683` được lấy từ metadata của SGIE có `unique_id=2`. Mỗi embedding có 512 phần tử. Tên tensor cần điều chỉnh nếu dùng bản export khác.

### 2.4. Xây dựng gallery

`scripts/build_gallery.py` dùng InsightFace `buffalo_l` với CPU:

1. Duyệt thư mục `face_db/<danh_tinh>/` và các ảnh JPG/JPEG/PNG.
2. Nếu một ảnh có nhiều mặt, chọn mặt lớn nhất.
3. Lấy embedding, chuẩn hóa L2.
4. Lấy trung bình embedding của các ảnh cùng người, chuẩn hóa lại.
5. Ghi tên và 512 giá trị vào `face_gallery/gallery.txt`.

Gallery không chứa dữ liệu mẫu trong GitHub. Người dùng phải tự tạo từ ảnh đăng ký phù hợp với model.

### 2.5. So khớp danh tính

Với hai embedding đã chuẩn hóa, điểm cosine là tích vô hướng:

```text
x_hat = x / (||x||₂ + epsilon)
y_hat = y / (||y||₂ + epsilon)
score = sum(x_hat[i] * y_hat[i]), i = 1..512
```

Chương trình duyệt gallery, chọn điểm cao nhất. Nếu `best_score >= 0.5`, hiển thị tên và điểm; nếu thấp hơn, hiển thị `Unknown` và điểm. Ngưỡng **0.5** là lựa chọn cấu hình hiện tại, chưa được tối ưu qua một tập validation. Điểm cosine không phải xác suất.

Kết quả được gắn vào metadata để OSD vẽ nhãn và bounding box. Khi không lấy được embedding cho một đối tượng, code hiện tại không thực hiện so khớp danh tính cho đối tượng đó.

## 3. Môi trường thực nghiệm

| Thành phần | Giá trị quan sát |
| --- | --- |
| Hệ điều hành | Ubuntu |
| GPU | NVIDIA GeForce RTX 3050 Laptop |
| VRAM | 4.096 MiB |
| Driver | 595.99.02 |
| Runtime | Docker, image `nvcr.io/nvidia/deepstream:8.0-gc-triton-devel` |
| Suy luận | TensorRT, engine FP16 đã có sẵn |
| Số luồng video | 1 |
| Batch PGIE / SGIE | 1 / 16 |
| Kích thước streammux | 640×640 |
| Ngưỡng danh tính | 0.5 |

Phiên bản toolkit CUDA và TensorRT cụ thể không được ghi lại trong lượt đo này. Dòng CUDA 13.2 trên `nvidia-smi` phản ánh khả năng của driver, không xác định phiên bản toolkit của container.

## 4. Video và phương pháp đo

Video **`face-demographics-walking-and-pause.mp4`** lấy từ [Intel IoT DevKit sample-videos](https://github.com/intel-iot-devkit/sample-videos). Nguồn phát hành áp dụng CC BY 4.0; ghi công tại `videos/SOURCE.txt`. Video được dùng nguyên bản để đo tốc độ xử lý.

- Codec video: H.264 Baseline.
- Độ phân giải: **768×432**.
- Tốc độ nguồn: **12 FPS**.
- Số khung xử lý được mỗi lượt: **1.091**.
- Hai chế độ: có cửa sổ (`sync=0`) và không hiển thị (`fakesink`, `sync=0`).

Counter được cập nhật tại probe đầu vào `nvdsosd`. Đếm FPS từng khoảng xấp xỉ một giây; FPS trung bình loại 30 khung đầu. Với N khung còn lại và thời điểm khung đầu/cuối:

```text
FPS_trung_binh = (N - 1) / (t_cuoi - t_dau)
```

Trong lượt đo này N = 1.061. Chỉ tính khoảng thời gian xử lý sau warmup, không bao gồm nạp engine. Phép đo phản ánh thông lượng quan sát tại đầu vào OSD, không đo độ trễ camera-đến-màn-hình hoặc thời gian từng kernel GPU. Đồ họa và backpressure vẫn có thể ảnh hưởng thông lượng có cửa sổ.

Chế độ `--headless` bỏ cửa sổ hiển thị nhưng giữ YOLO, ArcFace, chuẩn hóa/so khớp và OSD. Không bật `--realtime` khi benchmark. Lượt lỗi pipeline hoặc đóng cửa sổ trước EOS phải được xem là không hoàn chỉnh.

## 5. Kết quả

| Chế độ | Tổng khung | Khung sau warmup | Khoảng đo | FPS trung bình |
| --- | ---: | ---: | ---: | ---: |
| Có cửa sổ, không giới hạn tốc độ | 1.091 | 1.061 | 8,83593 giây | **119,965** |
| Không hiển thị | 1.091 | 1.061 | 2,62069 giây | **404,474** |

Một lượt chạy lại ghi nhận lần lượt **119,997 FPS** và **404,479 FPS** trên cùng video. Đây là các quan sát, chưa phải nghiên cứu nhiều lần chạy có thống kê độ lệch chuẩn.

Chế độ không hiển thị nhanh hơn khoảng **3,37 lần** so với có cửa sổ trong thực nghiệm này. So với tốc độ nguồn 12 FPS, thông lượng tương ứng xấp xỉ **10 lần** và **33,7 lần** tốc độ phát. Mức khoảng 120 FPS ở lượt có cửa sổ gợi ý ảnh hưởng từ đường hiển thị/đồng bộ đồ họa; chưa đủ dữ liệu để kết luận chính xác cơ chế giới hạn.

Không suy rộng 404 FPS sang video 1080p/4K, nhiều mặt, gallery lớn hoặc nhiều luồng. Số mặt đủ kích thước để chạy SGIE và số danh tính trong gallery ảnh hưởng khối lượng xử lý. Những đại lượng này chưa được thống kê theo từng khung trong lượt đo.

### 5.1. Thử nghiệm bổ sung: 16 luồng và hiển thị lưới 4×4

Đầu vào bổ sung là video Intel `head-pose-face-detection-female-and-male.mp4`: 768×432, 12 FPS, 143,25 giây, 1.719 khung. Mỗi luồng có bộ giải mã riêng, đọc cùng file; các luồng chia sẻ pipeline suy luận và model. Giữ streammux/PGIE batch 1, SGIE batch 16, ngưỡng cosine 0.5. Đây không phải thử nghiệm 16 file có nội dung khác nhau hoặc 16 process độc lập.

| Chế độ | Tổng khung quan sát | FPS tổng | FPS trung bình/luồng | VRAM đỉnh lấy mẫu |
| --- | ---: | ---: | ---: | ---: |
| 1 luồng, không hiển thị | 1.719 | 287,910 | 287,910 | 325 MiB |
| 16 luồng, không hiển thị | 27.504 | 281,177 | 17,574 | 561 MiB |
| 16 luồng, hiển thị 4×4 và đồng bộ đầu vào | 5.861 | 150,148 | 9,384 | Chưa tổng hợp |

Lượt không hiển thị hoàn tất bình thường. Đã xác nhận đủ 1.719 khung và 3.220 embedding cho từng luồng; cả 16 nguồn đều chạy phát hiện và ArcFace. Thông lượng tổng được đo sau khi tất cả các luồng đã đi qua 30 khung khởi động. Ngoài trung bình toàn pipeline, code ghi riêng số khung, thời gian và FPS từng nguồn. Giá trị trung bình theo luồng không phải một giới hạn tốc độ được áp đặt cho từng nguồn.

Ở lượt hiển thị, `nvmultistreamtiler` ghép 4 hàng × 4 cột, kích thước đầu ra 1600×900; nhận diện và thống kê được thực hiện trước khi ghép. Nhãn số luồng/FPS được thêm sau tiler. Hàng đợi trước sink cho phép bỏ ảnh ghép cũ khi cần, không chủ động bỏ khung trước suy luận. `identity sync=true` ở đầu vào đồng bộ theo timestamp video.

**Lượt hiển thị chưa chạy hết video:** cửa sổ được đóng sau khoảng 40,43 giây. Log ghi `complete=0`, tổng 5.861 khung và 365–367 khung cho từng luồng. Do đó 150,148 FPS là quan sát trên khoảng đã xử lý (sau warmup khoảng 35,66 giây), không dùng làm kết quả hoàn tất. Giá trị từng nguồn khoảng 9,38 FPS nhất quán với tổng khoảng 150 FPS chia 16.

Chi phí hiển thị khiến thông lượng quan sát giảm so với lượt không hiển thị. Mux batch 1 làm tiler ghép lại toàn bộ lưới khi có từng buffer đi qua; chưa profile riêng từng công đoạn để xác định tỷ trọng chi phí. Cấu hình hiện tại đạt tốc độ xử lý cao hơn nhu cầu 16 × 12 = 192 FPS khi không hiển thị, nhưng lượt có lưới chưa theo kịp tốc độ nguồn. Chưa đạt yêu cầu 16 × 30 = 480 FPS. Đây là kết quả của cấu hình thử, không phải kết luận về giới hạn tối ưu của GPU.

## 6. Hạn chế

1. **Chưa đánh giá độ chính xác:** chưa có tập test gán nhãn, FAR/FRR, ROC hoặc kiểm chứng ngưỡng 0.5. Video benchmark không phải tập xác thực danh tính.
2. **Căn chỉnh mặt chưa đồng nhất:** gallery do InsightFace xử lý có căn chỉnh nội bộ; pipeline SGIE hiện chưa bổ sung căn chỉnh theo landmarks trước ArcFace. Sai khác tiền xử lý có thể ảnh hưởng điểm so khớp.
3. **Không có tracker trong pipeline C++ hiện tại:** nhận diện theo khung, chưa làm mượt danh tính theo thời gian hoặc tái sử dụng embedding theo track.
4. **Duyệt gallery tuyến tính:** số phép so khớp tăng theo số danh tính, mỗi so khớp xử lý 512 phần tử.
5. **Cấu hình cố định:** đường dẫn model/gallery trong code dùng `/workspace/app`; cấu hình tensor đầu ra phụ thuộc bản export.
6. **Đo hiệu năng phạm vi hẹp:** một máy, một video, một luồng; chưa có phân tích độ trễ, sử dụng CPU/GPU, công suất hoặc phân bố số mặt.
7. **Phụ thuộc môi trường:** engine TensorRT và parser cần tương thích với GPU, DeepStream và thư viện runtime. Máy GPU lai cần cấu hình hiển thị phù hợp.

## 7. Hướng phát triển

- Chuẩn hóa quy trình căn chỉnh và preprocessing giữa tạo gallery với suy luận video.
- Dùng tập validation có nhãn để lựa chọn ngưỡng và báo cáo FAR/FRR/ROC.
- Thêm tracker, vote danh tính theo thời gian và cache embedding có điều kiện.
- Benchmark nhiều độ phân giải, số mặt, kích thước gallery và số luồng; ghi nhận latency cùng CPU/GPU utilization.
- Cho phép cấu hình đường dẫn, ngưỡng và tham số camera bằng CLI/config.
- Tự động hóa chuẩn bị model, lưu phiên bản dependency và thông tin engine để tái lập.

## 8. Tổ chức mã nguồn và dữ liệu khi công bố

`.gitignore` loại `face_db/`, `face_gallery/`, weights/engine, video cục bộ, log, file build và bản sao lưu. Hai repo dependency được clone riêng. Repository chính giữ mã C++, script, cấu hình, tài liệu và attribution video. Không đưa tên/dữ liệu cá nhân từ gallery vào báo cáo.

Hướng dẫn cài đặt, tạo gallery, chạy webcam/video và benchmark nằm trong [README.md](README.md). Giấy phép của model, dependency và video cần được quản lý theo nguồn tương ứng; tài liệu này không tự cấp giấy phép mới cho chúng.

## 9. Nguồn tham khảo

- [NVIDIA DeepStream Documentation](https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Overview.html).
- [DeepStream-Yolo](https://github.com/marcoslucianops/DeepStream-Yolo): parser YOLO và công cụ tích hợp DeepStream.
- [InsightFace](https://github.com/deepinsight/insightface): model pack `buffalo_l` và tạo embedding.
- [Ultralytics](https://github.com/ultralytics/ultralytics): hệ sinh thái export YOLO.
- [Intel sample-videos](https://github.com/intel-iot-devkit/sample-videos): video thử nghiệm.

Các số liệu kết quả trong báo cáo lấy từ log chạy thực tế của dự án ngày 04/12/2026.
