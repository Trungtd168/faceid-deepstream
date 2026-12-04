# FaceID với NVIDIA DeepStream

Ứng dụng C++ nhận diện khuôn mặt từ webcam hoặc video, sử dụng **YOLOv8n-face → ArcFace → so khớp cosine**, chạy qua GStreamer, NVIDIA DeepStream và TensorRT.

- Phát hiện mặt, trích xuất embedding 512 chiều và so khớp với gallery cục bộ.
- Hiển thị tên hoặc `Unknown`, điểm cosine và FPS.
- Hỗ trợ video không giới hạn tốc độ, phát theo thời gian thực và benchmark không hiển thị.
- Ngưỡng nhận diện hiện tại: **0.5**. Đây là điểm cosine, không phải xác suất tin cậy 50%.

## Kết quả chạy thử

Đo ngày **04/12/2026** trên Ubuntu, GPU **NVIDIA GeForce RTX 3050 Laptop, 4 GB VRAM**, driver **595.99.02**, DeepStream **8.0**. Video Intel `face-demographics-walking-and-pause.mp4`, kích thước **768×432**, tốc độ gốc **12 FPS**, tổng **1.091 khung hình**; streammux đưa ảnh về **640×640**.

| Chế độ | FPS trung bình tham chiếu |
| --- | ---: |
| Có hiển thị, `sync=0` | 119.97 |
| Không hiển thị, `--headless` | 404.47 |

Trung bình bỏ qua 30 khung đầu, đo khoảng thời gian giữa khung thứ 31 và khung cuối tại đầu vào OSD. Thời gian nạp model không nằm trong phép đo. Chế độ không hiển thị vẫn chạy phát hiện, ArcFace, so khớp và OSD. Đây là thông lượng xử lý của video mẫu, chưa phải độ trễ đầu-cuối hoặc kết quả đánh giá độ chính xác. Các lượt chạy lại có thể chênh lệch. Xem [báo cáo](baocao.md).

## Cấu trúc

```text
.
├── src/deepstream_faceid.cpp       # Pipeline C++, nhận diện và đo FPS
├── configs/
│   ├── config_infer_primary_yolov8n_face.txt
│   ├── config_sgie_arcface.txt
│   └── deepstream_app_config.txt  # Cấu hình riêng cho deepstream-app
├── scripts/
│   ├── build_gallery.py           # Tạo gallery bằng InsightFace
│   └── run_video_demo.sh          # Build và benchmark video trong Docker
├── videos/SOURCE.txt              # Nguồn và giấy phép video mẫu
├── models/                       # Model / parser cục bộ, không kèm weights
├── face_db/                      # Ảnh đăng ký, không đưa lên Git
├── face_gallery/                 # Embedding, không đưa lên Git
├── Makefile
├── README.md
└── baocao.md
```

`DeepStream-Yolo/` và `ultralytics/` là dependency bên ngoài, được bỏ qua bởi Git. File `run_docker.sh` cũ chỉ ở máy phát triển, được Git bỏ qua vì chứa đường dẫn tuyệt đối; dùng lệnh bên dưới khi clone sang máy khác.

## Chuẩn bị môi trường và model

Cần Ubuntu với GPU NVIDIA, driver phù hợp DeepStream 8.0, Docker và NVIDIA Container Toolkit đã cấu hình. Kiểm tra:

```bash
nvidia-smi
sudo docker pull nvcr.io/nvidia/deepstream:8.0-gc-triton-devel
```

Nếu có bản image lưu cục bộ, dùng `sudo docker load -i <duong-dan-image.tar.gz>` thay cho tải lại.

Tạo các thư mục không nằm trong Git:

```bash
mkdir -p models face_db face_gallery videos
```

Chuẩn bị đúng các file mà cấu hình đang tham chiếu:

| File | Vai trò |
| --- | --- |
| `models/yolov8n-face.onnx` | YOLO face đã export tương thích parser DeepStream-Yolo |
| `models/arcface_w600k_r50.onnx` | ArcFace tương thích embedding của InsightFace `buffalo_l` |
| `models/libnvdsinfer_custom_impl_Yolo.so` | Parser YOLO biên dịch cho môi trường DeepStream hiện tại |
| `models/labels.txt` | Nhãn lớp, ví dụ `face` |

Weights không được cung cấp trong repository này. Không thay bằng YOLO phát hiện vật thể thông thường. Kiểm tra nguồn, định dạng export và điều kiện sử dụng của weights trước khi dùng. TensorRT có thể tạo engine từ ONNX theo đường dẫn trong cấu hình; engine cần phù hợp GPU/TensorRT đang chạy. Lần đầu tạo engine sẽ lâu hơn benchmark đã có engine.

Nguồn parser:

```bash
git clone https://github.com/marcoslucianops/DeepStream-Yolo.git
# Bên trong container DeepStream, đặt CUDA_VER đúng với toolkit trong image:
# make -C DeepStream-Yolo/nvdsinfer_custom_impl_Yolo CUDA_VER=<phien-ban-CUDA>
# cp DeepStream-Yolo/nvdsinfer_custom_impl_Yolo/libnvdsinfer_custom_impl_Yolo.so models/
```

Lệnh build parser cần thực hiện trong container có DeepStream/CUDA. Không suy ra phiên bản toolkit từ dòng “CUDA Version” của `nvidia-smi` (đó là khả năng của driver).

## Mở container để build / chạy

Chạy tại thư mục gốc dự án, trong phiên desktop X11 có `DISPLAY` và `XAUTHORITY`:

```bash
sudo docker run --gpus all -it --rm \
  --network host --ipc host --device /dev/video0 \
  -e DISPLAY="$DISPLAY" -e XAUTHORITY=/tmp/demo.Xauthority \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e __NV_PRIME_RENDER_OFFLOAD=1 \
  -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
  -e __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
  -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
  -v "$XAUTHORITY":/tmp/demo.Xauthority:ro \
  -v "$PWD":/workspace/app -w /workspace/app \
  nvcr.io/nvidia/deepstream:8.0-gc-triton-devel bash
```

Nếu máy không có webcam, bỏ `--device /dev/video0`. Các biến PRIME/EGL ở trên phục vụ cấu hình laptop GPU lai đã thử nghiệm. Không đặt đường dẫn Xauthority rỗng; dùng đường dẫn thực tế của phiên đăng nhập nếu biến chưa có.

Trong container:

```bash
make
./deepstream_faceid_cpp --help
```

## Tạo gallery riêng

Sắp xếp ảnh trên máy, mỗi thư mục ứng với một người:

```text
face_db/
├── person_a/
│   ├── 01.jpg
│   └── 02.jpg
└── person_b/
    └── 01.jpg
```

Trong container hoặc môi trường Python có quyền ghi `/workspace/app/face_gallery`:

```bash
python3 -m pip install insightface onnxruntime opencv-python-headless numpy
python3 scripts/build_gallery.py
```

Script dùng `buffalo_l` với CPU, có thể tải model ở lần đầu. Mỗi ảnh lấy mặt lớn nhất, chuẩn hóa embedding, lấy trung bình theo người rồi chuẩn hóa lại. Kết quả là `face_gallery/gallery.txt`, mỗi dòng chứa tên và 512 số thực. Tạo lại gallery khi thay ảnh hoặc model nhận diện.

**`face_db/` và `face_gallery/` được bỏ qua hoàn toàn bởi `.gitignore`.** Người clone repository cần tự tạo gallery; chương trình không chạy nhận diện khi gallery rỗng/không hợp lệ.

## Webcam và video

Chạy trong container:

```bash
# Webcam /dev/video0, MJPEG 640×480, 30 FPS
./deepstream_faceid_cpp

# Video xử lý nhanh nhất, có hiển thị
./deepstream_faceid_cpp --video /workspace/app/videos/demo.mp4

# Phát video theo tốc độ gốc
./deepstream_faceid_cpp --video /workspace/app/videos/demo.mp4 --realtime

# Đo thông lượng, không mở cửa sổ
./deepstream_faceid_cpp --video /workspace/app/videos/demo.mp4 --headless
```

Chế độ webcam giữ nguyên sau khi bổ sung video. Không dùng `--headless` cùng `--realtime`. Ngưỡng nhận diện nằm ở `THRESHOLD` trong `src/deepstream_faceid.cpp`; sửa xong cần `make` lại. Ngưỡng phát hiện mặt `pre-cluster-threshold=0.45` là tham số khác.

## Tải video mẫu và benchmark tự động

Chạy trên Ubuntu tại thư mục gốc dự án:

```bash
mkdir -p videos
curl -fL --retry 2 \
  https://cdn.jsdelivr.net/gh/intel-iot-devkit/sample-videos@master/face-demographics-walking-and-pause.mp4 \
  -o videos/face-demographics-walking-and-pause.mp4.part && \
mv videos/face-demographics-walking-and-pause.mp4.part videos/face-demographics-walking-and-pause.mp4 && \
touch videos/face-demographics-walking-and-pause.mp4.ready && \
bash scripts/run_video_demo.sh
```

Script yêu cầu mật khẩu `sudo` nếu chưa có quyền Docker; dùng image đã có cục bộ (`--pull=never`). Script build chương trình, chạy có hiển thị rồi chạy `--headless`. Đợi video kết thúc tự nhiên để nhận kết quả đầy đủ; đóng cửa sổ sớm sẽ báo phép đo không hoàn chỉnh. Kết quả ở `videos/benchmark.log`, dòng `[BENCHMARK]`. Script ghi đè log của lượt trước.

Nguồn video: [Intel IoT DevKit sample-videos](https://github.com/intel-iot-devkit/sample-videos), giấy phép **CC BY 4.0**; thông tin ghi công ở `videos/SOURCE.txt`. Video đo FPS không có người đã đăng ký trong gallery mặc định, nên nhãn `Unknown` là điều có thể xảy ra.

## Chuẩn bị đưa lên GitHub

Repository này bỏ qua ảnh, embedding, weights, engine, video cục bộ, log, file build, bản sao lưu và hai repo dependency. `models/labels.txt`, cấu hình và thông tin nguồn video vẫn được giữ.

```bash
git init
git add .gitignore README.md baocao.md Makefile src configs scripts models/labels.txt videos/SOURCE.txt
git status --short
git commit -m "Add DeepStream FaceID with video FPS benchmark"
# Sau khi tạo repo GitHub:
# git remote add origin <URL-repository-cua-ban>
# git branch -M main
# git push -u origin main
```

Nếu ảnh hoặc embedding từng được track trong một repository khác, `.gitignore` không tự loại chúng khỏi lịch sử Git; kiểm tra danh sách staged trước khi commit. Chưa khai báo giấy phép cho mã nguồn ứng dụng của dự án; giấy phép model và dependency được quản lý riêng.
