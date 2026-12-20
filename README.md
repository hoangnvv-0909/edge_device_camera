# edge_device_camera

Nhận diện khuôn mặt chạy trên **ESP32-S3 N16R8** (16 MB flash, 8 MB PSRAM) với camera **OV3660**. Chuỗi xử lý: RetinaFace-MobileNet0.25 (224, INT8), căn mặt 5 điểm bằng C, MobileFaceNet (INT8, embedding 128 chiều). Phần mã lấy từ dự án luận văn; cấu trúc thư mục giữ nguyên để các đường dẫn tương đối trong script vẫn chạy.

## Kết quả chính (đo trên chip)

| Hạng mục | Số liệu | Nguồn |
|---|---|---|
| Thời gian model (cache dữ liệu 64 KB) | RetinaFace 288 ms, MobileFaceNet 289 ms, Pico 122 ms | `edge_device/KET_LUAN_SESSION_2026-11-29.md` mục 11 |
| Cả vòng camera (chụp, tiền xử lý, hai model, so khớp) | 0,67 s/khung | `edge_device/camera_test/logs/` |
| Căn mặt bằng C so với Python | khớp bit 32/32 ảnh | `results/chain_test/` |
| Letterbox bằng C so với cv2 | khớp bit (30 ảnh × 3 kích thước) | `edge_device/camera_test/README.md` |
| Xác minh 250 cặp đã căn | chip 96,8%, FP32 97,2% | `results/pair_test/summary.json` |
| Xác minh 6000 cặp (CelebA, 3000/3000) | chip 95,2% ± 0,9, FP32 96,4% ± 0,8; TAR tại FAR 1%: chip 89,9%, FP32 93,6% | `results/pair_test/summary_6000pairs.json` |
| Ngưỡng trên chip | 0,34: FAR 4,0%, FRR 5,6%; 0,40: FAR 1,1%, FRR 9,7% | `results/pair_test/threshold_table_6000pairs.json` |
| Nhận diện bằng camera (1 người đăng ký) | 133/134 khung đúng, cosine TB 0,76; chưa thử người lạ | `edge_device/camera_test/logs/enroll3.log` |

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `edge_device/camera_test/` | **Firmware cuối:** camera, phát hiện, căn mặt, embedding, đăng ký bằng nút BOOT, so khớp trên chip. Xem README trong thư mục |
| `edge_device/camera_probe/` | Dò bảng chân và cảm biến camera (quét I2C, đọc PID) |
| `edge_device/three_models/` | Nạp đồng thời ba model, kiểm đầu ra với golden, đo thời gian từng lớp; chế độ chuỗi trên ảnh thật |
| `edge_device/chain_test/` | Chuỗi RetinaFace, căn mặt, MobileFaceNet trên ảnh thật (bản tham chiếu) |
| `edge_device/pair_test/` | Đo độ chính xác xác minh trên chip theo cặp ảnh đã căn |
| `edge_device/hello_board/`, `model_test/` | Kiểm board và một model đơn lẻ |
| `models/` | Model INT8 `.espdl` (esp-dl 3.3.7) và MobileFaceNet FP32 `.onnx` (để so sánh) |
| `board/golden/` | Vector đầu vào và đầu ra mô phỏng/FP32 cho từng model |
| `scripts/` | Phần Python dùng chung: căn mặt, giải mã, metric xác minh |
| `datasets/usecase/pairs.txt` | Danh sách 6000 cặp (chỉ đường dẫn, không có ảnh) |

## Tái hiện

Công cụ: Python 3.12 (`numpy`, `opencv-python`, `onnxruntime`), `pip install platformio`. Lần build đầu PlatformIO tự tải ESP-IDF 5.5 và các component (`esp-dl` 3.3.7, `esp32-camera` 2.2.0).

**Camera (không cần dataset):**
```
cd edge_device/camera_test
py prep_data.py
pio run -t uploadfs --upload-port COMx
pio run -t upload --upload-port COMx
pio device monitor -b 115200 --port COMx
```
Bảng chân camera ở `src/camera_pins.h` (đang là Freenove/ESP32-S3-EYE, đã kiểm với board này). Bấm BOOT để đăng ký, giữ BOOT 3 giây để xóa.

**Đo cặp (cần dataset):** đặt ảnh đã căn 112×112 vào `datasets/usecase/recognition/aligned/` theo đúng đường dẫn trong `pairs.txt`, rồi:
```
cd edge_device/pair_test
py prep_pairs.py --plan --pairs 6000
& .\run_pairs.ps1 -Port COMx -Upload
py analyze_pairs.py logs/pair_batch*.log
```

## Dữ liệu không đưa vào repo

Ảnh khuôn mặt lấy từ **CelebA** (Liu và cộng sự, "Deep Learning Face Attributes in the Wild", ICCV 2015). Giấy phép CelebA chỉ cho dùng phi thương mại cho nghiên cứu và không cho phân phối lại, nên repo chỉ chứa danh sách cặp; tải CelebA từ trang chính thức. Log camera chỉ có điểm số và cosine, không có ảnh hay embedding của người được thử.
