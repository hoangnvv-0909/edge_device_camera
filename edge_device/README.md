# edge_device

Thư mục cho phần chạy trên thiết bị biên (ESP32-S3 N16R8: 16 MB flash, 8 MB PSRAM octal). Hướng dẫn nạp ba model INT8 nằm ở `../HUONG_DAN_NAP.md`; thư mục này đi trước bước đó: xác nhận board và toolchain chạy được.

| Thư mục | Nội dung |
|---|---|
| `hello_board/` | Task 1: firmware thử board (chưa có model) |
| `model_test/` | Task 2: nạp và chạy model Pico bằng esp-dl, đối chiếu với golden |
| `three_models/` | Task 3: nạp đủ ba model cùng lúc |
| `pair_test/` | Task 5: độ chính xác xác minh của MobileFaceNet INT8 trên chip (250 cặp đã căn; kết quả ở `KET_LUAN_SESSION_2026-11-29.md` mục 8) |
| `chain_test/` | Task 4: chuỗi RetinaFace, căn mặt, MobileFaceNet trên ảnh thật (kết quả ở `KET_LUAN_SESSION_2026-11-29.md` mục 7) |
| `LUU_Y_3_MODELS.md` | các điểm cần chú ý khi chạy ba model |

## Hướng dẫn setup thiết bị

Thiết bị đã kiểm: **ESP32-S3 N16R8** (ESP32-S3 rev 2, 2 lõi 240 MHz, 16 MB flash, 8 MB PSRAM octal), cổng serial `COM3` trên máy Windows này. Các tài liệu cũ ghi N8R8; flash thật là 16 MB, PSRAM vẫn 8 MB.

Thông tin đọc được từ chip ngày 05/12/2026 (qua `esptool chip_id` và `flash_id`, cổng `COM4`, USB-Serial/JTAG, VID:PID 303A:1001): ESP32-S3, WiFi và BLE, PSRAM nhúng 8 MB, thạch anh 40 MHz, flash 16 MB (nhà sản xuất `c2`, mã `2018`, quad). **Tên board và model cảm biến camera: chưa xác định.** Hai thông tin này không đọc được từ máy tính; cần đọc chữ in trên board hoặc dò từ firmware (xem `PLAN_CAMERA.md`, bước 0). Điền vào đây khi biết:

| Mục | Giá trị |
|---|---|
| Tên board | ESP32-S3-N16R8 (tên module chip; tên board thương mại chưa biết) |
| Cảm biến camera | OV3660 (theo người dùng, 05/12/2026) |
| Bảng chân camera | (chưa biết; đã thử 4 bảng chân phổ biến, không có thiết bị SCCB nào trả lời, xem `camera_probe/logs_probe.txt`) |

1. **Cài công cụ**: Python, rồi `pip install platformio` (kiểm: `pio --version`). Không cần cài ESP-IDF riêng; PlatformIO tự tải toolchain ở lần build đầu (cần mạng, vài phút).
2. **Cắm board**: cáp USB dữ liệu vào cổng UART. Kiểm tra `pio device list` thấy một cổng `COMx` (hiện là `COM3`; số cổng có thể đổi khi cắm cổng khác).
3. **Cấu hình theo board** (đã đặt sẵn trong `hello_board/platformio.ini`):
   - `board_upload.flash_size = 16MB` và `board_build.partitions = default_16MB.csv`
   - `board_build.arduino.memory_type = qio_opi` (bắt buộc cho PSRAM octal 8 MB)
   - `monitor_speed = 115200`
4. **Nạp và xem log**: `pio run -t upload` rồi `pio device monitor -b 115200` (thoát bằng Ctrl+C).
5. **Xác nhận**: log phải có flash 16384 KB, PSRAM 8192 KB, PSRAM test 0 lỗi.

Lưu ý khi chuyển sang nạp ba model (`../HUONG_DAN_NAP.md`): file đó và `../board/partitions_3models.csv` viết cho flash 8 MB. Dùng được trên board 16 MB, nhưng phải đặt `CONFIG_ESPTOOLPY_FLASHSIZE_16MB=y` nếu muốn tận dụng đủ flash, và bảng partition phải khớp kích thước flash đã khai báo. Dòng `mode:DIO` trong log boot của ROM là bình thường, không phải lỗi cấu hình PSRAM.

Kết quả đo ngày 21/11/2026 trên board này (làm mốc so sánh sau):

| Mục | Giá trị |
|---|---|
| Heap trống lúc khởi động | 335 KB |
| PSRAM trống | 8188 KB |
| PSRAM ghi+đọc 4 MB | 383 ms, 0 lỗi |
| CPU int8 MAC, C thuần | 26,5 MMAC/s (772 ms cho 20,48 M MAC) |

## Task 1: hello_board

Firmware (PlatformIO, Arduino) làm 4 việc:
1. In model chip, số lõi, tần số, dung lượng flash, heap, PSRAM.
2. Cấp phát 4 MB trong PSRAM, ghi rồi đọc lại, báo số lỗi và thời gian.
3. Đo CPU thô: 20,48 triệu MAC int8 bằng C thuần (không SIMD, nên thấp hơn nhiều so với esp-dl).
4. Nháy LED RGB onboard và in `tick` mỗi giây.

### Chuẩn bị

```powershell
pip install platformio
pio --version
```

- Cắm cáp USB **dữ liệu** vào cổng **UART** (cổng ghi "UART"/COM) của board. Nếu máy không thấy cổng COM, thử cổng USB còn lại, hoặc cài driver CP210x/CH340 tùy board.
- Kiểm tra cổng: `pio device list` (Windows hiện `COMx`).

### Nạp và chạy

```powershell
cd edge_device\hello_board
pio run -t upload
pio device monitor -b 115200
```

Nếu có nhiều cổng, thêm `--upload-port COM5` và `--port COM5`. Nếu nạp báo lỗi kết nối: giữ nút **BOOT**, bấm **RST** một lần rồi thả BOOT, rồi chạy lại lệnh upload.

### Kết quả mong đợi

```
Chip       : ESP32-S3 rev 2, 2 core, 240 MHz
Flash      : 16384 KB
PSRAM total: 8192 KB (free ~8188 KB)
PSRAM OK
PSRAM test : 4 MB ghi+đọc, 0 loi, ...
CPU bench  : ...
tick 0 ...
```

Đạt khi: flash 16384 KB, PSRAM khoảng 8 MB, PSRAM test 0 lỗi, LED nháy. Đã đạt trên board hiện có (trừ LED, chưa xác nhận).

### Xử lý sự cố

| Triệu chứng | Cách xử lý |
|---|---|
| Không có cổng COM | cáp chỉ sạc, hoặc cắm nhầm cổng; thử cáp/cổng khác, cài driver |
| `Failed to connect` | giữ BOOT, bấm RST, thả BOOT, nạp lại |
| Boot lặp, log `PSRAM ID read error` | board là N8R2/N16R8 hoặc cấu hình sai: đổi `board_build.arduino.memory_type` (`qio_qspi` cho R2) |
| `PSRAM KHONG THAY` | như trên |
| Flash báo khác 16384 KB | board khác loại (N8R8 báo 8192); chỉnh `flash_size` và `partitions` cho khớp |
| LED không sáng, serial vẫn chạy | đổi `RGB_PIN` thành 38 (board v1.1) trong `src/main.cpp` hoặc thêm `-DRGB_PIN=38` vào `build_flags` |
| Ký tự rác trên monitor | `monitor_speed` phải là 115200 |

### Bước tiếp theo

1. Khi Task 1 đạt, làm theo `../HUONG_DAN_NAP.md` (bảng partition `../board/partitions_3models.csv`, nạp ba model qua SPIFFS).
2. Task 2 đề xuất: nạp một model, đưa `../board/golden/*/input_int8.bin` vào, in đầu ra thô và đối chiếu với golden; đo thời gian `run()`.

Ghi chú: firmware này chưa được chạy trên board thật trong phiên viết nó. Nếu có lỗi build hay nạp, ghi lại log để sửa.

## Task 2: model_test (nạp và chạy một model Pico)

Mục tiêu: xác nhận file `.espdl` nạp và chạy được trên chip bằng esp-dl, đo thời gian `run()` và bộ nhớ, so đầu ra với vector golden.

### Hiểu việc "nạp"

Có hai thứ nạp riêng vào flash 16 MB:

| Thứ nạp | Lệnh | Vào đâu | Nạp lại khi |
|---|---|---|---|
| Firmware (code C++ và esp-dl) | `pio run -t upload` | partition `factory` (4 MB) | sửa code |
| Dữ liệu: `model.espdl`, `input_int8.bin`, `sim_*.bin`, `fp32_*.bin` | `pio run -t uploadfs` | partition `models` (SPIFFS 8 MB) | đổi model hoặc dữ liệu |

File `.espdl` không nằm trong firmware; firmware mở nó lúc chạy từ `/spiffs/model.espdl`. Đổi model chỉ cần `uploadfs`.

### Các bước (đã chạy được trên board N16R8, COM3)

1. Đóng mọi chương trình đang giữ cổng COM (cửa sổ `pio device monitor` cũ gây lỗi `Access is denied`).
2. Chép model và vector golden vào `data/`:
   ```powershell
   cd edge_device\model_test
   py prep_data.py            # mặc định case0; có thể đưa case1, case2
   ```
3. Build (lần đầu mất khoảng 10 đến 15 phút vì tải ESP-IDF 5.5 và esp-dl 3.3.7; các lần sau khoảng 4 phút khi sửa code):
   ```powershell
   pio run
   ```
4. Nạp firmware rồi dữ liệu:
   ```powershell
   pio run -t upload --upload-port COM3
   pio run -t uploadfs --upload-port COM3
   ```
5. Xem log (nếu không thấy gì, bấm nút RST trên board):
   ```powershell
   pio device monitor -b 115200 --port COM3
   ```

Log cần thấy: `Files in /spiffs` liệt kê 14 file; `Load model`; `run(): ... ms`; mỗi output hai dòng so với `sim` và `fp32`. Đổi sang model khác: sửa `prep_data.py` (tên file model và thư mục golden) rồi chạy lại bước 2 và `uploadfs`; code `main.cpp` đọc tên output từ model nên không phải sửa.

### Lưu ý kỹ thuật

- `CMakeLists.txt` đặt sẵn `PROJECT_VER` để IDF không gọi `git describe` (project nằm trong repo git khác sẽ lỗi `head-ref`).
- `sdkconfig.defaults` tắt watchdog idle của CPU0 vì `run()` chiếm CPU 0 hàng trăm ms.
- Không để shell đứng trong `managed_components/` khi build: Windows khóa thư mục và lần cấu hình sau lỗi `WinError 32`.
- **Phải nạp lại ảnh vào tensor đầu vào trước MỖI lần `run()`.** esp-dl dùng lại vùng đệm đầu vào cho activation, nên chạy lần hai trên cùng buffer là chạy trên dữ liệu rác. Lần chạy đầu của Task 2 bỏ sót điều này và cho cosine sai (0,85 ở box0 của Pico); đã sửa trong `src/main.cpp`.
- Cảnh báo "3.3.7 yanked, do not support idf v6.0" có thể bỏ qua: project dùng IDF 5.5. Đừng đổi sang platform dùng IDF 6.
- Trong esp-dl 3.3.x `tensor->exponent` là đối tượng `ExponentInfo`, không phải `int`; ép `(int)` trước khi in.

### Kết quả đo ngày 21/11/2026 (Pico 224, golden case0)

Số liệu lấy từ lần chạy Task 3 (cùng file model Pico, cùng golden case0, nạp ảnh trước mỗi lần chạy). Bản `model_test` đã sửa cùng lỗi nhưng chưa nạp lại lên chip để chạy.

| Mục | Giá trị | Ghi chú |
|---|---|---|
| `run()` | 167 ms | cost model dự đoán 201 ms (dải 86 đến 307) |
| PSRAM thêm khi nạp | 864 KB | gồm trọng số, bản sao file và vùng activation |
| Op `Split` | chạy được | trước đó chưa kiểm trên chip |

Độ khớp đầu ra (cosine, chip so với mô phỏng INT8): box0 0,9992; box1 0,9983; box2 1,0000; score0 0,9996; score1 0,9992; score2 0,9997. Chip khớp mô phỏng; mức lệch còn lại (maxabs 0,7 đến 3,5 trong thang logit) là sai khác làm tròn giữa mô phỏng dựng lại và file nạp.

### Bước tiếp theo

Task 3 (`three_models/`, `../LUU_Y_3_MODELS.md`) đã nạp đủ ba model và giải mã box trên chip, khớp danh sách phát hiện trong `manifest.json` ở case0, case1, case2. Việc còn lại: đo từng lớp RetinaFace (665 ms so với dự đoán 245 ms), kiểm MobileFaceNet trên ảnh thật qua căn mặt, rồi ghép camera.

## Task 3: three_models (nạp đủ ba model)

Nạp RetinaFace, MobileFaceNet và Pico cùng lúc, chạy từng cái, đo thời gian và bộ nhớ, so với golden. Các điểm cần chú ý nằm ở `LUU_Y_3_MODELS.md`; chạy giống Task 2, trong thư mục `three_models/`:

```powershell
cd edge_device\three_models
py prep_data.py            # mặc định case0; có thể đưa case1, case2
pio run
pio run -t upload --upload-port COM3
pio run -t uploadfs --upload-port COM3
pio device monitor -b 115200 --port COM3
```

Tên file trong SPIFFS: `rf_`, `mf_`, `pc_` + `model.espdl`, `in.bin`, `s_<tensor>.bin` (mô phỏng), `f_<tensor>.bin` (FP32). Board hiện đang giữ firmware Task 3 (có giải mã box) và dữ liệu case2.

Lưu ý: ngày 29/11 board xuất hiện ở **COM4** (`pio device list`), không phải COM3; thay `--upload-port` cho đúng. Đổi case chỉ cần `py prep_data.py caseN` rồi `pio run -t uploadfs`, không phải build lại.
