# Kế hoạch triển khai camera (G8) trên ESP32-S3

Ngày lập: 05/12/2026. Mục tiêu: lấy khung hình từ camera đi kèm board, chạy chuỗi RetinaFace, căn mặt, MobileFaceNet trên chip, in embedding qua serial để đo ngưỡng bằng người thật.

Phạm vi: không làm đăng ký người và so khớp trong firmware; việc đó làm trên PC từ dòng log. Dự án mới `edge_device/camera_test/`, dựng từ `three_models/` (giữ nguyên bản tham chiếu đã kiểm).

## Điều kiện đã chốt

- Camera đi kèm board (ESP32-S3 N16R8), cảm biến **OV3660** (người dùng cho biết 05/12/2026; driver `esp32-camera` hỗ trợ). Bảng chân chưa biết.
- Ảnh camera: dùng QVGA hoặc VGA, ưu tiên RGB565 (chốt lại ở bước 0 sau khi thấy khung hình đầu tiên).
- Bộ nhớ: khung hình vào PSRAM; SRAM nội bộ còn khoảng 61 KB sau khi nạp ba model, không cấp thêm cho activation.
- Cấu hình cache 64 KB, dòng 64 B, icache 32 KB giữ nguyên (đã là mặc định).

## Các bước

| # | Việc | Tiêu chí xong |
|---|---|---|
| 0 | Xác định cảm biến và bảng chân của board; khai báo trong `sdkconfig` và `camera_pins.h` | `esp_camera_init` trả OK, không crash |
| 1 | Chụp và lưu khung hình thô (serial hoặc SPIFFS), xem trên PC | Ảnh đúng màu, đúng hướng; xác định có lỗi byte-swap RGB565 hay không |
| 2 | Tiền xử lý bằng C: RGB565 sang RGB888 (sửa byte-swap), letterbox về 224, chuẩn hoá và lượng tử cho RetinaFace | Tensor đầu vào khớp bản Python trên cùng khung hình (so CRC) |
| 3 | Nối chuỗi: RetinaFace, `rf_decode`, đưa landmark về khung camera, `fa_align_112`, `fa_quantize_mfn`, MobileFaceNet | Chạy liên tục không rò bộ nhớ; in dòng `CHAIN,...` kèm embedding |
| 4 | Đo thời gian và bộ nhớ: thời gian cả vòng (chụp, tiền xử lý, hai model), SRAM và PSRAM trống sau 100 khung | Cả vòng dưới 2 s; không crash, không rò |
| 5 | Script PC: bắt serial, lưu embedding theo người, tính cosine cùng người và khác người, quét ngưỡng 0,25 đến 0,50 | Có phân bố cosine và đường ROC từ camera thật |
| 6 | Thu dữ liệu: 10 đến 20 người, đăng ký 3 đến 5 ảnh, thử ở 0,5, 1 và 2 m, vài mức ánh sáng | Chọn được ngưỡng; so với 0,33 đến 0,35 của cặp chuẩn |

## Yêu cầu cần có trước khi làm tiếp (đang chặn bước 0)

**Tình trạng bước 0 (05/12/2026):** `camera_probe/` đã thử 4 bảng chân phổ biến (Freenove/ESP32-S3-EYE, XIAO Sense, FireBeetle 2, biến thể ESP32-S3-CAM). Cả 4 đều không có thiết bị SCCB trả lời (log `camera_probe/logs_probe.txt`). Nguyên nhân hợp lý nhất là bảng chân của board khác; chưa loại trừ được chân PWDN, RESET hay nguồn camera.

**Cần từ người dùng, một trong ba:**
1. Tên hoặc link sản phẩm của board (shop, mã in trên PCB).
2. Ảnh chụp hai mặt board.
3. Sơ đồ chân hoặc schematic của board.

**Hoặc** cho phép quét I2C: dò mọi cặp GPIO khả dụng (trừ chân flash, PSRAM octal 35 đến 37, USB 19 và 20) khi XCLK đang chạy, để tìm SDA/SCL có thiết bị. Chậm, nhiều lần nạp, có rủi ro đụng chân dành riêng; chỉ làm khi người dùng đồng ý.

**Yêu cầu cho kết quả bước 0:** có đủ bảng chân (XCLK, SDA, SCL, D0 đến D7, VSYNC, HREF, PCLK, PWDN, RESET); `esp_camera_init` trả OK và đọc được PID cảm biến bằng 0x3660; chụp được một khung (kích thước và độ dài đúng với QVGA RGB565: 320x240, 153600 byte). Ghi bảng chân vào bảng trong `README.md`.

**Yêu cầu chung cho các bước sau:**
- Mỗi bước phải có tiêu chí xong như bảng trên, và ghi log vào `camera_test/logs/` để chạy lại được.
- Không sửa `three_models/` và `chain_test/`; làm trong `camera_test/` mới.
- Sau khi dò xong, nạp lại firmware thật (đang có `camera_probe` trên board; nạp lại `pair_test` bằng `-Upload` nếu chạy tiếp 6000 cặp, hiện dừng ở lô 9).
- Dữ liệu người thật (bước 6) chỉ lưu embedding, không lưu ảnh khuôn mặt, trừ khi người tham gia đồng ý.

## Rủi ro cần theo dõi

- Tranh chấp SRAM giữa DMA camera và model (bước 0, 4). Nếu crash, giảm số bộ đệm khung xuống 1 và để khung ở PSRAM.
- Lỗi byte-swap RGB565 (bước 1). Xử lý trước khi chạy model, nếu không cả chuỗi sẽ sai âm thầm.
- Khung hình nhỏ hơn mặt kỳ vọng (mặt trên 96 px, camera dưới 2 m): kiểm ở bước 6 nếu nhiều khung không tìm thấy mặt.
- Landmark INT8 lệch ảnh camera làm cosine thấp hơn số đo trên bộ chuẩn; chỉ đo được ở bước 6.

## Kết quả cần báo cáo

Tỉ lệ tìm thấy mặt trên khung camera, thời gian cả vòng, phân bố cosine cùng người và khác người từ camera, ngưỡng đề xuất và độ chính xác tại ngưỡng đó. Ghi rõ đây là số từ camera thật, tách khỏi 96,8% trên cặp đã căn.

## Cập nhật 19/12/2026: đổi phạm vi sang hướng 2

Người dùng chọn: **chip làm trọn đăng ký và so khớp**, PC chỉ build, nạp, xem log (thay cho "so khớp trên PC" ở trên). Đã dựng `camera_test/` (xem `camera_test/README.md`):
- Đăng ký bằng nút BOOT (5 mẫu, lưu embedding trung bình vào `/spiffs/facedb.bin`); giữ 3 s để xóa. So khớp cosine, ngưỡng 0,34.
- Bước 2 xong trên máy: letterbox C khớp bit với cv2 (30 ảnh × 3 kích thước). Build firmware thành công (RAM tĩnh 59,8%).
- Chưa chạy trên chip: vẫn bị chặn ở bước 0 (bảng chân camera). Bước 5, 6 (ROC, chọn ngưỡng) không còn trong phạm vi; ngưỡng chỉnh tay qua `MATCH_THR`.
