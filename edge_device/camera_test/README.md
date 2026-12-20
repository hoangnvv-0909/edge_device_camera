# camera_test: nhận diện mặt chạy trọn trên chip (hướng 2, 19/12/2026)

Chip làm hết: chụp, tìm mặt (RetinaFace), căn mặt, tính embedding (MobileFaceNet), đăng ký và so khớp. PC chỉ build, nạp, xem log.

## Việc bạn cần làm

1. **Kiểm cáp camera**: cáp dẹt cắm hết vào khe, chốt khóa đóng, mặt tiếp xúc đúng chiều.
2. **Bảng chân**: nếu biết board thật, sửa `src/camera_pins.h` (đang để bảng chân Freenove/ESP32-S3-EYE, bảng mà `camera_probe` thử ngày 05/12 thì không thấy cảm biến). Nếu không biết, gửi cho Claude tên board hoặc ảnh hai mặt board.
3. **Cắm board** (cổng COM4 hoặc xem `pio device list`), rồi trong thư mục này:
   ```
   py prep_data.py
   pio run -t uploadfs --upload-port COM4     # chỉ lần đầu; xóa luôn CSDL mặt trên chip
   pio run -t upload --upload-port COM4
   pio device monitor -b 115200 --port COM4
   ```
4. **Đọc log khởi động**:
   - `CAM_OK,PID=0x3660`: camera chạy, sang bước 5.
   - `CAM_FAIL`: sai bảng chân hoặc lỗi cáp, quay lại bước 1 và 2.
5. **Thử nhận diện**:
   - Đứng trước camera khoảng 0,5 đến 1 m. Thấy dòng `REC,...` nghĩa là đã tìm được mặt.
   - Bấm nhanh nút **BOOT** để đăng ký: chip lấy 5 mẫu, in `ENROLL_DONE,id=1`.
   - Sau đó chip in `REC,<khung>,1,<cosine>,...` khi nhận ra bạn, và `REC,...,unknown,...` với người lạ.
   - Giữ BOOT từ 3 giây trở lên để xóa toàn bộ người đã đăng ký.
6. **Gửi lại log** (khoảng 100 khung trở lên) để Claude kiểm thời gian, bộ nhớ và ngưỡng.

## Dòng log

| Dòng | Ý nghĩa |
|---|---|
| `REC,khung,id/unknown,cos,score,mặt_px,T,grab,pre,rf,align,mf,tổng` | Kết quả một khung; thời gian tính bằng ms |
| `NOFACE,khung,sang=` | Không thấy mặt; độ sáng trung bình 0 đến 255 |
| `ENROLL_SKIP` | Mẫu bị bỏ: mặt nhỏ, mờ, hoặc nhiều hơn một mặt |
| `MEM,khung,SRAM_KB,PSRAM_KB` | In mỗi 50 khung; hai số phải đứng yên nếu không rò bộ nhớ |

## Chỉnh nếu có lỗi (đầu `src/main.cpp`)

| Hiện tượng | Sửa |
|---|---|
| Không bao giờ thấy mặt, độ sáng bình thường | Màu có thể sai: đổi `RGB565_BIG_ENDIAN` sang 0. Ảnh có thể bị lộn ngược: bỏ `set_vflip` |
| Crash khi chạy model | `FB_COUNT` đổi sang 1 |
| Mặt quá nhỏ khi đứng xa | `FRAME_SIZE` đổi sang `FRAMESIZE_VGA` |
| Nhận nhầm người hoặc không nhận ra | Chỉnh `MATCH_THR` (mặc định 0,34, lấy từ đo cặp ảnh đã căn; camera thật có thể khác) |

## Đã kiểm khi chưa có board

- Letterbox bằng C (`src/cam_preproc.c`) khớp bit với `cv2.resize` cộng letterbox trong `chain_test/prep_chain.py`, trên 30 ảnh × 3 kích thước (320x240, 640x480, gốc): lệch 0 LSB.
- Căn mặt, giải mã và hai model giữ nguyên bản đã kiểm trong `three_models`.

Chưa kiểm: phần camera (thứ tự byte RGB565, chiều lật ảnh), thời gian cả vòng và độ chính xác trên người thật.
