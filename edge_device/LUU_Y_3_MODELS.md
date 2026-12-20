# Lưu ý khi nạp và chạy ba model trên chip

Ghi ngày 21/11/2026, sau lần chạy `three_models/` trên ESP32-S3 N16R8 (COM3), golden case0. Đây là các điểm phải nhớ khi viết firmware thật.

## 1. Kết quả đã đo

| Model | Nạp | `run()` | Dự đoán cost model | PSRAM thêm khi nạp | Cosine chip vs mô phỏng INT8 |
|---|---|---|---|---|---|
| RetinaFace 224 | 547 ms | **665 ms** | 226 đến 245 ms (dải 96 đến 373) | 858 KB | loc 1,00000; landmark 1,00000; conf 1,00000 |
| MobileFaceNet | 740 ms | 893 ms | 668 ms (dải 284 đến 1018) | 1936 KB | embedding 0,984 |
| Pico 224 | 493 ms | 167 ms | 201 ms (dải 86 đến 307) | 864 KB | 0,998 đến 1,000 (6 output) |

- Cả ba nạp cùng lúc được. Sau khi nạp: PSRAM trống 4531 KB trên 8189 KB, heap nội bộ trống 221 KB. Tổng PSRAM dùng khoảng 3,66 MB, cost model dự đoán khoảng 3,2 MB.
- Chạy xen kẽ 3 vòng x 3 model: PSRAM trống không đổi (4458 KB), không thấy rò bộ nhớ.
- SPIFFS: 2775 KB dùng trên 7522 KB (có cả vector golden).
- Tổng thời gian ba model chạy tuần tự khoảng 1,7 giây một ảnh. Chưa gồm tiền xử lý, giải mã, căn mặt.

## 2. Phải nạp lại đầu vào trước mỗi lần `run()`

esp-dl dùng lại vùng đệm đầu vào cho activation. Nạp ảnh một lần rồi gọi `run()` nhiều lần cho kết quả rác từ lần thứ hai: cosine RetinaFace `output0` rớt xuống 0,04 và MobileFaceNet 0,09. Nạp lại trước mỗi lần thì RetinaFace khớp mô phỏng tuyệt đối. Firmware thật (camera) vốn ghi ảnh mới mỗi khung nên không gặp, nhưng mọi vòng đo hay thử lặp trên cùng ảnh phải làm vậy.

## 3. Điểm lệch cần theo dõi

1. **RetinaFace chậm gấp 2,7 lần dự đoán và ngoài dải sai số** (665 ms so với dải 96 đến 373 ms). Đã đo từng lớp ngày 29/11 (mục 7): nguyên nhân không phải LeakyRelu/Resize (LeakyRelu 13%, Resize 0,3%) mà là Conv (84%), trong đó **một lớp `fpn/merge1/merge1.0` (conv 3x3, 64 kênh, 28x28) chiếm 258 ms, 38% tổng**.
2. **MobileFaceNet 893 ms**, cao hơn con số "thô" 668 ms của cost model. Đo từng lớp (mục 7): PRelu chỉ 78 ms (8,5%), không phải 387 ms như dự đoán; Conv chiếm 821 ms (89%), trong đó một conv 1x1 (128 sang 512 kênh, 14x14) ở `features.14` mất 218 ms.
3. **MobileFaceNet cosine 0,984 so với mô phỏng, dưới ngưỡng cũ 0,995** của `HUONG_DAN_NAP.md`. Đã thử `FA_MFN_OFFSET` 127 và 128 trên chip (mục 8): hai cách làm tròn cho kết quả gần như như nhau, nên làm tròn không phải nguyên nhân. Chip khớp mô phỏng ở mức 0,966 đến 0,984 và cùng mức so với FP32 (0,84 đến 0,90) mà mô phỏng đạt (0,82 đến 0,90). Phải đo trên ảnh thật qua chuỗi căn mặt (`scripts/mobilefacenet/compute_onchip_cosine.py`).
4. **Giải mã box trên chip đã chạy (29/11/2026, case0, case1, case2)**: `three_models/src/detect_decode.c` (bản sao của `scripts/pipeline/decode/`) giải mã trực tiếp đầu ra chip, đối chiếu `board/golden/manifest.json`.
   - RetinaFace: 1 mặt ở cả 3 case, box và 5 landmark trùng danh sách mô phỏng INT8 đến 0,01 px (RetinaFace case0 `(65.85 65.52 169.35 200.08)`, score 1,000). `rf_decode` mất 0,4 đến 0,5 ms.
   - Pico: cùng số vật và cùng lớp với mô phỏng ở 3 case (case0: head 0,881 và phone 0,622; case1: 4 vật; case2: 1 head 0,818). Điểm số trùng; tọa độ lệch 0 đến 4 px ở một vài box (ví dụ phone case1 x2 120 so với 121, head case1 y1 24 so với 20). Cùng kiểu với sai khác làm tròn giữa mô phỏng dựng lại và file nạp, chưa kiểm sâu hơn. `pico_decode` mất khoảng 3 ms.
5. **MobileFaceNet cosine với mô phỏng theo case**: 0,984 (case0), 0,966 (case1), 0,980 (case2); với FP32: 0,89 (case1), 0,84 (case2). Tất cả dưới 0,995, nên vấn đề này kéo dài sang case1 và case2. Vẫn là golden dùng ảnh calibration thay thế nên chưa kết luận.

## 4. Bộ nhớ

- Heap nội bộ còn 221 KB sau khi nạp cả ba. Camera, LCD, Wi-Fi hay buffer DMA sẽ lấy từ phần này; không có nhiều dư địa.
- Khối PSRAM liên tục lớn nhất còn 4,0 đến 4,5 MB, đủ cho khung ảnh camera (một khung RGB565 VGA khoảng 600 KB).
- Mỗi model giữ riêng vùng activation, nên ba model tốn nhiều hơn một model dùng chung. Muốn tiết kiệm có thể nạp và giải phóng theo từng giai đoạn (đổi lấy thêm 0,5 đến 0,7 giây mỗi lần nạp).

## 5. Quy ước định dạng khi nối với phần giải mã

- Đầu ra RetinaFace: `output0` (loc, int8, mũ -4), `592` (landmark, int8, mũ -3), `593` (conf, **float32**, đã softmax). Đưa loc, conf, landmark vào `rf_decode` theo thứ tự đó; đổi int8 sang float bằng q x 2^mũ trước.
- Đầu ra Pico: sáu tensor int8 với mũ khác nhau (xem `board/golden/manifest.json`); score là logit, cần sigmoid.
- Lấy mũ từ tensor lúc chạy: trong esp-dl 3.3.x `tensor->exponent` là đối tượng, ép `(int)` trước khi dùng.
- Đầu vào: RetinaFace mũ 0 (BGR trừ 104, 117, 123); MobileFaceNet mũ -7 (`q = min(v - 127, 127)`); Pico mũ -7 (RGB, v/255). Chi tiết ở mục 2 của `../HUONG_DAN_NAP.md`.

## 6. Môi trường và build

- ESP-IDF 5.5 (PlatformIO `espressif32@6.12.0`), esp-dl 3.3.7. Không dùng platform mới hơn (IDF 6): esp-dl 3.3.7 ghi rõ không hỗ trợ.
- Bảng partition 16 MB: `../board/partitions_3models_16mb.csv` (factory 4M, models 8M).
- `CMakeLists.txt` phải đặt `PROJECT_VER`, nếu không IDF gọi `git describe` và lỗi vì project nằm trong repo git khác.
- Không để shell đứng trong `managed_components/` khi build (Windows khóa thư mục).
- COM3 chỉ một chương trình dùng một lúc; đóng `pio device monitor` trước khi `upload`.
- Lần build đầu tải ESP-IDF và esp-dl, khoảng 10 đến 15 phút; sau đó khoảng 4 phút (lần sửa nhỏ chỉ vài chục giây).

## 7. Đo từng lớp (29/11/2026)

`profile_module(true)` của esp-dl, golden case2. Log gốc: `logs/three_models_case2_profile.log`; tổng hợp theo loại op: `logs/profile_by_op.json`. Tổng các lớp (683 ms RetinaFace, 919 ms MobileFaceNet) khớp `run()` đo riêng (677 và 892 ms).

| Model | Conv | Activation | Khác |
|---|---|---|---|
| RetinaFace 224 | 576 ms (84%), 56 lớp | LeakyRelu 92 ms (13%), 38 lớp | Concat, Relu, Add, Resize, Softmax cộng lại 15 ms |
| MobileFaceNet | 821 ms (89%), 50 lớp | PRelu 78 ms (8,5%), 33 lớp | Add 16 ms |

Số MMAC/s tính từ kích thước lớp (đọc từ ONNX FP32 cùng cấu trúc, không phải từ file `.espdl`):

| Lớp | Hình dạng | Thời gian | MMAC/s |
|---|---|---|---|
| RetinaFace `fpn/merge1/merge1.0` | conv 3x3, 64 sang 64, 28x28 | 258 ms | 112 |
| RetinaFace `fpn/merge2/merge2.0` | conv 3x3, 64 sang 64, 14x14 | 52 ms | 139 |
| RetinaFace `stage1.0.0` | conv 3x3 stride 2, 3 sang 8, ra 112x112 | 90 ms | 30 |
| RetinaFace `stage3.1.3` | conv 1x1, 256 sang 256, 7x7 | 54 ms | 60 |
| MobileFaceNet `features.14 block.0.0` | conv 1x1, 128 sang **512**, 14x14 | 218 ms | 57 |
| MobileFaceNet `features.13 block.0.0` | conv 1x1, 128 sang **256**, 14x14 | 28 ms | 232 |
| MobileFaceNet `features.17.0` | conv 1x1, 128 sang **512**, 7x7 | 54 ms | 59 |

Kết luận có cơ sở: LeakyRelu và PRelu không phải thủ phạm (giả thuyết cũ ở mục 3 sai). Cost model đoán thấp conv của RetinaFace (148 ms so với 576 ms đo) và đoán cao PRelu của MobileFaceNet (387 ms so với 78 ms đo).

Giả thuyết chưa kiểm: conv 1x1 ra 512 kênh chậm gấp khoảng 4 lần mỗi MAC so với ra 256 kênh (57 so với 232 MMAC/s), và hai lớp FPN 3x3 cũng chậm. Có thể do tensor hay trọng số của các lớp đó nằm ở PSRAM thay vì SRAM nội bộ, hoặc do cách esp-dl chia khối cho số kênh lớn. Chưa kiểm bằng vị trí cấp phát. Lớp đầu của RetinaFace (3 kênh vào, 8 kênh ra) chậm vì số kênh nhỏ, không đủ cho SIMD.

## 8. Thử làm tròn đầu vào MobileFaceNet (29/11/2026)

`in.bin` có `q = v - 127`. Firmware thử thêm biến thể `q = v - 128` (trừ 1, kẹp -128) trên cùng ảnh, rồi so embedding chip với mô phỏng INT8 (sim) và FP32. Log: `logs/three_models_case{0,1,2}_profile.log`.

| Case | cosine so với sim, 127 | 128 | so với FP32, 127 | 128 | 127 so với 128 |
|---|---|---|---|---|---|
| 0 | 0,98443 | 0,98101 | 0,88481 | 0,88442 | 0,99381 |
| 1 | 0,96596 | 0,96559 | 0,89915 | 0,89780 | 0,98918 |
| 2 | 0,98039 | 0,98071 | 0,83857 | 0,83278 | 0,99066 |

Hai cách gần như không khác nhau và không cái nào luôn gần hơn. Giữ `FA_MFN_OFFSET` = 127. Phép thử này không cho biết cách nào đúng với lúc calibration; nó chỉ cho biết chênh lệch nhỏ (cosine giữa hai embedding 0,989 đến 0,994).

## 9. Thử cấp SRAM nội bộ cho activation (29/11/2026)

Kiểm giả thuyết ở mục 7. Mặc định `dl::Model(..., max_internal_size = 0)` đặt toàn bộ activation ở PSRAM (đúng với firmware hiện tại). Thử RetinaFace với `max_internal_size` lớn hơn, ngay sau khi boot, case1. Log: `logs/three_models_case1_internal_exp.log`, `logs/three_models_case1_internal_exp64.log`.

| `max_internal_size` | Kết quả |
|---|---|
| 0 | `run()` 667 ms, model giữ 43 KB nội bộ cho cấu trúc của nó |
| 16 KB | `run()` 660 ms, không cải thiện đáng kể |
| 32 KB và 64 KB | **crash** (`root_alloc failed`, `LoadProhibited`): khối nội bộ liền lớn nhất chỉ còn 31 KB |

Điều rút ra:
- Lúc boot SRAM nội bộ trống 180 KB, khối liền lớn nhất 92 KB; sau khi model tự lấy khoảng 40 KB cho cấu trúc, chỉ còn khối 31 KB. Không đủ để đặt activation lớn (đầu vào của `merge1.0` đã là 28x28x64 = 50 KB, chưa tính đầu ra).
- 16 KB không đổi gì, nên giả thuyết "PSRAM là nguyên nhân" chưa được xác nhận mà cũng chưa bị bác bỏ; thử nghiệm không đủ SRAM để phân định. Khả năng khác (cách esp-dl chia khối với số kênh lớn) vẫn mở.
- Cẩn thận: `new dl::Model` với `max_internal_size` quá lớn không trả lỗi mà làm hỏng model và crash khi chạy. Board sẽ lặp reset cho đến khi nạp lại firmware khác.
- Mã thí nghiệm còn trong `three_models/src/main.cpp` (`exp_internal`) nhưng đã tắt lời gọi.
