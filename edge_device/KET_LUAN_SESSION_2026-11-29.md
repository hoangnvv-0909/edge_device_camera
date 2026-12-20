# Kết luận session 29/11/2026 (thiết bị biên ESP32-S3)

Tổng hợp những gì đã làm, đo và kết luận trong session này. Chi tiết kỹ thuật nằm ở `LUU_Y_3_MODELS.md` (mục 3, 4, 7, 8, 9) và `README.md`.

## 0. Chốt cuối session

| # | Kết luận | Số liệu | Mức chắc chắn |
|---|---|---|---|
| 1 | Chuỗi trên chip đúng: giải mã box khớp golden (3 case); crop căn mặt bằng C khớp bit Python trên 32 ảnh thật | 32/32 tìm thấy mặt, 32/32 CRC khớp | Đã đo |
| 2 | **MobileFaceNet INT8 trên chip xác minh gần bằng FP32** | 96,8% (chip) so với 97,2% (FP32), 250 cặp, sai số chuẩn khoảng 1,1 điểm | Đã đo, mẫu nhỏ |
| 3 | Embedding INT8 lệch FP32 theo hướng **cosine cao hơn** (median +0,08), nên ngưỡng phải chọn lại trên chip: khoảng 0,33 đến 0,35, không phải 0,23 của FP32 | impostor trung bình 0,141 (chip) so với 0,007 (FP32) | Đã đo |
| 4 | Thời gian vượt dự đoán, do Conv chứ không do activation: RetinaFace 678 ms, MobileFaceNet 903 ms, Pico 168 ms; phần ngoài model khoảng 20 ms; một ảnh khoảng 1,6 s cho hai model | profile từng lớp | Đã đo |
| 5 | `FA_MFN_OFFSET` 127 và 128 không khác nhau; giữ 127 | cosine giữa hai bản 0,989 đến 0,994 | Đã đo |
| 6 | Cấp SRAM nội bộ cho activation không khả thi (khối liền chỉ 31 KB) | 16 KB không đổi, 32 KB trở lên crash | Đã đo; nguyên nhân chậm của conv vẫn chưa rõ |

**Phán đoán về merge `chain_test` vào `three_models`:** cơ chế chuỗi đã đúng và model nhận diện dùng được, nên merge được. Cảnh báo kèm theo: ngưỡng quyết định của firmware phải đặt theo số đo INT8 trên chip (mục 8), và còn thiếu camera thật, đo tải ánh sáng và ảnh chưa căn do người thật chụp. Mình (Claude) chỉ nêu đánh giá; việc merge là quyết định của người làm luận văn. **Cập nhật 05/12: bạn đã quyết merge và đã thực hiện (mục 10), mới build, chưa chạy trên chip.**

## 1. Việc đã làm

1. Đọc lại hiện trạng (`HUONG_DAN_NAP.md`, `scripts/pipeline/pipeline.md`, `edge_device/`).
2. Sửa lỗi README: `cd edge_device\three_models` (trước bị ký tự tab thay `\t`).
3. Thêm giải mã box vào firmware `edge_device/three_models/src/` (`detect_decode.c/h` chép từ `scripts/pipeline/decode/`, `main.cpp` đổi int8 sang float rồi gọi `rf_decode`, `pico_decode`). Build, nạp, chạy case0, case1, case2.
4. Thêm phép thử làm tròn đầu vào MobileFaceNet (`q = v-127` so với `v-128`) và đo từng lớp (`profile_module`) vào firmware; chạy cả ba case.
5. Cập nhật `LUU_Y_3_MODELS.md`, `edge_device/README.md`, `HUONG_DAN_NAP.md`.

## 2. Kết luận

| # | Kết luận | Mức chắc chắn |
|---|---|---|
| 1 | Giải mã box trên chip khớp danh sách phát hiện mô phỏng INT8 trong `manifest.json` ở cả 3 case. RetinaFace: 1 mặt, box và landmark trùng đến 0,01 px. Pico: cùng số vật, cùng lớp, cùng điểm. | Đã đo |
| 2 | Pico lệch tọa độ 0 đến 4 px ở vài box (ví dụ phone case1 x2: chip 120, golden 121). Nhiều khả năng do golden là mô phỏng dựng lại, không trùng bit với file nạp. | Giả thuyết, chưa kiểm |
| 3 | Chi phí giải mã nhỏ: `rf_decode` 0,4 đến 0,5 ms, `pico_decode` khoảng 3 ms. | Đã đo |
| 4 | **LeakyRelu và PRelu không phải nguyên nhân chậm.** RetinaFace: Conv 84%, LeakyRelu 13%. MobileFaceNet: Conv 89%, PRelu 8,5%. Giả thuyết cũ trong `LUU_Y_3_MODELS.md` là sai. | Đã đo |
| 5 | RetinaFace: lớp `fpn/merge1/merge1.0` (conv 3x3, 64 kênh, 28x28) một mình mất 258 ms (38% tổng). Cost model đoán conv RetinaFace 148 ms, thực tế 576 ms. | Đã đo |
| 6 | MobileFaceNet: conv 1x1 ra 512 kênh (`features.14`, `features.17`) chậm khoảng 4 lần mỗi MAC so với ra 256 kênh (57 so với 232 MMAC/s). Cost model đoán PRelu 387 ms, thực tế 78 ms. | Đã đo; nguyên nhân chưa biết |
| 7 | Làm tròn đầu vào MobileFaceNet (127 hay 128) gần như không ảnh hưởng embedding (cosine giữa hai bản 0,989 đến 0,994). Giữ `FA_MFN_OFFSET` = 127. | Đã đo |
| 8 | MobileFaceNet cosine với mô phỏng là 0,984, 0,966, 0,980 (case0, 1, 2), dưới ngưỡng cũ 0,995, và không do làm tròn. Chip khớp mô phỏng ở mức tương đương mô phỏng khớp FP32 (0,82 đến 0,90). Phần lệch nhiều khả năng đến từ golden dùng ảnh calibration thay thế, chưa phải lỗi chip. Ngưỡng 0,995 có thể đặt quá chặt cho golden này. | Giả thuyết, cần ảnh thật |
| 9 | Thời gian `run()` ổn định giữa các lần: RetinaFace 677 ms, MobileFaceNet 892 ms, Pico 168 ms. Ba model tuần tự khoảng 1,7 s một ảnh, chưa tính tiền xử lý. | Đã đo |

## 3. Giả thuyết chưa kiểm về hiệu năng

Các lớp chậm có thể có tensor hay trọng số ở PSRAM thay vì SRAM nội bộ, hoặc esp-dl chia khối không tốt với số kênh lớn. Chưa kiểm bằng vị trí cấp phát. Lớp đầu RetinaFace (3 sang 8 kênh) chậm vì ít kênh nên SIMD không đủ đầy (30 MMAC/s).

## 4. Việc còn lại

1. Kiểm giả thuyết ở mục 3, ví dụ xem esp-dl đặt bộ đệm của `merge1.0` ở đâu, hoặc thử đổi cấu hình bộ nhớ cho RetinaFace. Có thể chỉnh lại cost model theo số đo từng lớp (hai hệ số sai nhiều nhất: conv RetinaFace và PRelu MobileFaceNet).
2. Đo MobileFaceNet trên ảnh thật qua chuỗi căn mặt (`scripts/mobilefacenet/compute_onchip_cosine.py`) để kết luận mục 8.
3. Tìm nguyên nhân Pico lệch tọa độ vài px (mục 2): so mô phỏng dựng lại với file nạp thật.
4. Ghép firmware: camera, letterbox và chuẩn hoá bằng C, đưa tọa độ về khung camera, căn mặt trên chip, so khớp và quyết định. `wkdepl` còn bug byte-swap RGB565.
5. Ba model tuần tự đã mất 1,7 s một ảnh; mục tiêu là 2 s cho cả chuỗi, nên chỉ còn khoảng 0,3 s cho tiền xử lý, giải mã, căn mặt. Cần đo phần ngoài model, và giảm thời gian conv (mục 1) là đòn bẩy lớn nhất.

## 5. Dấu vết để chạy lại

- Board: ESP32-S3 N16R8, hôm nay ở **COM4** (không còn COM3).
- Đổi case: `py prep_data.py caseN` rồi `pio run -t uploadfs --upload-port COM4` (không cần build lại).
- Nạp firmware: `pio run -t upload --upload-port COM4`.
- Đọc log: dùng `pio device monitor -b 115200 --port COM4`, hoặc bắt serial bằng PowerShell như đã làm (giữ RTS thấp để không giữ chip ở reset).
- Log gốc: `logs/three_models_case{0,1,2}_profile.log`; tổng hợp theo op: `logs/profile_by_op.json` (từ case2).
- Hình dạng lớp lấy từ ONNX FP32 (`models/fp32/*.onnx`) vì Python mặc định không có `esp_ppq`; đã cài `onnx` tạm vào thư mục TEMP, không đụng môi trường Python chính.
- Board đang giữ firmware có giải mã, thử offset và profile, cùng dữ liệu case1.
- (Lúc đó) chưa commit gì. **Cập nhật 05/12: đã commit, xem mục 10.**

## 6. Bổ sung: thử cấp SRAM nội bộ cho activation

Kết quả (chi tiết ở `LUU_Y_3_MODELS.md` mục 9):

- Mặc định toàn bộ activation nằm ở PSRAM (`max_internal_size = 0`). Cấp 16 KB nội bộ: RetinaFace 667 sang 660 ms, không đổi đáng kể.
- Cấp 32 KB trở lên bị crash vì khối SRAM liền còn trống chỉ 31 KB (180 KB trống lúc boot, model tự giữ khoảng 40 KB). Giả thuyết bộ nhớ ở mục 3 vì vậy chưa kiểm được: không có đủ SRAM để phân định. Không kết luận được là PSRAM hay không.
- Hệ quả thực tế: tối ưu bằng cách đưa activation vào SRAM không khả thi trên cấu hình này. Hướng còn lại là giảm tải conv (đổi kiến trúc, hạ kênh, hoặc đặt lại độ phân giải) hoặc xem cách esp-dl tối ưu conv 3x3 / conv 1x1 nhiều kênh.
- Board đang giữ firmware ổn định (thí nghiệm tắt), dữ liệu case1; sau khi crash lặp đã nạp lại và xác nhận 677 / 892 / 168 ms.

## 7. Chuỗi trên chip với ảnh thật: project `chain_test/`

Project mới `edge_device/chain_test/` (không đụng `three_models/`): RetinaFace → `rf_decode` → đưa landmark về ảnh gốc → `fa_align_112` (C) → `fa_quantize_mfn` → MobileFaceNet → in embedding ra serial. 32 ảnh thật từ `datasets/usecase/detection/images` (seed 7), chia 5 lô vì SPIFFS. Kết quả đầy đủ: `results/chain_test/summary.json`; log: `chain_test/logs/chain_batch{0..4}.log`; phân tích: `chain_test/analyze_chain.py`.

| Chỉ số (32 ảnh) | Kết quả |
|---|---|
| Tìm thấy mặt | 32/32 |
| Crop 112x112 từ C trên chip so với Python (cùng landmark, CRC32) | **32/32 khớp bit** |
| NME landmark RetinaFace INT8 trên chip so với CelebA (median) | 0,086 |
| cosine(embedding chip, FP32 của crop Python cùng landmark), median / p10 / min | **0,833** / 0,775 / 0,730 |
| cosine(embedding chip, FP32 của crop CelebA), median | 0,784 |
| cosine(FP32 crop landmark chip, FP32 crop CelebA), median (chỉ ảnh hưởng của landmark) | 0,947 |
| Thời gian: RetinaFace / giải mã+chuyển float / căn mặt / MobileFaceNet | 678 / 5 / 14 / 903 ms |

Kết luận:
1. **Cơ chế chuỗi đúng.** Giải mã, đưa tọa độ về ảnh gốc, căn mặt và lượng tử đầu vào cho ra crop đúng từng bit; không ảnh nào mất mặt hay lỗi. Phần ngoài hai model chỉ tốn khoảng 20 ms, nên ngân sách 2 s chủ yếu do hai model (1,58 s).
2. **Embedding INT8 trên chip lệch FP32 nhiều** (cosine median 0,83 trên cùng crop, mọi ảnh dưới 0,9). Mô phỏng PC trước đó (`MODELS_INT8.md`, `e2e_int8_sim.py`) cho 0,947; golden mô phỏng cũng chỉ 0,82 đến 0,90. Nghĩa là chip khớp golden nhưng thấp hơn mô phỏng use-case. Chưa giải thích được: nghi ngờ file nạp được calibration bằng danh sách khác (CASIA 512 ảnh, không có trong repo) so với bản mô phỏng dựng lại, nhưng chưa kiểm.
3. **Không có số nhận diện thật.** Đây là độ nhất quán embedding, không phải độ chính xác xác minh. Mô phỏng INT8 không chạy được ở đây (thiếu `esp_ppq`), nên chưa so được với embedding mô phỏng của cùng ảnh.
4. Ảnh gốc giới hạn ≤ 700 KB RGB888 (cỡ gần khung camera QVGA/VGA) vì SPIFFS; ảnh to hơn không nạp được. Không loại trừ ảnh calibration của RetinaFace (64 ảnh trong 2000; kỳ vọng khoảng 1 ảnh trùng).
5. Lô 3 lần đầu chỉ bắt được 3 dòng (không có `CHAIN_DONE`); chạy lại cho đủ 7/7. Nhiều khả năng là lỗi bắt serial, chưa xác nhận.

Việc nên làm tiếp (đã làm ở mục 8): đo độ chính xác xác minh thật của file nạp trên chip bằng cặp ảnh đã căn của use-case (`datasets/usecase/pairs.txt`). Kết quả: xác minh vẫn tốt, nên cosine 0,83 so với FP32 phần lớn là dịch chuyển có hệ thống, không phải mất khả năng phân biệt.

## 8. Độ chính xác xác minh thật trên chip: project `pair_test/`

Project `edge_device/pair_test/` (chỉ nạp MobileFaceNet) chạy các cặp ảnh đã căn sẵn của use-case trên chip: 250 cặp cân bằng (125 cùng người, 125 khác người, seed 11) từ `datasets/usecase/pairs.txt`, 494 ảnh duy nhất, 5 lô. Một lần chạy mỗi ảnh, không lật ảnh. FP32 là `onnxruntime` trên cùng ảnh, cùng cách (không lật). Mã đo là `scripts/mobilefacenet/metrics.py` (10 fold). Kết quả: `results/pair_test/summary.json`; log: `pair_test/logs/pair_batch{0..4}.log`; phân tích: `pair_test/analyze_pairs.py`.

| | Chip INT8 | FP32 |
|---|---|---|
| Độ chính xác 10 fold | **96,8%** (sai số chuẩn 1,1) | 97,2% (sai số chuẩn 1,0) |
| EER | 4,0% | 3,2% |
| TAR tại FAR 1% | 91,2% | 96,8% |
| Ngưỡng cosine chọn được | 0,33 | 0,23 |
| Cosine trung bình: cùng người / khác người | 0,565 / 0,141 | 0,532 / 0,007 |
| Độ chính xác tại ngưỡng cũ 0,3529 | 94,8% | 91,6% |

Cosine embedding chip so với FP32 của cùng ảnh: median 0,846, p10 0,793, min 0,660. Cosine của cặp ở chip cao hơn FP32 trung bình 0,082 (độ lệch chuẩn 0,081).

Diễn giải:
1. **Chênh độ chính xác chip và FP32 là 0,4 điểm, nhỏ hơn sai số chuẩn (1,1)**; không kết luận được chip kém hơn. EER và TAR@FAR1% nghiêng về FP32 một chút (4,0% so với 3,2%; 91,2% so với 96,8%) nhưng với 125 cặp mỗi loại, mỗi cặp sai là 0,8 điểm, nên các số này nhiễu.
2. **Lượng tử hóa không phá khả năng phân biệt mà dịch chuyển cosine lên.** Cosine khác người tăng từ 0,007 lên 0,141, cùng người từ 0,532 lên 0,565. Hệ quả thực tế: ngưỡng của FP32 (0,23) không dùng được trên chip; ngưỡng đo trên chip là khoảng 0,33, gần ngưỡng cũ 0,3529 (độ chính xác 94,8% tại 0,3529). Ngưỡng cuối vẫn phải chọn lại trên ảnh camera thật.
3. Con số 0,83 ở mục 7 (cosine chip so với FP32) vì vậy không báo hiệu hỏng: embedding lệch nhưng thứ tự giữa cặp cùng người và khác người vẫn giữ.
4. **Chưa so được với 95,33% của mô phỏng INT8** (`MODELS_INT8.md`): mô phỏng chạy trên toàn bộ 6000 cặp, còn đây là 250 cặp; không có `esp_ppq` để chạy mô phỏng trên đúng 250 cặp này. Sai số chuẩn 1,1 điểm nên 96,8% và 95,33% không phân biệt được.
5. TAR@FAR 0,1% không tin cậy: 125 cặp khác người không đủ để thấy tỉ lệ 0,1%.
6. Lô chạy bị Claude Code dừng giữa chừng một lần vì máy thiếu bộ nhớ (sau lô 2); hai lô còn lại chạy lại sau đó. Dữ liệu ba lô đầu không bị ảnh hưởng (mỗi lô đủ 100 embedding).

## 9. Việc còn lại (sau session)

1. Chọn ngưỡng trên chip bằng ảnh camera thật (G8 trong `scripts/pipeline/pipeline.md`); số ở mục 8 chỉ là điểm xuất phát.
2. Lặp phép đo mục 8 trên toàn bộ 6000 cặp (khoảng 6000 × 0,9 s = 90 phút chạy chip, 60 lô) hoặc chạy mô phỏng INT8 trên cùng 250 cặp trong môi trường có `esp_ppq`, để so được với 95,33%.
3. Tìm nguyên nhân Conv chậm (mục 3), đặc biệt `fpn/merge1.0` của RetinaFace (258 ms) và conv 1x1 ra 512 kênh của MobileFaceNet (218 ms); đây là đòn bẩy lớn nhất cho ngân sách 2 giây.
4. ~~Tìm nguyên nhân Pico lệch tọa độ vài px (mục 2).~~ **Xong 05/12** (mục 10): do tensor chip khác mô phỏng, bộ giải mã đúng.
5. Ghép firmware hoàn chỉnh: camera, chuẩn hoá bằng C, RGB565, so khớp và quyết định. Phần merge `chain_test` vào `three_models` **đã xong 05/12** (chưa chạy trên chip); phần còn lại bạn loại khỏi phạm vi đợt này.
6. ~~Dọn dẹp, commit.~~ **Xong 05/12** (mục 10).

## 10. Cập nhật 05/12/2026 (không có board)

Board không cắm lúc làm việc (máy không thấy cổng serial nào, không riêng COM4), nên chỉ làm được phần không cần chip.

**Đã làm:**
1. **Merge `chain_test` vào `three_models`** (theo quyết định của bạn): thêm `face_align.c/h`, chế độ chuỗi trong `three_models/src/main.cpp`. Nếu SPIFFS có `c00.bin` thì firmware chạy chuỗi trên ảnh thật (RetinaFace, giải mã, căn mặt, MobileFaceNet) và in cùng định dạng dòng `CHAIN,...` như `chain_test`; không có thì chạy phần golden như cũ. Dữ liệu: `py prep_data.py chainK` (3 model + lô K, 5,3 MB trong SPIFFS 8 MB) hoặc `py prep_data.py caseN`. **Mới biên dịch thành công, chưa nạp, chưa chạy trên chip.** `chain_test/` giữ nguyên làm bản tham chiếu đã kiểm.
2. **Pico lệch tọa độ (mục 2 ở trên):** đã tìm ra nguyên nhân. Bộ giải mã C chạy trên máy với đúng tensor mô phỏng trong `board/golden` cho ra đúng danh sách của manifest ở cả 3 case (case1 chỉ đổi thứ tự hai vật có điểm bằng nhau). Còn output thô của chip khác mô phỏng: box0 cosine 0,999, maxabs 0,875 (log `three_models_case1_profile.log`); nhân với stride 8 thì đủ để lệch vài px. Vậy lệch do tensor khác, không do bộ giải mã. Manifest ghi rõ golden là mô phỏng dựng lại, không trùng bit với file nạp. Không chứng minh được thêm vì thiếu `esp_ppq`. Kết luận: không có lỗi cần sửa.
3. **Dọn dẹp:** thêm `.gitignore` (`__pycache__`, `.pio`, `managed_components`, `build`) để repo không kéo 1,8 GB build.

**Chưa làm được (cần board):**
- **Conv chậm:** `sdkconfig` đang dùng cache dữ liệu 32 KB, dòng 32 B, cache lệnh 16 KB. Đã build thử với 64 KB, 64 B, 32 KB (thành công, và sdkconfig sinh ra nhận đúng) nhưng chưa nạp nên **chưa biết có nhanh hơn không**. Ba dòng cấu hình để dạng chú thích ở cuối `three_models/sdkconfig.defaults`. Cache lớn hơn lấy thêm SRAM, có thể làm khối liền còn nhỏ hơn 31 KB.
- **Đo 6000 cặp trên chip:** 9256 ảnh duy nhất, 93 lô, ước 3 đến 4 giờ. Chưa chạy. Nên đo tốc độ sau khi thử cache vì có thể rút ngắn.

**Commit (chưa push):** `ece29c42` (tài liệu và script đã sửa), `eb6e5be9` (edge_device, golden, kết quả chain/pair test, merge chain vào three_models, `.gitignore`).

**Phạm vi bạn đã chốt cho đợt này:** làm mục 1, 3, 4, 5, 7 của danh sách việc còn lại; **loại** việc chọn ngưỡng bằng camera thật và ghép firmware hoàn chỉnh.

**Trạng thái từng việc (05/12):**

| Việc | Trạng thái |
|---|---|
| Merge `chain_test` vào `three_models` | Xong phần mã, build thành công; **chưa nạp, chưa chạy** |
| Pico lệch px | Xong, có bằng chứng (bộ giải mã C khớp manifest trên tensor mô phỏng) |
| Dọn dẹp và commit | Xong, 2 commit, chưa push |
| Conv chậm | Chờ board: cấu hình cache lớn hơn đã build thử, chưa đo |
| 6000 cặp trên chip | Chờ board: 93 lô, 3 đến 4 giờ; hoặc mô phỏng INT8 nếu cài được `esp_ppq` |

**Việc tiếp theo khi cắm board (thứ tự đề nghị):**
1. `py prep_data.py chain0`, `pio run -t uploadfs`, nạp firmware, xác nhận chế độ chuỗi in đủ dòng `CHAIN,...` và `CHAIN_DONE`, so với `results/chain_test/summary.json` (crc crop 32/32, thời gian 678/5/14/903 ms).
2. Chạy lại golden (`prep_data.py case1`) để chắc phần cũ không hỏng sau merge.
3. Bỏ comment ba dòng cache cuối `three_models/sdkconfig.defaults`, xóa `sdkconfig.esp32s3`, build, nạp, đo lại `run()` (mốc: RetinaFace 677, MobileFaceNet 892, Pico 168 ms) và kiểm khối SRAM liền còn lại.
4. Chạy 6000 cặp bằng `pair_test/run_pairs.ps1` (sau khi `prep_pairs.py --plan --pairs 6000`), nên chạy sau bước 3.

**Lưu ý kỹ thuật:** trên máy này `gcc` trong Git Bash lỗi im lặng (không tạo file, không báo lỗi); dùng `C:/msys64/ucrt64/bin/gcc.exe` qua PowerShell để biên dịch bộ giải mã trên máy.

## 11. Cập nhật 05/12/2026 (đã cắm board, COM4)

**Kết quả chính: cache lớn hơn là nguyên nhân Conv chậm.** Đổi `CONFIG_ESP32S3_DATA_CACHE` từ 32 KB, dòng 32 B sang 64 KB, dòng 64 B, và cache lệnh từ 16 KB sang 32 KB (ba dòng cuối `three_models/sdkconfig.defaults`, nay là mặc định):

| Model | `run()` trước | `run()` sau | Tăng tốc |
|---|---|---|---|
| RetinaFace | 678 ms | **288 ms** | 2,4x |
| MobileFaceNet | 903 ms | **289 ms** | 3,1x |
| Pico | 168 ms | **122 ms** | 1,4x |

- Hai model chuỗi mất khoảng 0,58 s một ảnh (trước 1,6 s), cộng giải mã 3,7 ms và căn mặt 13,5 ms; ba model tuần tự khoảng 0,7 s. **Ngân sách 2 s nay còn dư lớn.**
- **Kết quả không đổi bit:** trên 6 ảnh batch 0, crc crop, landmark, điểm và embedding INT8 giống hệt log cũ của `chain_test`. Golden case1 giống hệt lần đo trước (cosine MobileFaceNet với mô phỏng 0,966; Pico `box0` 0,9991; cùng 4 vật). Cache chỉ đổi tốc độ, không đổi phép tính.
- Bộ nhớ: SRAM nội bộ trống sau khi nạp ba model còn 61 KB (trước 67 KB); PSRAM ổn, không rò sau 3 vòng xen kẽ; không crash.
- Giả thuyết ở mục 3 (nguyên nhân là truy cập PSRAM qua cache) coi như được xác nhận về thực nghiệm: không cần SRAM cho activation (mục 6 không khả thi). Chưa kiểm vị trí cấp phát trực tiếp.
- **Chế độ chuỗi trong `three_models` đã chạy trên chip** và cho kết quả đúng (mục 10 chỉ mới build). Log: `logs/three_models_chain0_cache64.log`, `logs/three_models_case1_cache64.log`.

Việc tiếp: áp cùng cấu hình cho `pair_test` (và `chain_test`) rồi chạy 6000 cặp; với 0,29 s mỗi ảnh, phần chip chỉ khoảng 45 phút, phần lớn thời gian còn lại là nạp SPIFFS.

## 12. Cập nhật 19 đến 20/12/2026: camera thật và 6000 cặp

**6000 cặp trên chip** (CelebA use-case, 3000 cùng người và 3000 khác người, 9256 ảnh, 78 lô, đủ embedding). Kết quả: `results/pair_test/summary_6000pairs.json`, `threshold_table_6000pairs.json`.

| | Chip INT8 | FP32 |
|---|---|---|
| Độ chính xác (10 phần) | **95,2%** ± 0,9 | 96,4% ± 0,8 |
| EER | 4,7% | 4,1% |
| TAR tại FAR 1% | **89,9%** (ngưỡng 0,404) | 93,6% (ngưỡng 0,277) |
| TAR tại FAR 0,1% | 77,3% (ngưỡng 0,482) | 89,0% (ngưỡng 0,345) |
| Cosine TB khác người | 0,150 | 0,018 |

- INT8 mất 1,1 điểm độ chính xác, 3,7 điểm TAR tại FAR 1%, và 11,8 điểm TAR tại FAR 0,1%. Số 250 cặp trước đây (96,8% so với 97,2%) lạc quan do mẫu nhỏ.
- Ngưỡng 0,34 (firmware camera) cho FAR 4,0%, FRR 5,6%; ngưỡng 0,40 cho FAR 1,1%, FRR 9,7%.

**Camera thật** (`camera_test/`, hướng 2: đăng ký và so khớp trên chip):
- Ngày 05/12 không thấy cảm biến vì chưa lắp camera. Bảng chân Freenove/ESP32-S3-EYE đúng; OV3660 ở I2C 0x3C, PID 0x3660.
- Màu và chiều ảnh đúng ngay (RGB565 byte cao trước, vflip bật). Cả vòng 0,67 s/khung (tiền xử lý 53 ms, RetinaFace 302, căn mặt 14, MobileFaceNet 304). SRAM trống 22 đến 24 KB (camera lấy 37 KB DMA), không rò qua 1400 khung.
- Đăng ký 1 người (cos_min giữa mẫu 0,93), 133/134 khung nhận đúng, cosine TB 0,76. **Chưa thử người lạ.**
- Repo tái hiện: https://github.com/hoangnvv-0909/edge_device_camera (đang Public).
