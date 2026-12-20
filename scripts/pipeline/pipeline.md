# Pipeline nhận diện khuôn mặt trên ESP32-S3: hiện trạng và lộ trình

Cập nhật ngày 21/11/2026 (bản đầu ngày 15/10/2026). Tài liệu mô tả từng bước của hệ thống, từ ảnh camera đến quyết định
"người quen" hay "người lạ", và ghi rõ bước nào đã làm trong `nvvh`, bước nào chưa.

Đọc cùng `comparison_report.md`. Báo cáo đó trình bày kết quả của ba bước đã làm và chọn cấu hình;
tài liệu này đặt các kết quả đó vào toàn bộ pipeline và vạch các bước tiếp theo.

Mọi con số ở đây lấy từ file trong `nvvh`. Nguồn của từng con số ghi ở mục 12.

Bản cập nhật 21/11/2026 thêm kết quả của giai đoạn PC chốt ngày 31/10 và các việc làm sau đó: lượng tử hóa INT8 (G5), bản C của căn mặt và giải mã (một phần G6), và chuỗi INT8 đầy đủ trên PC (G4). Các thư mục `detection/`, `recognition/`, `cost_model/` nhắc ở dưới là thư mục của `nvvh`; trong thư mục `PC_finalize` này, mã tương ứng nằm ở `scripts/retinaface/`, `scripts/mobilefacenet/`, `scripts/cost_model/` và `scripts/pipeline/`, còn số liệu tổng hợp ở `MODELS_INT8.md`. Mọi số INT8 là mô phỏng trên máy tính; chưa có số đo trên chip.

## 0. Cách đọc và tiến độ

### 0.1 Hai mức trạng thái

| Ký hiệu | Nghĩa |
|---|---|
| [Đã làm] | Có code và kết quả trong `nvvh`, chạy lại được bằng một lệnh |
| [Làm một phần] | Đã có code chạy được, nhưng chưa đủ dữ liệu hoặc phép đo để kết luận chất lượng |
| [Chưa làm] | Chưa có trong `nvvh`. Thông số ghi ở đây là thiết kế, chưa được kiểm tra |

### 0.2 Đã làm đến đâu

| Giai đoạn | Việc | Trạng thái | Kết quả chính | Ở đâu |
|---|---|---|---|---|
| G1 | So 2 detector (YuNet-n, RetinaFace-MobileNet0.25): box và 5 landmark, ở 160, 224, 320 | [Đã làm] | RetinaFace đặt landmark tốt hơn; YuNet-n tìm mặt nhỏ tốt hơn | `detection/` |
| G2 | So 5 recognizer | [Đã làm] | MobileFaceNet WebFace4M tốt nhất | `recognition/` |
| G3 | Cost model, kiểm với số đo trên board | [Đã làm] | ngưỡng 128 KB; xếp hạng tốt, độ lớn sai trung bình 73% | `cost_model/` |
| G4 | Ghép detector + căn mặt + recognizer trên máy tính | [Làm một phần] | CLI end-to-end chạy; độ nhất quán embedding đã đo cho cả FP32 và INT8 (mục 11.1); chưa đo được độ chính xác nhận diện trên ảnh gốc chưa căn vì không có nhãn danh tính | `face_pipeline.py`, `e2e_int8_sim.py`, `results/pipeline/` |
| G5 | Quantize INT8, đo lại độ chính xác | [Đã làm] cho RetinaFace 224, MobileFaceNet và Pico; chưa làm cho YuNet-n | ba file `.espdl` nạp được, bảng FP32 so INT8 (mô phỏng) | mục 11.2, `MODELS_INT8.md` |
| G6 | Viết firmware, kiểm từng bước trên máy tính | [Làm một phần] | căn mặt và giải mã RetinaFace, Pico bằng C đã kiểm với Python; chuẩn hoá, lấy ảnh, so khớp, firmware ghép chưa làm | mục 11.3, `scripts/pipeline/face_align/`, `scripts/pipeline/decode/` |
| G7 | Chạy trên board, đo latency từng bước | [Chưa làm], cần board | | mục 11.4 |
| G8 | Camera thật, chọn ngưỡng | [Chưa làm], cần board và người thật | | mục 11.5 |
| G9 | Cải thiện cost model | [Chưa làm], tuỳ chọn | | mục 11.6 |

G1 đến G3 đánh giá từng model riêng lẻ, trên máy tính, bằng FP32. G4 đã chạy được toàn chuỗi trên
ảnh file, cả FP32 lẫn INT8 mô phỏng, nhưng bộ dữ liệu không có nhãn danh tính cho ảnh chưa căn nên
chưa có độ chính xác nhận diện end-to-end. G5 đã đưa ba model sang INT8. Chưa có bước nào chạy
pipeline trên chip, và chưa có file nạp nào được thử trên chip.

Cấu hình mục tiêu theo `comparison_report.md` mục 5: RetinaFace-MobileNet0.25 ở đầu vào 224 và
MobileFaceNet train trên WebFace4M. Phương án dự phòng là YuNet-n ở 224.

---

## 1. Toàn cảnh

```
 ┌──────────┐   ┌───────────┐   ┌───────────┐   ┌───────────┐
 │ 1 Camera │──▶│ 2 Đặt vào │──▶│ 3 Chuẩn   │──▶│ 4 Detector│
 │          │   │ khung     │   │ hoá +     │   │ RetinaFace│
 │          │   │ 224×224   │   │ INT8      │   │ @224      │
 └──────────┘   └───────────┘   └───────────┘   └─────┬─────┘
                                                      │
 ┌──────────┐   ┌───────────┐   ┌───────────┐   ┌─────▼─────┐
 │ 8 Quyết  │◀──│ 7 So với  │◀──│ 6 Recogn- │◀──│ 5 Giải mã,│
 │ định     │   │ người đã  │   │ izer      │   │ lọc, căn  │
 │          │   │ đăng ký   │   │ MobileFN  │   │ mặt 112²  │
 └──────────┘   └───────────┘   └───────────┘   └───────────┘
```

| Bước | Việc | Thông số chính | Thời gian trên chip | Trạng thái |
|---|---|---|---|---|
| 1 | Lấy ảnh | chưa chốt | chưa đo | [Chưa làm] |
| 2 | Đặt vào khung vuông | co theo cạnh dài, căn giữa, viền xám 114 | chưa đo | trên máy tính [Đã làm] trong G1 |
| 3 | Chuẩn hoá, chuyển INT8 | khác nhau theo model (mục 4) | chưa đo | chuẩn hoá và số mũ vào đã chốt trên PC [Đã làm]; trên chip [Chưa làm] |
| 4 | Detector | RetinaFace, 3 tensor đầu ra, 2 058 anchor ở 224 | dự đoán 226 đến 245 ms | độ chính xác FP32 [Đã làm] trong G1; latency là dự đoán của G3 |
| 5 | Giải mã, lọc, căn mặt | ngưỡng 0.5, NMS 0.4, căn về 5 điểm chuẩn | chưa đo | Python [Đã làm] trong `face_pipeline.py`; bản C [Đã làm] và kiểm với Python (mục 5.5); trên chip [Chưa làm] |
| 6 | Recognizer | MobileFaceNet, 112 × 112, vector 128 chiều | dự đoán 667.9 ms (bỏ phần activation 281.3 ms); chưa đo | độ chính xác FP32 [Đã làm] trong G2; INT8 mô phỏng [Đã làm] (mục 6) |
| 7 | So với danh sách đã đăng ký | cosine | không đáng kể | so một ảnh tham chiếu trên PC [Đã làm]; gallery nhiều người [Chưa làm] |
| 8 | Quyết định | ngưỡng cosine | | CLI dùng ngưỡng tham khảo 0.3529; ngưỡng end-to-end cuối [Chưa làm] |

---

## 2. Bước 1: lấy ảnh

Trạng thái: [Chưa làm]. `nvvh` chưa có bước nào dùng camera.

Điều kiện của bài toán: camera cách người dưới 2 m, mỗi khung có một hoặc hai mặt lớn (trên 96 px),
gần như nhìn thẳng. Board là ESP32-S3-DevKitC-1, 512 KB SRAM, 8 MB PSRAM, 8 MB flash. Bộ đệm ảnh phải
nằm trong PSRAM.

Kích thước và định dạng ảnh camera chưa chốt. Bước 2 chỉ cần biết cạnh dài của ảnh.

---

## 3. Bước 2: đặt ảnh vào khung vuông (letterbox)

Trạng thái: trên máy tính [Đã làm], dùng trong mọi phép đo landmark của G1 (`letterbox_center` trong
`detection/detectors.py`). Trên chip [Chưa làm].

| Thông số | Giá trị |
|---|---|
| Kích thước khung | N × N, với N = 224 cho cấu hình mục tiêu |
| Hệ số co | s = N / cạnh dài của ảnh |
| Vị trí | căn giữa: pad_x = (N − rộng × s) / 2, pad_y = (N − cao × s) / 2 |
| Màu viền | xám, giá trị 114 ở cả ba kênh |

Ba số s, pad_x, pad_y được giữ lại để bước 5 đổi toạ độ box và landmark về ảnh gốc:
x_gốc = (x − pad_x) / s, y_gốc = (y − pad_y) / s.

---

## 4. Bước 3: chuẩn hoá và chuyển sang INT8

Trạng thái: chuẩn hoá FP32 [Đã làm] trong G1 và G2. Số mũ đầu vào INT8 của ba file nạp đã biết (bảng
dưới). Mọi phần trên chip [Chưa làm].

Mỗi model cần một cách chuẩn hoá khác nhau:

| Model | Thứ tự màu | Chuẩn hoá | Nguồn |
|---|---|---|---|
| RetinaFace | BGR | trừ trung bình (104, 117, 123) | `detection/detectors.py` |
| YuNet-n | BGR | để nguyên 0..255 | `detection/detectors.py` (qua OpenCV); `models/detection/README.md` |
| MobileFaceNet | RGB | (v − 127.5) / 128, ra khoảng −1..1 | `recognition/README.md` |

Trên chip, mỗi giá trị đã chuẩn hoá được đổi sang INT8 theo số mũ của tensor đầu vào ghi trong file
`.espdl`: q = floor(giá trị × 2^(−số mũ) + 0.5), kẹp trong [−128, 127]. Làm tròn lên ở điểm giữa: esp-ppq
lượng tử cho esp32s3 bằng ROUND_HALF_UP và esp-dl ghi round half up cho s3; cờ build thật của firmware
chưa xác nhận. Với `yunet_n_*.espdl`, số mũ đầu vào là +1, tức mỗi đơn vị INT8 bằng 2 mức sáng.

| File nạp (`models/int8/`) | Vào | Số mũ vào | Ghi chú |
|---|---|---|---|
| `retinaface_mnet025_224_int8.espdl` | 1x224x224x3, BGR, trừ (104, 117, 123) | 0 | giá trị sau trừ trung bình có thể lên +151, bị cắt ở 127 |
| `mobilefacenet_webface4m_int8.espdl` | 1x112x112x3, RGB, (v − 127.5) / 128 | −7 | q = min(v − 127, 127); mọi giá trị là điểm giữa đúng nên cách làm tròn quyết định v−127 hay v−128 |

Giao diện đầy đủ của các tensor vào và ra của ba file nạp nằm trong `MODELS_INT8.md` và
`board/golden/manifest.json`.

Vì ba model cần ba cách chuẩn hoá khác nhau, firmware phải có hàm chuẩn hoá riêng cho từng model. Dùng
chung một công thức là lỗi dễ mắc và khó thấy: detector vẫn chạy, chỉ không bao giờ tìm thấy mặt.

---

## 5. Bước 4 và 5: detector, giải mã, căn mặt

Trạng thái: chạy detector, giải mã, lọc và căn mặt trên máy tính [Đã làm] (G1 và `face_pipeline.py`).
Bản C của giải mã và căn mặt [Đã làm], kiểm với Python (mục 5.5). Mọi phần trên chip [Chưa làm].

### 5.1 Detector

| Thông số | RetinaFace-MobileNet0.25 (mục tiêu) | YuNet-n (dự phòng) |
|---|---|---|
| Tham số | 426 608 | 73 857 |
| Trọng số INT8 (cost model) | 423 281 byte (413 KB) | 73 854 byte (72 KB) |
| File `.espdl` có sẵn | ở 320 (546 336 byte) và bản nạp ở 224 (546 976 byte, `models/int8/`); chưa file nào đo trên board | 160, 224, 320; ở 224 là 156 624 byte |
| Đầu ra | 3 tensor: vị trí box, điểm tin cậy (2 cột), 5 landmark | box, điểm tin cậy và 5 landmark mỗi mặt (qua OpenCV `FaceDetectorYN`) |
| Số anchor | 1 050 ở 160; 2 058 ở 224; 4 200 ở 320 | |
| Latency ở 224 | dự đoán 226 đến 245 ms | dự đoán 183.2 ms; đo trên board 128.4 ms |
| Chất lượng ở 224 (FP32, bộ use-case) | NME median 0.073, thất bại 25.3%, tìm được mặt 99.6% | NME median 0.093, thất bại 43.2%, tìm được mặt 99.75% |

### 5.2 Giải mã RetinaFace

Theo `RetinaFaceRunner.infer` trong `detection/detectors.py`. Anchor đặt ở tâm mỗi ô lưới, với bước
8, 16, 32 px; mỗi ô có hai cỡ anchor: 16 và 32, 64 và 128, 256 và 512 px theo thứ tự bước. Với anchor
tâm (cx, cy), cỡ (w, h):

```
tâm box     = (cx + loc[0] × 0.1 × w,  cy + loc[1] × 0.1 × h)
rộng, cao   = w × exp(loc[2] × 0.2),   h × exp(loc[3] × 0.2)
landmark k  = (cx + lms[2k] × 0.1 × w,  cy + lms[2k+1] × 0.1 × h),  k = 0..4
điểm tin cậy = cột thứ hai của tensor điểm tin cậy
```

Thứ tự 5 landmark của RetinaFace đã đúng thứ tự cần cho căn mặt: mắt trái, mắt phải, mũi, miệng trái,
miệng phải.

### 5.3 Lọc và gộp box

| Bước | Thông số | Ghi chú |
|---|---|---|
| Ngưỡng điểm tin cậy | 0.5 cho RetinaFace, 0.6 cho YuNet-n | ngưỡng dùng khi đo landmark trong G1 |
| Gộp box trùng (NMS) | IoU 0.4 cho RetinaFace, 0.3 cho YuNet-n | như trên |
| Chọn mặt | mặt có điểm tin cậy cao nhất | như cách đo landmark trong G1 |
| Đổi toạ độ về ảnh gốc | công thức ở mục 3 | `to_original` trong `detection/detectors.py` |

### 5.4 Căn mặt bằng 5 landmark

Trạng thái: bản Python [Đã làm] trong `face_pipeline.py` (`similarity_transform`, `align_face_bgr`); bản
C [Đã làm] ở `scripts/pipeline/face_align/`. Bộ use-case của G2 dùng ảnh đã căn sẵn bằng landmark chuẩn,
nên độ chính xác nhận diện từ landmark của detector vẫn không đo được trực tiếp (mục 11.1).

Thiết kế: tìm phép biến đổi gồm xoay, phóng to thu nhỏ và dịch chuyển, đưa 5 landmark trùng nhất với 5
điểm chuẩn của ArcFace trên ảnh 112 × 112, rồi lấy mẫu ảnh 112 × 112 bằng nội suy song tuyến. 5 điểm
chuẩn (mẫu `arcface_dst` của InsightFace):

| Điểm | x | y |
|---|---|---|
| Mắt trái | 38.2946 | 51.6963 |
| Mắt phải | 73.5318 | 51.5014 |
| Mũi | 56.0252 | 71.7366 |
| Miệng trái | 41.5493 | 92.3655 |
| Miệng phải | 70.7299 | 92.2041 |

### 5.5 Bản C của giải mã và căn mặt

Hai thư mục C thuần, không phụ thuộc thư viện, biên dịch trên máy tính và so với Python (21/11/2026):

| Thư mục | Nội dung | Kết quả kiểm |
|---|---|---|
| `scripts/pipeline/face_align/` | căn mặt về 112 × 112, tái hiện `cv2.warpAffine` (số nguyên cố định 1/32 pixel, viền đen) | 600 ca (ảnh use-case, landmark xoay, co giãn, lệch, có ca tràn khung): khớp bit với Python |
| `scripts/pipeline/decode/` | giải mã RetinaFace 224 (anchor, NMS) và Pico 224 | khớp decoder Python trên đầu ra FP32 (lệch tối đa 3e-5 px); trên đầu ra INT8 mô phỏng khớp bản tham chiếu sắp xếp ổn định, decoder gốc chọn khác ở điểm bằng nhau |

Điều kiện còn lại để ghép vào firmware: đổi landmark và box từ hệ 224 về khung camera bằng công thức ở
mục 3, đổi int8 sang float (q × 2^mũ) trước khi giải mã, và nhớ thứ tự đầu ra RetinaFace trên chip là
loc, landmark, conf (điểm tin cậy là float32), khác thứ tự `rf_decode` nhận.

---

## 6. Bước 6: recognizer

Trạng thái: độ chính xác FP32 [Đã làm] trong G2. INT8 mô phỏng [Đã làm]; trên chip [Chưa làm].

| Thông số | Giá trị |
|---|---|
| Model | MobileFaceNet, train trên WebFace4M bằng ArcFace |
| Tham số | 1 003 136 |
| Phép nhân cộng | 237 triệu |
| File `.espdl` INT8 | 1 114 640 byte (`models/int8/mobilefacenet_webface4m_int8.espdl`) |
| Đầu vào | 112 × 112 × 3, RGB, (v − 127.5) / 128 |
| Đầu ra | vector 128 chiều, chuẩn hoá về độ dài 1 |
| Latency | dự đoán 667.9 ms (bỏ phần activation 281.3 ms); chưa đo |
| Độ chính xác FP32 | use case 96.65%, LFW 99.28%; nhận đúng 89.0% ở nhận nhầm 0.1% |
| Độ chính xác INT8 (mô phỏng) | use case 95.33%, LFW 98.57%, CFP-FP 89.84%, AgeDB-30 88.65% |

Sau khi chuẩn hoá về độ dài 1, độ tương đồng giữa hai khuôn mặt là tích vô hướng của hai vector.

Khác biệt với lúc đánh giá trên máy tính: G2 chạy mỗi ảnh hai lần, ảnh gốc và ảnh lật ngang, rồi cộng
hai vector. Trên chip, chạy hai lần tức gấp đôi thời gian recognizer. Ảnh hưởng của việc chỉ chạy một
lần chưa được đo.

---

## 7. Bước 7 và 8: so khớp và quyết định

Trạng thái: [Chưa làm] trên chip. Bảng ngưỡng dưới đây [Đã làm] trên máy tính.

Thiết kế: mỗi người đăng ký vài ảnh, các vector được cộng lại và chuẩn hoá thành một vector đại diện.
Với mỗi khuôn mặt mới, tính cosine với vector đại diện của từng người. Nếu cosine lớn nhất dưới ngưỡng
thì trả "không biết", nếu không thì trả tên người đó.

Tỉ lệ lỗi theo ngưỡng, MobileFaceNet FP32, 6 000 cặp use-case (3 000 cặp cùng người, 3 000 cặp khác
người), tính bằng `recognition/threshold_sweep.py`:

| Ngưỡng | Người quen bị từ chối | Người lạ được nhận |
|---|---|---|
| 0.26 (độ chính xác cao nhất) | 5.3% | 1.40% |
| 0.30 | 7.0% | 0.57% |
| 0.35 | 10.7% | 0.17% |
| 0.40 | 15.6% | 0% |
| 0.50 | 33.6% | 0% |

Cosine trung vị của cặp cùng người là 0.57. Từ 0.40 trở lên không còn cặp khác người nào lọt qua
trên bộ ảnh này, nhưng 3 000 cặp chỉ đủ để thấy tỉ lệ nhận nhầm cỡ 0.1%. Ngưỡng cuối cùng phải chọn
trên ảnh camera thật và trên model INT8 (G8), vì cả hai đều làm dịch chuyển cosine.

---

## 8. Ngân sách thời gian

Mục tiêu là một lần nhận diện mỗi 2 giây.

### 8.1 Thời gian chạy model

Dự đoán bằng cost model (`cost_model/outputs/candidates.json`). Trường hợp xấu nhất nhân 1.52, theo
khoảng sai số trên 8 model đã đo (`comparison_report.md` mục 4.4).

| Cặp | Detector | Recognizer | Tổng dự đoán | Xấu nhất |
|---|---|---|---|---|
| RetinaFace 224 + MobileFaceNet | 245.0 ms | 667.9 ms | 913 ms | 1 391 ms |
| YuNet-n 224 + MobileFaceNet | 183.2 ms | 667.9 ms | 851 ms | 1 297 ms |

Với cặp dự phòng, YuNet-n đã được đo trên board 128.4 ms; MobileFaceNet chưa đo, dự đoán 667.9 ms (281.3 ms nếu bỏ phần activation).
Cost model đoán cả hai chậm hơn thực tế, nên tổng dự đoán ở bảng trên nhiều khả năng là cận trên.

### 8.2 Phần ngoài hai model

Chưa đo: lấy ảnh, letterbox, chuẩn hoá, giải mã, căn mặt, so khớp. Ngay cả ở trường hợp xấu nhất của
cặp mục tiêu (1 391 ms), phần này còn khoảng 600 ms trước khi chạm 2 giây.

---

## 9. Ngân sách bộ nhớ

### 9.1 Dự đoán

| Model | Activation đỉnh | Trọng số |
|---|---|---|
| RetinaFace 224 | 392 KB | 413 KB |
| YuNet-n 224 | 392 KB | 72 KB |
| MobileFaceNet | 784 KB | 970 KB |

Giữ RetinaFace 224 và MobileFaceNet cùng lúc cần khoảng 2.5 MB, vừa 8 MB PSRAM.

Tính lại từ ba file nạp (21/11/2026, tham số cộng vùng activation, PSRAM): RetinaFace 728.1 KB,
MobileFaceNet 1 819.7 KB, Pico 703.8 KB; ba model cùng lúc 3 252 KB trên 8 192 KB. Đây vẫn là dự đoán
tĩnh, chưa đo trên board.

### 9.2 Đo trên board, từng model riêng

Ghi trong các file đo latency (`data/cost_model/board_full_models/`), là mức trống thấp nhất trong 100
lần chạy:

| Model | PSRAM còn trống | SRAM còn trống |
|---|---|---|
| YuNet-n 224 | 7 723 736 byte (7.37 MB) | 261 515 byte (255 KB) |
| MobileFaceNet WebFace4M | 6 485 004 byte (6.18 MB) | 249 351 byte (244 KB) |

Chưa đo hai model chạy cùng nhau, và chưa đo RetinaFace. SRAM là chỗ cần để ý: chỉ còn khoảng 250 KB, và
camera, Wi-Fi, web server đều lấy bộ nhớ từ đây.

### 9.3 Flash

Hai file model của cấu hình mục tiêu khoảng 0.5 MB (RetinaFace, theo bản 320) và 1.1 MB (MobileFaceNet),
nhỏ so với 8 MB flash.

---

## 10. Khác biệt giữa chip và máy tính

| | Đánh giá trên máy tính (`nvvh`) | Trên chip |
|---|---|---|
| Ảnh vào | ảnh có sẵn (CelebA, WIDER) | ảnh camera |
| Độ chính xác số | FP32 | INT8 |
| Ảnh mặt cho recognizer | đã căn sẵn bằng landmark chuẩn | căn bằng landmark của detector |
| Lật ngang khi nhận diện | có (chạy 2 lần, cộng lại) | dự kiến không |
| Ngưỡng nhận diện | chọn theo từng bộ dữ liệu (0.21 đến 0.28) | một ngưỡng cố định, chọn ở G8 |

Mỗi dòng của bảng là một nguồn sai lệch giữa số đo trong `nvvh` và kết quả trên chip. G4, G5 và G8 lần
lượt đo ba nguồn lớn nhất: căn mặt bằng landmark của detector, INT8, và ảnh camera.

Hai nguồn đầu đã có số trên máy tính (mục 11.1 và 11.2): landmark INT8 của RetinaFace làm embedding lệch
ít (cosine trung vị giảm khoảng 0.008), nên căn mặt không còn là rủi ro nhận diện lớn nhất; phần mất
nhiều hơn là ảnh không tìm thấy mặt (0.75% so với 0.46%). Nguồn thứ ba, ảnh camera, và mọi số đo trên chip
vẫn chưa có.

---

## 11. Lộ trình

Làm hết những gì làm được trên máy tính trước, rồi mới cần đến board.

### 11.1 G4: ghép pipeline trên máy tính

Mục tiêu: chạy cả chuỗi detector → căn mặt → recognizer bằng FP32, để biết landmark tốt hơn đổi ra bao
nhiêu điểm nhận diện.

Trạng thái ngày 15/10/2026: **đã có pipeline chạy được**, chưa có benchmark đầy đủ. `face_pipeline.py`
ghép RetinaFace/YuNet, similarity alignment về mẫu ArcFace 112 × 112, MobileFaceNet và cosine.
Ví dụ:

```
source /mnt/ruok/venvlinux/bin/activate
python face_pipeline.py probe.jpg --reference enrolled.jpg --out pipeline_eval/run
```

Smoke test local bằng RetinaFace 224 + MobileFaceNet WebFace4M:

- cặp cùng người: cosine 0.651756, quyết định cùng người ở ngưỡng tham khảo 0.3529;
- cặp khác người: cosine 0.052335, quyết định khác người;
- ảnh detection CelebA chưa căn sẵn được tìm thấy, căn về 112 × 112 và tạo embedding chuẩn hoá;
- trên toàn bộ 2.000 ảnh detection, tìm được 1.992 mặt; embedding từ landmark RetinaFace so với
  landmark CelebA có cosine trung vị 0.9667, p10 0.8963 và 0,3% dưới ngưỡng tham khảo 0.3529;
- ba unit test cho phép biến đổi similarity và chọn mặt chính đều qua.

Các kết quả này chỉ chứng minh code nối đúng và chạy được. Chúng không thay cho phép đo accuracy vì
hai cặp smoke quá ít và ảnh recognition đầu vào vốn đã được căn trước.

| | |
|---|---|
| Cần board | không |
| Việc còn lại | căn mặt bằng landmark của RetinaFace 224 và của YuNet-n 224 trên cùng tập ảnh gốc có cặp identity, rồi đo lại bằng MobileFaceNet; so với ảnh đã căn sẵn (96.65%) |
| Đầu ra | thư mục `nvvh/pipeline_eval/` theo cùng khuôn với G1 đến G3 |
| Tiêu chí đạt | với landmark chuẩn, code căn mặt mới cho lại 96.65% trong khoảng 0.5 điểm |

Cập nhật 21/11/2026, chuỗi INT8 đầy đủ trên PC (`scripts/pipeline/e2e_int8_sim.py`,
`results/pipeline/e2e_int8_sim.json`): 1 744 ảnh use-case, căn mặt từ landmark CelebA, RetinaFace FP32 và
INT8, rồi MobileFaceNet FP32 và INT8, một lần chạy không lật ảnh. Chuẩn so sánh là embedding của cùng
model trên ảnh căn bằng landmark CelebA.

| Landmark từ | MobileFaceNet | Cosine trung vị | Dưới ngưỡng 0.3529 | Không tìm thấy mặt |
|---|---|---|---|---|
| RetinaFace FP32 | FP32 | 0.959 | 0.40% | 8 |
| RetinaFace INT8 | FP32 | 0.951 | 0.35% | 13 |
| RetinaFace FP32 | INT8 | 0.947 | 0.17% | 8 |
| RetinaFace INT8 | INT8 | 0.940 | 0.06% | 13 |

Đây là độ nhất quán của embedding, không phải độ chính xác nhận diện. MobileFaceNet INT8 trong phép đo
này được lượng tử lại bằng ảnh mặt đã căn của use-case, vì danh sách calibration CASIA gốc không có; chi
tiết và các giới hạn ở `MODELS_INT8.md`.

Rủi ro chính là dữ liệu. Ảnh CelebA gốc chưa cắt không có trong `nvvh` (`MANIFEST.md`); chỉ có 2 000
ảnh detection và các ảnh mặt đã căn sẵn. 2 000 ảnh detection không có cặp nên không đo được độ chính
xác nhận diện, nhưng đủ để kiểm code căn mặt: so ảnh căn bằng landmark của detector với ảnh căn bằng
landmark chuẩn.

### 11.2 G5: quantize INT8 trên máy tính

Mục tiêu: chuyển RetinaFace 224 và MobileFaceNet sang INT8 (ONNX → ESP-PPQ → `.espdl`), rồi đo lại độ
chính xác.

Trạng thái 21/11/2026: [Đã làm] cho RetinaFace 224, MobileFaceNet (và Pico của nhánh điện thoại); chưa làm
cho YuNet-n nên chưa so được hai detector ở INT8. Ba file nạp ở `models/int8/`, số đo ở `MODELS_INT8.md`.
Tóm tắt, tất cả là mô phỏng INT8 trên máy tính:

| Model | FP32 | INT8 |
|---|---|---|
| RetinaFace 224 (bộ use-case) | tìm được mặt 99.54%, landmark hỏng 25.2% | 99.25%, 35.3% (64 ảnh calibration, equalization) |
| MobileFaceNet (use case) | 96.65% | 95.33%; LFW 99.28% xuống 98.57% |

Calibration dùng ảnh use-case đúng cách chuẩn hoá của từng model, đúng yêu cầu ở phần rủi ro dưới đây;
equalization là thứ giảm mất mát nhiều nhất của RetinaFace.

| | |
|---|---|
| Cần board | không |
| Việc | chọn ảnh calibration thật (ảnh WIDER cho detector, ảnh mặt đã căn cho recognizer); quantize; chạy lại bộ đo của G1 và G2 trên bản INT8 mô phỏng; làm tương tự với YuNet-n 224 để so |
| Đầu ra | file `.espdl` mới, bảng độ chính xác FP32 so với INT8 |
| Tiêu chí đạt | biết được mỗi model mất bao nhiêu điểm; RetinaFace INT8 còn đặt landmark tốt hơn YuNet-n INT8 ở 224 thì giữ cấu hình mục tiêu |

Rủi ro: calibration phải dùng ảnh thật, đúng cách chuẩn hoá của từng model (mục 4). Calibration bằng
nhiễu ngẫu nhiên hoặc sai cách chuẩn hoá cho ra một detector vẫn chạy nhưng gần như không tìm được mặt.

### 11.3 G6: viết firmware và kiểm tra trên máy tính

Mục tiêu: có một firmware mà mỗi bước đều đã được so khớp với bản Python, trước khi nạp lên board.

Trạng thái 21/11/2026: [Làm một phần]. Đã có và đã so với Python: căn mặt bằng C (khớp bit, 600 ca) và giải
mã RetinaFace, Pico bằng C (mục 5.5). Đã có vector đối chiếu cho chip ở `board/golden/` (đầu vào int8 và
đầu ra mô phỏng, không trùng bit với file nạp). Chưa làm: lấy ảnh, letterbox và chuẩn hoá bằng C, so khớp
và quyết định, firmware ghép ba model (`wkdepl` chỉ nạp hai file), và đo.

| | |
|---|---|
| Cần board | không, chỉ cần biên dịch |
| Việc | viết các bước 1 đến 8; chuẩn hoá riêng cho từng model (mục 4); viết phần giải mã RetinaFace (mục 5.2) và căn mặt (mục 5.4) bằng C thuần, biên dịch trên máy tính, so với bản Python trên cùng dữ liệu |
| Đầu ra | firmware biên dịch thành công; báo cáo so khớp giữa C và Python |
| Tiêu chí đạt | trên 20 ảnh có mặt người, box và landmark từ C lệch so với Python dưới 1 điểm ảnh; điểm tin cậy lệch dưới 0.01 |

Rủi ro: lỗi chuẩn hoá, lỗi giải mã và lỗi căn mặt cho cùng một triệu chứng, một ảnh mặt 112 × 112 trông
hợp lý nhưng nhận diện kém. Vì vậy phải so từng bước trên máy tính trước.

### 11.4 G7: chạy trên board

Mục tiêu: xác nhận firmware chạy đúng trên chip và đo thời gian từng bước.

| | |
|---|---|
| Cần board | có |
| Việc | chạy thử: khởi động, nạp model, tìm thấy mặt, đăng ký, nhận diện; đo latency từng bước qua 100 khung; xuất vector của một nhóm ảnh từ chip, so với bản INT8 mô phỏng |
| Đầu ra | log, bảng latency từng bước, độ tương đồng giữa vector của chip và của máy tính |
| Tiêu chí đạt | chạy liên tục không khởi động lại; latency của RetinaFace 224 và MobileFaceNet nằm trong khoảng 0.43 đến 1.52 lần số dự đoán; tổng dưới 2 giây |

Đây cũng là lần đầu cost model được kiểm trên RetinaFace.

### 11.5 G8: camera thật và chọn ngưỡng

| | |
|---|---|
| Cần board | có, và cần người thật |
| Việc | đăng ký mỗi người 3 đến 5 ảnh; mỗi người đứng trước camera ở 0.5, 1 và 2 m, dưới vài mức ánh sáng; ghi vector và quyết định của chip; quét ngưỡng từ 0.25 đến 0.50 |
| Đầu ra | bảng tỉ lệ từ chối nhầm và nhận nhầm theo ngưỡng, trên ảnh thật |
| Tiêu chí đạt | chọn được ngưỡng mà nhận nhầm người lạ gần 0, từ chối nhầm người quen không quá khoảng 10% |

Điểm xuất phát là bảng ở mục 7: ở 0.35, trên CelebA FP32, 10.7% người quen bị từ chối và 0.17% người lạ
được nhận. Ảnh camera thật kém hơn CelebA, nên tỉ lệ từ chối nhầm thực tế nhiều khả năng cao hơn.

Rủi ro: cần sự đồng ý của người tham gia và cách lưu ảnh khuôn mặt an toàn. Số người ít làm con số dao
động lớn.

### 11.6 G9: tuỳ chọn

| Việc | Cần board | Giá trị |
|---|---|---|
| Thêm LeakyReLU vào cost model; đo activation ở 128 và 512 kênh, conv trên ảnh lớn với 3 kênh | có | sửa các nguồn sai số lớn nhất (MobileFaceNet bị đoán chậm 2.3 lần, YuNet-n 1.4 lần) |
| Sửa công thức đọc lại trọng số theo ô thay vì theo pixel | không | sửa phần đoán thấp của GhostFaceNet và PocketNet |

### 11.7 Thứ tự đề xuất

```
G4 (máy tính) ──┐
                ├──▶ G6 (máy tính) ──▶ G7 (board) ──▶ G8 (board + người)
G5 (máy tính) ──┘
G9: làm xen kẽ
```

G4 và G5 độc lập với nhau. G6 cần file `.espdl` của G5. G7 cần G6. G8 cần G7. Tính đến 21/11/2026, phần G5 và phần PC của G4, G6 đã xong; bước kế tiếp cần board.

---

## 12. Nguồn

| Thông tin | File |
|---|---|
| Letterbox, chuẩn hoá và giải mã detector | `detection/detectors.py` |
| Chất lượng detector ở 160, 224, 320 | `detection/outputs/results.json`, `detection/outputs/size_sweep.json` |
| File model detector, số mũ đầu vào của YuNet-n | `models/detection/README.md` |
| Thông số recognizer | `models/recognition/model_stats.json`, `recognition/outputs/results.json` |
| Bảng ngưỡng | `recognition/threshold_sweep.py`, `recognition/outputs/threshold_sweep.json` |
| Latency và bộ nhớ dự đoán | `cost_model/outputs/candidates.json` |
| Latency và bộ nhớ đo trên board | `data/cost_model/board_full_models/`, `cost_model/outputs/results.json` |
| Dữ liệu có và không có trên máy | `MANIFEST.md` |
| Số INT8, giao diện tensor, dự đoán cost model của ba file nạp (cập nhật 21/11/2026) | `MODELS_INT8.md`, `models/int8/`, `board/golden/manifest.json` |
| Chuỗi INT8 đầy đủ trên PC | `scripts/pipeline/e2e_int8_sim.py`, `results/pipeline/e2e_int8_sim.json` |
| Bản C của căn mặt và giải mã, vector đối chiếu | `scripts/pipeline/face_align/`, `scripts/pipeline/decode/`, `scripts/pipeline/make_golden.py` |
