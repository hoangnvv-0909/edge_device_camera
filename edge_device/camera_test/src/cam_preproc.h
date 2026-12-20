/* Tiền xử lý khung camera, C99 thuần, không cấp phát. */
#ifndef CAM_PREPROC_H
#define CAM_PREPROC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* RGB565 (2 byte/điểm) sang RGB888. big_endian = 1: byte cao đứng trước (esp32-camera
 * trả RGB565 theo thứ tự này); 0: byte thấp trước. Sai thứ tự thì màu sai nhưng không báo lỗi. */
void cp_rgb565_to_rgb888(const uint8_t *src, int w, int h, int big_endian, uint8_t *dst);

/* Letterbox giữa về size x size (như letterbox_center trong chain_test/prep_chain.py):
 * s = size / max(w, h), ảnh thu nhỏ bilinear (công thức điểm cố định của cv2.resize
 * INTER_LINEAR), viền màu 114. Đầu ra là đầu vào RetinaFace: int8 HWC, thứ tự BGR, trừ
 * mean (104, 117, 123), mũ 0, kẹp [-128, 127]. Trả về s, px, py để đưa tọa độ về khung gốc:
 * x_goc = (x_net - px) / s.  Trả 0 nếu thành công, -1 nếu tham số sai. */
int cp_letterbox_rf(const uint8_t *rgb, int w, int h, int size, int8_t *out, float *s, int *px, int *py);

#ifdef __cplusplus
}
#endif
#endif
