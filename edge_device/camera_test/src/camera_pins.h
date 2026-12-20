/* Bảng chân camera của board. ĐIỀN LẠI khi biết board thật (xem PLAN_CAMERA.md, bước 0).
 *
 * Giá trị hiện tại là bảng chân Freenove ESP32-S3-WROOM CAM / ESP32-S3-EYE, phổ biến nhất
 * cho board "ESP32-S3 N16R8 CAM". Ngày 05/12/2026 camera_probe thử bảng này và cảm biến
 * KHÔNG trả lời (lỗi 0x106): hoặc cáp camera cắm chưa chặt, hoặc board dùng bảng chân khác.
 * -1 nghĩa là không nối.
 */
#pragma once

#define CAM_PIN_PWDN   -1
#define CAM_PIN_RESET  -1
#define CAM_PIN_XCLK   15
#define CAM_PIN_SIOD   4   /* SDA */
#define CAM_PIN_SIOC   5   /* SCL */
#define CAM_PIN_D7     16  /* Y9 */
#define CAM_PIN_D6     17  /* Y8 */
#define CAM_PIN_D5     18  /* Y7 */
#define CAM_PIN_D4     12  /* Y6 */
#define CAM_PIN_D3     10  /* Y5 */
#define CAM_PIN_D2     8   /* Y4 */
#define CAM_PIN_D1     9   /* Y3 */
#define CAM_PIN_D0     11  /* Y2 */
#define CAM_PIN_VSYNC  6
#define CAM_PIN_HREF   7
#define CAM_PIN_PCLK   13

/* Nút đăng ký: nút BOOT (GPIO0) có trên hầu hết board ESP32-S3. Không được trùng chân camera. */
#define BTN_GPIO       0
