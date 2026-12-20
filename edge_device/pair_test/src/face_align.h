/* Five-point ArcFace alignment to 112x112, no dependencies (plain C99).
 *
 * C port of align_face_bgr() / similarity_transform() in ../face_pipeline.py.
 * It reproduces cv2.warpAffine(INTER_LINEAR, BORDER_CONSTANT, 0): same
 * fixed-point coordinates (1/32 pixel) and same 15-bit bilinear weights, so
 * the output should equal the Python crop bit for bit (test_face_align.py).
 *
 * Landmark order: left eye, right eye, nose, left mouth, right mouth, as
 * x0,y0,x1,y1,... in pixel coordinates of the image passed to fa_align_112.
 * If the detector ran on a resized frame, scale the landmarks back first.
 */
#ifndef FACE_ALIGN_H
#define FACE_ALIGN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FA_OUT_SIZE 112

/* Source pixel layout of the 3-channel image. */
typedef enum { FA_RGB888 = 0, FA_BGR888 = 1 } fa_format_t;

/* Least-squares similarity transform (Umeyama, no reflection) taking the five
 * landmarks to the ArcFace 112x112 template.  m = {a, b, tx, c, d, ty}, the
 * 2x3 matrix [[a b tx],[c d ty]].  Returns 0 on success, -1 for degenerate
 * (non-finite or collapsed) landmarks. */
int fa_similarity(const float landmarks[10], float m[6]);

/* Warp img (h rows of w pixels, row pitch stride bytes) with matrix m to a
 * 112x112 RGB888 crop in out (37 632 bytes).  Pixels outside the image are 0.
 * Returns 0 on success, -1 on a singular matrix or bad arguments. */
int fa_warp_112(const uint8_t *img, int w, int h, int stride, fa_format_t fmt,
                const float m[6], uint8_t *out);

/* fa_similarity + fa_warp_112. */
int fa_align_112(const uint8_t *img, int w, int h, int stride, fa_format_t fmt,
                 const float landmarks[10], uint8_t *out);

/* MobileFaceNet input: x = (v - 127.5) / 128, quantised with exponent -7, is
 * q = round(v - 127.5).  Every value is an exact tie, so the rounding rule
 * decides between v-128 (ties down) and v-127 (ties up).  esp-ppq quantises for
 * esp32s3 with ROUND_HALF_UP (EspdlQuantizer.py, ESPDL_S3_INT8) and esp-dl
 * documents round half up for s3 (dl::tool::round_half_up = floor(x + 0.5)),
 * so ties go up: q = v - 127, FA_MFN_OFFSET.  Confirm on the chip build. */
#define FA_MFN_OFFSET 127

void fa_quantize_mfn(const uint8_t *rgb112, int offset, int8_t *out); /* pass FA_MFN_OFFSET */

#ifdef __cplusplus
}
#endif
#endif
