#include "cam_preproc.h"

#include <math.h>

void cp_rgb565_to_rgb888(const uint8_t *src, int w, int h, int big_endian, uint8_t *dst) {
  int n = w * h;
  for (int i = 0; i < n; i++) {
    unsigned p = big_endian ? ((unsigned)src[2 * i] << 8) | src[2 * i + 1] : ((unsigned)src[2 * i + 1] << 8) | src[2 * i];
    unsigned r = p >> 11, g = (p >> 5) & 63, b = p & 31;
    dst[3 * i] = (uint8_t)((r << 3) | (r >> 2));
    dst[3 * i + 1] = (uint8_t)((g << 2) | (g >> 4));
    dst[3 * i + 2] = (uint8_t)((b << 3) | (b >> 2));
  }
}

#define COEF_BITS 11
#define COEF_SCALE (1 << COEF_BITS)
#define MAX_DIM 1024

/* Hệ số nội suy một chiều kiểu cv2: f = (d + 0.5) * scale - 0.5, kẹp ở biên. */
static void coefs(int ssize, int dsize, int *idx, short *c0) {
  double scale = (double)ssize / dsize;
  for (int d = 0; d < dsize; d++) {
    float f = (float)((d + 0.5) * scale - 0.5);
    int sx = (int)floorf(f);
    f -= sx;
    if (sx < 0) { f = 0; sx = 0; }
    if (sx >= ssize - 1) { f = 0; sx = ssize - 1; }
    idx[d] = sx;
    c0[d] = (short)lrintf((1.f - f) * COEF_SCALE);
  }
}

static int8_t clamp8(int v) { return (int8_t)(v < -128 ? -128 : v > 127 ? 127 : v); }

int cp_letterbox_rf(const uint8_t *rgb, int w, int h, int size, int8_t *out, float *s_out, int *px_out, int *py_out) {
  if (!rgb || !out || w <= 0 || h <= 0 || size <= 0 || w > MAX_DIM || h > MAX_DIM || size > MAX_DIM) return -1;
  static const int mean_bgr[3] = {104, 117, 123};
  float s = (float)size / (float)(w > h ? w : h);
  int nw = (int)lrintf(w * s), nh = (int)lrintf(h * s);
  if (nw < 1) nw = 1;
  if (nh < 1) nh = 1;
  if (nw > size) nw = size;
  if (nh > size) nh = size;
  int px = (size - nw) / 2, py = (size - nh) / 2;

  for (int i = 0; i < size * size; i++)
    for (int c = 0; c < 3; c++) out[3 * i + c] = clamp8(114 - mean_bgr[c]);

  static int xi[MAX_DIM], yi[MAX_DIM];
  static short xc[MAX_DIM], yc[MAX_DIM];
  coefs(w, nw, xi, xc);
  coefs(h, nh, yi, yc);
  for (int dy = 0; dy < nh; dy++) {
    int y0 = yi[dy], y1 = y0 + 1 < h ? y0 + 1 : y0;
    int b0 = yc[dy], b1 = COEF_SCALE - b0;
    const uint8_t *r0 = rgb + (size_t)y0 * w * 3, *r1 = rgb + (size_t)y1 * w * 3;
    int8_t *o = out + ((size_t)(py + dy) * size + px) * 3;
    for (int dx = 0; dx < nw; dx++) {
      int x0 = xi[dx], x1 = x0 + 1 < w ? x0 + 1 : x0;
      int a0 = xc[dx], a1 = COEF_SCALE - a0;
      for (int c = 0; c < 3; c++) {
        int h0 = r0[3 * x0 + c] * a0 + r0[3 * x1 + c] * a1;
        int h1 = r1[3 * x0 + c] * a0 + r1[3 * x1 + c] * a1;
        /* Cách làm tròn của nhánh SIMD trong cv2 (VResizeLinearVec_32s8u), khớp bit với cv2.resize. */
        int v = ((((h0 >> 4) * b0) >> 16) + (((h1 >> 4) * b1) >> 16) + 2) >> 2;
        o[3 * dx + (2 - c)] = clamp8(v - mean_bgr[2 - c]); /* RGB vào, BGR ra */
      }
    }
  }
  *s_out = s;
  *px_out = px;
  *py_out = py;
  return 0;
}
