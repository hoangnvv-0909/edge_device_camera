#include "face_align.h"

#include <math.h>
#include <stddef.h>

/* float32, like ARCFACE_TEMPLATE_112 in Python (np.float32). */
static const float kTemplate[10] = {
    38.2946f, 51.6963f, 73.5318f, 51.5014f, 56.0252f,
    71.7366f, 41.5493f, 92.3655f, 70.7299f, 92.2041f,
};

/* Same as OpenCV saturate_cast<int>(double): round half to even. */
static int round_int(double v) {
  if (v >= 2147483647.0) return 2147483647;
  if (v <= -2147483648.0) return -2147483647 - 1;
  return (int)lrint(v);
}

int fa_similarity(const float landmarks[10], float m[6]) {
  double sx = 0, sy = 0, dx = 0, dy = 0;
  for (int i = 0; i < 5; i++) {
    double x = landmarks[2 * i], y = landmarks[2 * i + 1];
    if (!isfinite(x) || !isfinite(y)) return -1;
    sx += x; sy += y;
    dx += kTemplate[2 * i]; dy += kTemplate[2 * i + 1];
  }
  sx /= 5; sy /= 5; dx /= 5; dy /= 5;

  /* In 2-D the optimal proper-rotation similarity is z -> (a + ib) z + t with
   * a + ib = sum(conj(s) d) / sum(|s|^2); this equals the SVD form used in
   * Python when reflection is disabled. */
  double num_a = 0, num_b = 0, var = 0;
  for (int i = 0; i < 5; i++) {
    double x = landmarks[2 * i] - sx, y = landmarks[2 * i + 1] - sy;
    double u = kTemplate[2 * i] - dx, v = kTemplate[2 * i + 1] - dy;
    num_a += x * u + y * v;
    num_b += x * v - y * u;
    var += x * x + y * y;
  }
  if (var <= 2.220446049250313e-16 * 5) return -1;
  double a = num_a / var, b = num_b / var;
  m[0] = (float)a;  m[1] = (float)-b; m[2] = (float)(dx - (a * sx - b * sy));
  m[3] = (float)b;  m[4] = (float)a;  m[5] = (float)(dy - (b * sx + a * sy));
  return 0;
}

int fa_warp_112(const uint8_t *img, int w, int h, int stride, fa_format_t fmt,
                const float m[6], uint8_t *out) {
  if (!img || !out || w < 1 || h < 1 || stride < 3 * w) return -1;

  /* Invert the forward matrix in double, as cv::invertAffineTransform. */
  double m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3], m4 = m[4], m5 = m[5];
  double d = m0 * m4 - m1 * m3;
  if (d == 0.0 || !isfinite(d)) return -1;
  d = 1.0 / d;
  double a11 = m4 * d, a22 = m0 * d, a12 = -m1 * d, a21 = -m3 * d;
  double b1 = -a11 * m2 - a12 * m5, b2 = -a21 * m2 - a22 * m5;

  enum { AB_BITS = 10, INTER_BITS = 5, TAB = 1 << INTER_BITS };
  const int round_delta = (1 << AB_BITS) / TAB / 2;
  const int r0 = fmt == FA_RGB888 ? 0 : 2, r2 = 2 - r0;

  int adelta[FA_OUT_SIZE], bdelta[FA_OUT_SIZE];
  for (int x = 0; x < FA_OUT_SIZE; x++) {
    adelta[x] = round_int(a11 * x * (1 << AB_BITS));
    bdelta[x] = round_int(a21 * x * (1 << AB_BITS));
  }

  for (int y = 0; y < FA_OUT_SIZE; y++) {
    int X0 = round_int((a12 * y + b1) * (1 << AB_BITS)) + round_delta;
    int Y0 = round_int((a22 * y + b2) * (1 << AB_BITS)) + round_delta;
    uint8_t *dst = out + (size_t)y * FA_OUT_SIZE * 3;
    for (int x = 0; x < FA_OUT_SIZE; x++, dst += 3) {
      int X = (X0 + adelta[x]) >> (AB_BITS - INTER_BITS);
      int Y = (Y0 + bdelta[x]) >> (AB_BITS - INTER_BITS);
      int fx = X & (TAB - 1), fy = Y & (TAB - 1);
      int sx = X >> INTER_BITS, sy = Y >> INTER_BITS;
      /* 15-bit weights; k/1024 * 32768 = 32k is exact, so they sum to 32768. */
      int wt[4] = {(TAB - fx) * (TAB - fy) * 32, fx * (TAB - fy) * 32,
                   (TAB - fx) * fy * 32, fx * fy * 32};
      int acc[3] = {1 << 14, 1 << 14, 1 << 14};
      for (int k = 0; k < 4; k++) {
        int px = sx + (k & 1), py = sy + (k >> 1);
        if (px < 0 || px >= w || py < 0 || py >= h) continue; /* value 0 */
        const uint8_t *p = img + (size_t)py * stride + (size_t)px * 3;
        acc[0] += p[r0] * wt[k];
        acc[1] += p[1] * wt[k];
        acc[2] += p[r2] * wt[k];
      }
      dst[0] = (uint8_t)(acc[0] >> 15);
      dst[1] = (uint8_t)(acc[1] >> 15);
      dst[2] = (uint8_t)(acc[2] >> 15);
    }
  }
  return 0;
}

int fa_align_112(const uint8_t *img, int w, int h, int stride, fa_format_t fmt,
                 const float landmarks[10], uint8_t *out) {
  float m[6];
  if (fa_similarity(landmarks, m) != 0) return -1;
  return fa_warp_112(img, w, h, stride, fmt, m, out);
}

void fa_quantize_mfn(const uint8_t *rgb112, int offset, int8_t *out) {
  for (int i = 0; i < FA_OUT_SIZE * FA_OUT_SIZE * 3; i++) {
    int q = (int)rgb112[i] - offset;
    out[i] = (int8_t)(q < -128 ? -128 : q > 127 ? 127 : q);
  }
}
