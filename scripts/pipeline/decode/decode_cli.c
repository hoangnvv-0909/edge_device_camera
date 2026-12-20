/* Host test driver.
 *   decode_cli rf   in.bin out.txt score_thr nms_thr
 *   decode_cli pico in.bin out.txt score_thr iou_thr
 * rf in.bin:   loc[2058*4] conf[2058*2] lms[2058*10], float32.
 * pico in.bin: for scale 0..2: box[HW*4] then cls[HW*2], float32, NHWC order.
 * out.txt: one detection per line, "%.9g" fields:
 *   rf:   x1 y1 x2 y2 score kp0x kp0y ... kp4x kp4y
 *   pico: x1 y1 x2 y2 score cls
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "detect_decode.h"

static float *read_floats(FILE *f, size_t n) {
  float *p = malloc(n * sizeof(float));
  if (!p || fread(p, sizeof(float), n, f) != n) { fprintf(stderr, "short read\n"); exit(3); }
  return p;
}

int main(int argc, char **argv) {
  if (argc != 6) { fprintf(stderr, "usage: %s rf|pico in.bin out.txt thr nms\n", argv[0]); return 2; }
  FILE *f = fopen(argv[2], "rb");
  if (!f) return 3;
  FILE *o = fopen(argv[3], "w");
  if (!o) return 3;
  float thr = (float)atof(argv[4]), nms = (float)atof(argv[5]);
  if (!strcmp(argv[1], "rf")) {
    float *loc = read_floats(f, RF_NUM_PRIORS * 4), *conf = read_floats(f, RF_NUM_PRIORS * 2),
          *lms = read_floats(f, RF_NUM_PRIORS * 10);
    static rf_det_t out[750];
    int n = rf_decode(loc, conf, lms, thr, nms, out, 750);
    if (n < 0) return 4;
    for (int i = 0; i < n; i++) {
      fprintf(o, "%.9g %.9g %.9g %.9g %.9g", out[i].x1, out[i].y1, out[i].x2, out[i].y2, out[i].score);
      for (int k = 0; k < 10; k++) fprintf(o, " %.9g", out[i].kps[k]);
      fprintf(o, "\n");
    }
  } else {
    static const int hw[3] = {28 * 28, 14 * 14, 7 * 7};
    const float *box[3], *cls[3];
    for (int s = 0; s < 3; s++) { box[s] = read_floats(f, hw[s] * 4); cls[s] = read_floats(f, hw[s] * 2); }
    static pico_det_t out[100], scratch[PICO_NUM_ANCHORS * PICO_NUM_CLASSES];
    int n = pico_decode(box, cls, thr, nms, out, 100, scratch);
    if (n < 0) return 4;
    for (int i = 0; i < n; i++)
      fprintf(o, "%.9g %.9g %.9g %.9g %.9g %d\n", out[i].x1, out[i].y1, out[i].x2, out[i].y2, out[i].score, out[i].cls);
  }
  fclose(o);
  return 0;
}
