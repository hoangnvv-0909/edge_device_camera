/* Host test driver: face_align_cli img.bin w h lm.txt out.bin
 * img.bin is raw BGR888 (w*h*3); lm.txt has 10 floats; out.bin receives the
 * 112x112 RGB crop.  Exit code 4 means fa_align_112 rejected the landmarks. */
#include <stdio.h>
#include <stdlib.h>

#include "face_align.h"

int main(int argc, char **argv) {
  if (argc != 6) {
    fprintf(stderr, "usage: %s img.bin w h lm.txt out.bin\n", argv[0]);
    return 2;
  }
  int w = atoi(argv[2]), h = atoi(argv[3]);
  size_t n = (size_t)w * h * 3;
  uint8_t *img = malloc(n);
  FILE *f = fopen(argv[1], "rb");
  if (!img || !f || fread(img, 1, n, f) != n) return 3;
  fclose(f);
  float lm[10];
  f = fopen(argv[4], "r");
  if (!f) return 3;
  for (int i = 0; i < 10; i++)
    if (fscanf(f, "%f", &lm[i]) != 1) return 3;
  fclose(f);
  uint8_t out[FA_OUT_SIZE * FA_OUT_SIZE * 3];
  if (fa_align_112(img, w, h, w * 3, FA_BGR888, lm, out) != 0) return 4;
  f = fopen(argv[5], "wb");
  if (!f) return 3;
  fwrite(out, 1, sizeof out, f);
  fclose(f);
  free(img);
  return 0;
}
