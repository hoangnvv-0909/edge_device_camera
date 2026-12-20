#include "detect_decode.h"

#include <math.h>
#include <stddef.h>

/* ------------------------------------------------------------ RetinaFace */

static const int kRfSteps[3] = {8, 16, 32};
static const int kRfMin[3][2] = {{16, 32}, {64, 128}, {256, 512}};
#define RF_V0 0.1f
#define RF_V1 0.2f
#define RF_TOPK 5000
#define RF_KEEP 750

/* Highest score first; equal scores keep prior order (stable). */
static int cmp_idx_desc(const float *s, int a, int b) {
  if (s[a] > s[b]) return -1;
  if (s[a] < s[b]) return 1;
  return a < b ? -1 : a > b;
}

/* Insertion-free merge sort of idx[0..n) by cmp_idx_desc; tmp has n entries. */
static void sort_idx(const float *s, int *idx, int *tmp, int n) {
  for (int w = 1; w < n; w *= 2) {
    for (int lo = 0; lo < n; lo += 2 * w) {
      int mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n;
      int i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = cmp_idx_desc(s, idx[i], idx[j]) <= 0 ? idx[i++] : idx[j++];
      while (i < mid) tmp[k++] = idx[i++];
      while (j < hi) tmp[k++] = idx[j++];
    }
    for (int k = 0; k < n; k++) idx[k] = tmp[k];
  }
}

int rf_decode(const float *loc, const float *conf, const float *lms,
              float score_thr, float nms_thr, rf_det_t *out, int max_out) {
  if (!loc || !conf || !lms || !out || max_out < 1) return -1;
  static rf_det_t cand[RF_NUM_PRIORS];
  static float score[RF_NUM_PRIORS];
  static int idx[RF_NUM_PRIORS], tmp[RF_NUM_PRIORS];
  int n = 0, p = 0;
  for (int k = 0; k < 3; k++) {
    int f = (NET_SIZE + kRfSteps[k] - 1) / kRfSteps[k];
    for (int i = 0; i < f; i++)
      for (int j = 0; j < f; j++)
        for (int m = 0; m < 2; m++, p++) {
          float s = conf[2 * p + 1];
          if (!(s > score_thr)) continue;
          float pcx = (j + 0.5f) * kRfSteps[k] / NET_SIZE;
          float pcy = (i + 0.5f) * kRfSteps[k] / NET_SIZE;
          float pw = (float)kRfMin[k][m] / NET_SIZE, ph = pw;
          const float *l = loc + 4 * p, *g = lms + 10 * p;
          float cx = pcx + l[0] * RF_V0 * pw, cy = pcy + l[1] * RF_V0 * ph;
          float w = pw * expf(l[2] * RF_V1), h = ph * expf(l[3] * RF_V1);
          rf_det_t *d = &cand[n];
          d->x1 = (cx - w / 2) * NET_SIZE; d->y1 = (cy - h / 2) * NET_SIZE;
          d->x2 = (cx - w / 2 + w) * NET_SIZE; d->y2 = (cy - h / 2 + h) * NET_SIZE;
          d->score = s;
          for (int q = 0; q < 5; q++) {
            d->kps[2 * q] = (pcx + g[2 * q] * RF_V0 * pw) * NET_SIZE;
            d->kps[2 * q + 1] = (pcy + g[2 * q + 1] * RF_V0 * ph) * NET_SIZE;
          }
          score[n] = s;
          idx[n] = n;
          n++;
        }
  }
  if (n > RF_TOPK) n = RF_TOPK; /* cannot happen with 2058 priors; kept for parity */
  sort_idx(score, idx, tmp, n);

  int limit = max_out < RF_KEEP ? max_out : RF_KEEP, kept = 0;
  static char dead[RF_NUM_PRIORS];
  for (int a = 0; a < n; a++) dead[a] = 0;
  for (int a = 0; a < n && kept < limit; a++) {
    if (dead[a]) continue;
    const rf_det_t *A = &cand[idx[a]];
    out[kept++] = *A;
    float aa = (A->x2 - A->x1 + 1) * (A->y2 - A->y1 + 1);
    for (int b = a + 1; b < n; b++) {
      if (dead[b]) continue;
      const rf_det_t *B = &cand[idx[b]];
      float xx1 = A->x1 > B->x1 ? A->x1 : B->x1, yy1 = A->y1 > B->y1 ? A->y1 : B->y1;
      float xx2 = A->x2 < B->x2 ? A->x2 : B->x2, yy2 = A->y2 < B->y2 ? A->y2 : B->y2;
      float iw = xx2 - xx1 + 1, ih = yy2 - yy1 + 1;
      float inter = (iw > 0 ? iw : 0) * (ih > 0 ? ih : 0);
      float ab = (B->x2 - B->x1 + 1) * (B->y2 - B->y1 + 1);
      if (inter / (aa + ab - inter) > nms_thr) dead[b] = 1;
    }
  }
  return kept;
}

/* ------------------------------------------------------------------ Pico */

static const int kPicoGrid[3] = {28, 14, 7};
static const int kPicoStride[3] = {8, 16, 32};
#define PICO_MAXDET 100

int pico_decode(const float *const box[3], const float *const cls[3],
                float score_thr, float iou_thr, pico_det_t *out, int max_out,
                pico_det_t *scratch) {
  if (!box || !cls || !out || !scratch || max_out < 1) return -1;
  int n = 0;
  for (int s = 0; s < 3; s++) {
    int g = kPicoGrid[s];
    float st = (float)kPicoStride[s];
    for (int y = 0; y < g; y++)
      for (int x = 0; x < g; x++) {
        int a = y * g + x;
        const float *b = box[s] + 4 * a;
        for (int c = 0; c < PICO_NUM_CLASSES; c++) {
          float sc = 1.0f / (1.0f + expf(-cls[s][PICO_NUM_CLASSES * a + c]));
          if (!(sc > score_thr)) continue;
          float ax = x + 0.5f, ay = y + 0.5f;
          pico_det_t *d = &scratch[n++];
          d->x1 = (ax - b[0]) * st; d->y1 = (ay - b[1]) * st;
          d->x2 = (ax + b[2]) * st; d->y2 = (ay + b[3]) * st;
          d->score = sc; d->cls = c;
        }
      }
  }
  /* selection sort by score is O(n^2); candidates above 0.25 are few, but at
   * the evaluation threshold 0.001 use the merge sort on indices instead. */
  static float score[PICO_NUM_ANCHORS * PICO_NUM_CLASSES];
  static int idx[PICO_NUM_ANCHORS * PICO_NUM_CLASSES], tmp[PICO_NUM_ANCHORS * PICO_NUM_CLASSES];
  static char dead[PICO_NUM_ANCHORS * PICO_NUM_CLASSES];
  for (int i = 0; i < n; i++) { score[i] = scratch[i].score; idx[i] = i; dead[i] = 0; }
  sort_idx(score, idx, tmp, n);

  int limit = max_out < PICO_MAXDET ? max_out : PICO_MAXDET, kept = 0;
  for (int a = 0; a < n && kept < limit; a++) {
    if (dead[a]) continue;
    const pico_det_t *A = &scratch[idx[a]];
    out[kept++] = *A;
    float aa = (A->x2 - A->x1) * (A->y2 - A->y1);
    for (int b = a + 1; b < n; b++) {
      if (dead[b]) continue;
      const pico_det_t *B = &scratch[idx[b]];
      if (B->cls != A->cls) continue; /* per-class (batched) NMS */
      float xx1 = A->x1 > B->x1 ? A->x1 : B->x1, yy1 = A->y1 > B->y1 ? A->y1 : B->y1;
      float xx2 = A->x2 < B->x2 ? A->x2 : B->x2, yy2 = A->y2 < B->y2 ? A->y2 : B->y2;
      float iw = xx2 - xx1, ih = yy2 - yy1;
      float inter = (iw > 0 ? iw : 0) * (ih > 0 ? ih : 0);
      float ab = (B->x2 - B->x1) * (B->y2 - B->y1);
      if (inter / (aa + ab - inter) > iou_thr) dead[b] = 1;
    }
  }
  return kept;
}
