/* Output decoding for the two detectors, plain C99, float in / float out.
 *
 * Ports of RetinaFaceRunner.infer() (scripts/retinaface/detectors.py) and of
 * decode() in scripts/pico/espdet_quant_eval_phone.py.  The firmware turns the
 * int8 model outputs into float first (x = q * 2^exponent) and passes them
 * here.  Boxes are in network-input pixels (224 x 224); map them back to the
 * camera frame with the same scale and offset used by the letterbox.
 */
#ifndef DETECT_DECODE_H
#define DETECT_DECODE_H

#ifdef __cplusplus
extern "C" {
#endif

#define NET_SIZE 224

/* ---- RetinaFace-MobileNet0.25, 224 --------------------------------------
 * Priors: strides 8, 16, 32 with min sizes {16,32}, {64,128}, {256,512};
 * feature maps 28, 14, 7, two priors per cell, row-major (y, x, size).
 * 28*28*2 + 14*14*2 + 7*7*2 = 2058. */
#define RF_NUM_PRIORS 2058

typedef struct {
  float x1, y1, x2, y2, score;
  float kps[10]; /* left eye, right eye, nose, left mouth, right mouth: x,y */
} rf_det_t;

/* loc [2058][4], conf [2058][2] (softmax probabilities, face = index 1),
 * lms [2058][10], all float, prior order as above.  Keeps scores above
 * score_thr, NMS with nms_thr (py_cpu_nms arithmetic, +1 areas), at most
 * min(max_out, 750).  Result sorted by score, highest first.  Returns the
 * number of detections, or -1 on bad arguments. */
int rf_decode(const float *loc, const float *conf, const float *lms,
              float score_thr, float nms_thr, rf_det_t *out, int max_out);

/* ---- ESPDet-Pico, 224, classes 0 = phone, 1 = head ----------------------
 * Three scales, strides 8, 16, 32, grids 28, 14, 7.  For scale s:
 *   box[s]: [H*W][4] distances left, top, right, bottom in stride units
 *   cls[s]: [H*W][2] logits (the sigmoid is applied here)
 * both in row-major cell order (NHWC layout of the chip tensors). */
#define PICO_NUM_CLASSES 2
#define PICO_NUM_ANCHORS (28 * 28 + 14 * 14 + 7 * 7)

typedef struct {
  float x1, y1, x2, y2, score;
  int cls;
} pico_det_t;

/* Per-class NMS (IoU above iou_thr suppresses), sorted by score, at most
 * min(max_out, 100).  Returns the number of detections, or -1 on bad
 * arguments.  Needs about PICO_NUM_ANCHORS * 2 candidates of scratch on the
 * stack-free side: it allocates nothing and uses the caller's `scratch`
 * (PICO_NUM_ANCHORS * PICO_NUM_CLASSES entries). */
int pico_decode(const float *const box[3], const float *const cls[3],
                float score_thr, float iou_thr, pico_det_t *out, int max_out,
                pico_det_t *scratch);

#ifdef __cplusplus
}
#endif
#endif
