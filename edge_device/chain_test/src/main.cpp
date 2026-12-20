// chain_test: chuoi tren chip tren anh that (chua can), tu anh goc den embedding.
//   file /spiffs/cNN.bin = header(24 byte) + int8 input RetinaFace 224x224x3 (BGR tru mean, letterbox)
//                          + anh goc RGB888 (w*h*3)
//   RetinaFace -> rf_decode -> toa do ve anh goc -> fa_align_112 (C) -> MobileFaceNet -> in embedding
// Moi anh in mot dong "CHAIN,..." ra serial de phan tich tren PC (analyze_chain.py).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "detect_decode.h"
#include "dl_model_base.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_rom_crc.h"
#include "esp_spiffs.h"
#include "esp_timer.h"
#include "face_align.h"

static const char *TAG = "chain_test";

struct Header {
  int32_t w, h;
  float s, px, py;
  int32_t id;
};
static_assert(sizeof(Header) == 24, "header");

static const int RF_IN_BYTES = 224 * 224 * 3;

static unsigned psram_kb() { return heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024; }
static unsigned heap_kb() { return heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024; }

static float *to_float(dl::TensorBase *t, float *dst) {
  int n = t->get_size();
  if (t->dtype == dl::DATA_TYPE_FLOAT) {
    memcpy(dst, t->data, n * sizeof(float));
  } else {
    float s = std::ldexp(1.0f, (int)t->exponent);
    for (int i = 0; i < n; i++) dst[i] = ((const int8_t *)t->data)[i] * s;
  }
  return dst;
}

extern "C" void app_main(void) {
  esp_vfs_spiffs_conf_t conf = {};
  conf.base_path = "/spiffs";
  conf.partition_label = "models";
  conf.max_files = 4;
  if (esp_vfs_spiffs_register(&conf) != ESP_OK) {
    ESP_LOGE(TAG, "SPIFFS mount failed: chua uploadfs?");
    return;
  }
  dl::Model *rf = new dl::Model("/spiffs/rf_model.espdl", fbs::MODEL_LOCATION_IN_SDCARD);
  dl::Model *mf = new dl::Model("/spiffs/mf_model.espdl", fbs::MODEL_LOCATION_IN_SDCARD);
  ESP_LOGI(TAG, "da nap RetinaFace va MobileFaceNet: noi bo trong %u KB, PSRAM trong %u KB", heap_kb(), psram_kb());

  dl::TensorBase *rf_in = rf->get_inputs().begin()->second;
  dl::TensorBase *mf_in = mf->get_inputs().begin()->second;
  auto rf_out = rf->get_outputs();
  auto mf_out = mf->get_outputs();
  dl::TensorBase *t_loc = rf_out["output0"], *t_lms = rf_out["592"], *t_conf = rf_out["593"];
  dl::TensorBase *t_emb = mf_out.begin()->second;
  if (!t_loc || !t_lms || !t_conf || rf_in->get_size() != RF_IN_BYTES || mf_in->get_size() != 112 * 112 * 3) {
    ESP_LOGE(TAG, "giao dien tensor khong nhu mong doi");
    return;
  }
  ESP_LOGI(TAG, "mf input exp=%d, emb size=%d exp=%d", (int)mf_in->exponent, t_emb->get_size(), (int)t_emb->exponent);

  float *loc = (float *)heap_caps_malloc(RF_NUM_PRIORS * 4 * sizeof(float), MALLOC_CAP_SPIRAM);
  float *lms = (float *)heap_caps_malloc(RF_NUM_PRIORS * 10 * sizeof(float), MALLOC_CAP_SPIRAM);
  float *conf_f = (float *)heap_caps_malloc(RF_NUM_PRIORS * 2 * sizeof(float), MALLOC_CAP_SPIRAM);
  rf_det_t *dets = (rf_det_t *)heap_caps_malloc(750 * sizeof(rf_det_t), MALLOC_CAP_SPIRAM);
  uint8_t *crop = (uint8_t *)heap_caps_malloc(112 * 112 * 3, MALLOC_CAP_SPIRAM);
  if (!loc || !lms || !conf_f || !dets || !crop) { ESP_LOGE(TAG, "het bo nho"); return; }

  int count = 0, found = 0;
  for (int idx = 0;; idx++) {
    char path[32];
    snprintf(path, sizeof(path), "/spiffs/c%02d.bin", idx);
    FILE *f = fopen(path, "rb");
    if (!f) break;
    Header h;
    uint8_t *rgb = nullptr;
    bool ok = fread(&h, sizeof(h), 1, f) == 1 && fread(rf_in->data, 1, RF_IN_BYTES, f) == (size_t)RF_IN_BYTES;
    if (ok) {
      size_t n = (size_t)h.w * h.h * 3;
      rgb = (uint8_t *)heap_caps_malloc(n, MALLOC_CAP_SPIRAM);
      ok = rgb && fread(rgb, 1, n, f) == n;
    }
    fclose(f);
    if (!ok) { printf("CHAIN,%d,readfail\n", idx); heap_caps_free(rgb); continue; }
    count++;

    int64_t t0 = esp_timer_get_time();
    rf->run();
    int64_t t1 = esp_timer_get_time();
    to_float(t_loc, loc);
    to_float(t_lms, lms);
    to_float(t_conf, conf_f);
    int n = rf_decode(loc, conf_f, lms, 0.5f, 0.4f, dets, 750);
    int64_t t2 = esp_timer_get_time();
    if (n <= 0) {
      printf("CHAIN,%d,%d,nodet\n", (int)h.id, n);
      heap_caps_free(rgb);
      continue;
    }
    found++;
    const rf_det_t &d = dets[0];
    float lm[10];
    for (int k = 0; k < 5; k++) {
      lm[2 * k] = (d.kps[2 * k] - h.px) / h.s;
      lm[2 * k + 1] = (d.kps[2 * k + 1] - h.py) / h.s;
    }
    int ar = fa_align_112(rgb, h.w, h.h, h.w * 3, FA_RGB888, lm, crop);
    int64_t t3 = esp_timer_get_time();
    if (ar != 0) {
      printf("CHAIN,%d,%d,alignfail\n", (int)h.id, n);
      heap_caps_free(rgb);
      continue;
    }
    unsigned crc = esp_rom_crc32_le(0, crop, 112 * 112 * 3);
    fa_quantize_mfn(crop, FA_MFN_OFFSET, (int8_t *)mf_in->data);
    mf->run();
    int64_t t4 = esp_timer_get_time();

    // CHAIN,id,ndet,score,w,h,crc,lm0..lm9 (hex float, goc),emb (int8 x128),ms_rf,ms_dec,ms_align,ms_mf
    printf("CHAIN,%d,%d,%.4f,%d,%d,%08x", (int)h.id, n, d.score, (int)h.w, (int)h.h, crc);
    for (int k = 0; k < 10; k++) printf(",%a", lm[k]);
    printf(",E");
    for (int k = 0; k < t_emb->get_size(); k++) printf(",%d", ((const int8_t *)t_emb->data)[k]);
    printf(",T,%.1f,%.2f,%.2f,%.1f\n", (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, (t3 - t2) / 1000.0, (t4 - t3) / 1000.0);
    heap_caps_free(rgb);
  }
  printf("CHAIN_DONE,%d,%d\n", count, found);
  ESP_LOGI(TAG, "Xong. %d anh, %d tim thay mat; PSRAM trong %u KB", count, found, psram_kb());
}
