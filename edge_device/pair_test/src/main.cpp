// pair_test: embedding MobileFaceNet INT8 tren chip cho cac anh mat da can san (112x112 RGB888).
//   /spiffs/pNNN.bin = 37632 byte RGB888; model /spiffs/mf_model.espdl
//   Moi anh in "EMB,<id>,<128 so int8>" (mu -8). PC tinh cosine cap va do chinh xac xac minh.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "dl_model_base.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_spiffs.h"
#include "esp_timer.h"
#include "face_align.h"

static const char *TAG = "pair_test";

extern "C" void app_main(void) {
  esp_vfs_spiffs_conf_t conf = {};
  conf.base_path = "/spiffs";
  conf.partition_label = "models";
  conf.max_files = 4;
  if (esp_vfs_spiffs_register(&conf) != ESP_OK) {
    ESP_LOGE(TAG, "SPIFFS mount failed");
    return;
  }
  dl::Model *mf = new dl::Model("/spiffs/mf_model.espdl", fbs::MODEL_LOCATION_IN_SDCARD);
  dl::TensorBase *in = mf->get_inputs().begin()->second;
  dl::TensorBase *out = mf->get_outputs().begin()->second;
  if (in->get_size() != 112 * 112 * 3) { ESP_LOGE(TAG, "input size %d", in->get_size()); return; }
  ESP_LOGI(TAG, "mf input exp=%d, emb size=%d exp=%d", (int)in->exponent, out->get_size(), (int)out->exponent);
  static uint8_t rgb[112 * 112 * 3];
  int n = 0;
  int64_t acc = 0;
  for (int idx = 0;; idx++) {
    char path[32];
    snprintf(path, sizeof(path), "/spiffs/p%03d.bin", idx);
    FILE *f = fopen(path, "rb");
    if (!f) break;
    size_t r = fread(rgb, 1, sizeof(rgb), f);
    fclose(f);
    if (r != sizeof(rgb)) { printf("EMB,%d,readfail\n", idx); continue; }
    fa_quantize_mfn(rgb, FA_MFN_OFFSET, (int8_t *)in->data);
    int64_t t0 = esp_timer_get_time();
    mf->run();
    acc += esp_timer_get_time() - t0;
    printf("EMB,%d", idx);
    for (int k = 0; k < out->get_size(); k++) printf(",%d", ((const int8_t *)out->data)[k]);
    printf("\n");
    n++;
  }
  printf("PAIR_DONE,%d\n", n);
  ESP_LOGI(TAG, "Xong. %d anh, run() trung binh %.1f ms", n, n ? acc / 1000.0 / n : 0.0);
}
