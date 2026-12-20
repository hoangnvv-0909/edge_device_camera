// Task 2: nạp 1 model .espdl (Pico) từ SPIFFS, đưa vector golden vào, chạy, đo thời gian, so với mô phỏng.
// Dữ liệu trong /spiffs: model.espdl, input_int8.bin, sim_<tên output>.bin (float32 NHWC).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <vector>

#include "dl_model_base.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_spiffs.h"
#include "esp_timer.h"

static const char *TAG = "model_test";

static void mem(const char *tag) {
  ESP_LOGI(TAG, "[%s] heap internal free=%u KB, PSRAM free=%u KB", tag,
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
}

static bool read_file(const std::string &path, std::vector<uint8_t> &out) {
  FILE *f = fopen(path.c_str(), "rb");
  if (!f) return false;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  out.resize(n);
  size_t r = fread(out.data(), 1, n, f);
  fclose(f);
  return r == (size_t)n;
}

extern "C" void app_main(void) {
  mem("boot");

  esp_vfs_spiffs_conf_t conf = {};
  conf.base_path = "/spiffs";
  conf.partition_label = "models";
  conf.max_files = 8;
  conf.format_if_mount_failed = false;
  if (esp_vfs_spiffs_register(&conf) != ESP_OK) {
    ESP_LOGE(TAG, "SPIFFS mount failed: chua uploadfs?");
    return;
  }
  ESP_LOGI(TAG, "Files in /spiffs:");
  DIR *d = opendir("/spiffs");
  while (d) {
    dirent *e = readdir(d);
    if (!e) break;
    ESP_LOGI(TAG, "  %s", e->d_name);
  }
  if (d) closedir(d);

  // 1. Nạp model
  int64_t t0 = esp_timer_get_time();
  dl::Model *model = new dl::Model("/spiffs/model.espdl", fbs::MODEL_LOCATION_IN_SDCARD);
  ESP_LOGI(TAG, "Load model: %lld ms", (esp_timer_get_time() - t0) / 1000);
  mem("after load");

  auto inputs = model->get_inputs();
  auto outputs = model->get_outputs();
  for (auto &kv : inputs)
    ESP_LOGI(TAG, "input  %s size=%d exp=%d", kv.first.c_str(), kv.second->get_size(), (int)kv.second->exponent);
  for (auto &kv : outputs)
    ESP_LOGI(TAG, "output %s size=%d exp=%d", kv.first.c_str(), kv.second->get_size(), (int)kv.second->exponent);

  // 2. Đưa input golden vào
  std::vector<uint8_t> in;
  if (!read_file("/spiffs/input_int8.bin", in) || inputs.size() != 1) {
    ESP_LOGE(TAG, "khong doc duoc input_int8.bin");
    return;
  }
  dl::TensorBase *it = inputs.begin()->second;
  if ((int)in.size() != it->get_size()) {
    ESP_LOGE(TAG, "input size %u != tensor %d", (unsigned)in.size(), it->get_size());
    return;
  }
  // esp-dl dùng lại vùng đệm đầu vào cho activation: phải nạp lại ảnh trước MỖI lần run.
  auto set_in = [&]() { memcpy(it->data, in.data(), in.size()); };

  // 3. Chạy: 3 lần khởi động rồi 20 lần đo (không tính thời gian nạp ảnh)
  for (int i = 0; i < 3; i++) { set_in(); model->run(); }
  const int N = 20;
  int64_t acc = 0;
  for (int i = 0; i < N; i++) {
    set_in();
    int64_t ts = esp_timer_get_time();
    model->run();
    acc += esp_timer_get_time() - ts;
  }
  ESP_LOGI(TAG, "run(): %.1f ms trung binh (%d lan)", acc / 1000.0 / N, N);
  set_in();
  model->run();  // một lần run sạch để đối chiếu đầu ra
  mem("after run");

  // 4. So với mô phỏng INT8 và FP32 trên PC (float32 NHWC; chip: float = q * 2^exp)
  for (auto &kv : outputs) {
    dl::TensorBase *ot = kv.second;
    int n = ot->get_size();
    const int8_t *q = (const int8_t *)ot->data;
    float scale = std::ldexp(1.0f, (int)ot->exponent);
    const char *pre[2] = {"sim_", "fp32_"};
    for (int k = 0; k < 2; k++) {
      std::vector<uint8_t> ref;
      if (!read_file(std::string("/spiffs/") + pre[k] + kv.first + ".bin", ref) || (int)ref.size() != n * 4) {
        ESP_LOGW(TAG, "%s%s: khong co/lech file", pre[k], kv.first.c_str());
        continue;
      }
      const float *r = (const float *)ref.data();
      double dot = 0, na = 0, nb = 0, maxd = 0;
      for (int i = 0; i < n; i++) {
        double a = q[i] * scale, b = r[i];
        dot += a * b; na += a * a; nb += b * b;
        if (std::fabs(a - b) > maxd) maxd = std::fabs(a - b);
      }
      ESP_LOGI(TAG, "%-7s vs %-5s cosine=%.5f maxabs=%.4f | chip %.3f %.3f %.3f | ref %.3f %.3f %.3f",
               kv.first.c_str(), k ? "fp32" : "sim", dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12), maxd,
               q[0] * scale, q[1] * scale, q[2] * scale, r[0], r[1], r[2]);
    }
  }
  ESP_LOGI(TAG, "Xong.");
}
