// Task 3: nạp đồng thời ba model .espdl (RetinaFace, MobileFaceNet, Pico) từ SPIFFS,
// chạy từng cái với vector golden, đo thời gian và bộ nhớ, so đầu ra với mô phỏng/FP32.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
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

static const char *TAG = "three_models";

struct Entry {
  const char *p;     // tiền tố file
  const char *name;  // tên hiển thị
  dl::Model *model;
};
static Entry g_models[] = {{"rf", "RetinaFace224", nullptr}, {"mf", "MobileFaceNet", nullptr}, {"pc", "Pico224", nullptr}};

static unsigned psram_kb() { return heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024; }
static unsigned heap_kb() { return heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024; }
static unsigned largest_psram_kb() { return heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM) / 1024; }

static void mem(const char *tag) {
  ESP_LOGI(TAG, "[%s] internal free=%u KB, PSRAM free=%u KB (khối lớn nhất %u KB)", tag, heap_kb(), psram_kb(),
           largest_psram_kb());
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

// Đổi một tensor đầu ra sang float (q * 2^mũ, hoặc copy nếu đã là float32) vào bộ đệm PSRAM.
static float *to_float(dl::TensorBase *t) {
  int n = t->get_size();
  float *f = (float *)heap_caps_malloc(n * sizeof(float), MALLOC_CAP_SPIRAM);
  if (!f) return nullptr;
  if (t->dtype == dl::DATA_TYPE_FLOAT) {
    memcpy(f, t->data, n * sizeof(float));
  } else {
    float s = std::ldexp(1.0f, (int)t->exponent);
    for (int i = 0; i < n; i++) f[i] = ((const int8_t *)t->data)[i] * s;
  }
  return f;
}

// Như to_float nhưng ghi vào bộ đệm có sẵn (dùng trong vòng chuỗi, tránh cấp phát mỗi ảnh).
static void to_float_into(dl::TensorBase *t, float *dst) {
  int n = t->get_size();
  if (t->dtype == dl::DATA_TYPE_FLOAT) {
    memcpy(dst, t->data, n * sizeof(float));
  } else {
    float s = std::ldexp(1.0f, (int)t->exponent);
    for (int i = 0; i < n; i++) dst[i] = ((const int8_t *)t->data)[i] * s;
  }
}

static dl::TensorBase *find_out(const std::map<std::string, dl::TensorBase *> &o, const char *name) {
  auto it = o.find(name);
  return it == o.end() ? nullptr : it->second;
}

// Giải mã RetinaFace (loc "output0", landmark "592", conf "593") và in phát hiện, tọa độ trong khung 224.
static void decode_rf(const std::map<std::string, dl::TensorBase *> &o) {
  dl::TensorBase *tl = find_out(o, "output0"), *tm = find_out(o, "592"), *tc = find_out(o, "593");
  if (!tl || !tm || !tc) { ESP_LOGE(TAG, "decode_rf: thieu output"); return; }
  float *loc = to_float(tl), *lms = to_float(tm), *conf = to_float(tc);
  rf_det_t *out = (rf_det_t *)heap_caps_malloc(750 * sizeof(rf_det_t), MALLOC_CAP_SPIRAM);
  if (loc && lms && conf && out) {
    int64_t t0 = esp_timer_get_time();
    int n = rf_decode(loc, conf, lms, 0.5f, 0.4f, out, 750);
    ESP_LOGI(TAG, "rf_decode: %d mat, %.1f ms", n, (esp_timer_get_time() - t0) / 1000.0);
    for (int i = 0; i < n && i < 3; i++)
      ESP_LOGI(TAG, "  det%d box=(%.2f %.2f %.2f %.2f) score=%.3f kps=(%.1f %.1f)(%.1f %.1f)(%.1f %.1f)(%.1f %.1f)(%.1f %.1f)", i,
               out[i].x1, out[i].y1, out[i].x2, out[i].y2, out[i].score, out[i].kps[0], out[i].kps[1], out[i].kps[2],
               out[i].kps[3], out[i].kps[4], out[i].kps[5], out[i].kps[6], out[i].kps[7], out[i].kps[8], out[i].kps[9]);
  }
  heap_caps_free(loc); heap_caps_free(lms); heap_caps_free(conf); heap_caps_free(out);
}

// Giải mã Pico (box0..2, score0..2); class 0 = phone, 1 = head. Ngưỡng 0.25, IoU 0.6 như golden.
static void decode_pico(const std::map<std::string, dl::TensorBase *> &o) {
  static const char *bn[3] = {"box0", "box1", "box2"}, *sn[3] = {"score0", "score1", "score2"};
  float *bx[3], *sc[3];
  bool ok = true;
  for (int s = 0; s < 3; s++) {
    dl::TensorBase *b = find_out(o, bn[s]), *c = find_out(o, sn[s]);
    bx[s] = b ? to_float(b) : nullptr;
    sc[s] = c ? to_float(c) : nullptr;
    ok = ok && bx[s] && sc[s];
  }
  pico_det_t *out = (pico_det_t *)heap_caps_malloc(100 * sizeof(pico_det_t), MALLOC_CAP_SPIRAM);
  pico_det_t *scratch =
      (pico_det_t *)heap_caps_malloc(PICO_NUM_ANCHORS * PICO_NUM_CLASSES * sizeof(pico_det_t), MALLOC_CAP_SPIRAM);
  if (ok && out && scratch) {
    const float *b[3] = {bx[0], bx[1], bx[2]}, *c[3] = {sc[0], sc[1], sc[2]};
    int64_t t0 = esp_timer_get_time();
    int n = pico_decode(b, c, 0.25f, 0.6f, out, 100, scratch);
    ESP_LOGI(TAG, "pico_decode: %d vat, %.1f ms", n, (esp_timer_get_time() - t0) / 1000.0);
    for (int i = 0; i < n && i < 5; i++)
      ESP_LOGI(TAG, "  det%d cls=%d(%s) box=(%.2f %.2f %.2f %.2f) score=%.3f", i, out[i].cls,
               out[i].cls ? "head" : "phone", out[i].x1, out[i].y1, out[i].x2, out[i].y2, out[i].score);
  } else {
    ESP_LOGE(TAG, "decode_pico: thieu output hoac het bo nho");
  }
  for (int s = 0; s < 3; s++) { heap_caps_free(bx[s]); heap_caps_free(sc[s]); }
  heap_caps_free(out); heap_caps_free(scratch);
}

static void compare(const Entry &e, const std::string &tname, dl::TensorBase *ot, const char *sfx = "") {
  int n = ot->get_size();
  bool is_float = ot->dtype == dl::DATA_TYPE_FLOAT;
  float scale = std::ldexp(1.0f, (int)ot->exponent);
  const char *tag[2] = {"s", "f"};
  const char *lab[2] = {"sim", "fp32"};
  for (int k = 0; k < 2; k++) {
    std::vector<uint8_t> ref;
    std::string path = std::string("/spiffs/") + e.p + "_" + tag[k] + "_" + tname + ".bin";
    if (!read_file(path, ref) || (int)ref.size() != n * 4) {
      ESP_LOGW(TAG, "  %s: thieu/lech file %s", tname.c_str(), path.c_str());
      continue;
    }
    const float *r = (const float *)ref.data();
    double dot = 0, na = 0, nb = 0, maxd = 0;
    for (int i = 0; i < n; i++) {
      double a = is_float ? ((const float *)ot->data)[i] : ((const int8_t *)ot->data)[i] * scale;
      double b = r[i];
      dot += a * b; na += a * a; nb += b * b;
      if (std::fabs(a - b) > maxd) maxd = std::fabs(a - b);
    }
    ESP_LOGI(TAG, "  %-10s%s vs %-4s cosine=%.5f maxabs=%.4f", tname.c_str(), sfx, lab[k],
             dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12), maxd);
  }
}

// Thu cap SRAM noi bo cho vung activation (max_internal_size) va do lai run().
[[maybe_unused]] static void exp_internal(Entry &e) {
  std::vector<uint8_t> in;
  read_file(std::string("/spiffs/") + e.p + "_in.bin", in);
  static const int sizes[] = {64 * 1024};
  for (int sz : sizes) {
    unsigned big = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) / 1024;
    if (sz / 1024 + 8 > (int)big) { ESP_LOGI(TAG, "[EXP %s] bo qua %d KB: khoi noi bo lien lon nhat %u KB", e.name, sz / 1024, big); continue; }
    unsigned h0 = heap_kb(), p0 = psram_kb();
    dl::Model *m = new dl::Model((std::string("/spiffs/") + e.p + "_model.espdl").c_str(),
                                 fbs::MODEL_LOCATION_IN_SDCARD, sz);
    ESP_LOGI(TAG, "[EXP %s] max_internal=%d KB: noi bo dung %u KB, PSRAM dung %u KB", e.name, sz / 1024, h0 - heap_kb(),
             p0 - psram_kb());
    dl::TensorBase *it = m->get_inputs().begin()->second;
    for (int i = 0; i < 3; i++) { memcpy(it->data, in.data(), in.size()); m->run(); }
    int64_t acc = 0;
    for (int i = 0; i < 5; i++) {
      memcpy(it->data, in.data(), in.size());
      int64_t ts = esp_timer_get_time();
      m->run();
      acc += esp_timer_get_time() - ts;
    }
    ESP_LOGI(TAG, "[EXP %s] max_internal=%d KB: run() %.1f ms", e.name, sz / 1024, acc / 1000.0 / 5);
    if (sz == 64 * 1024) { memcpy(it->data, in.data(), in.size()); m->profile_module(true); }
    delete m;
  }
}

// ---- Chế độ chuỗi (đã merge từ chain_test) ----
// Nếu SPIFFS có /spiffs/c00.bin thì bỏ qua phần golden và chạy chuỗi trên ảnh thật:
//   RetinaFace -> rf_decode -> tọa độ về ảnh gốc -> fa_align_112 (C) -> MobileFaceNet -> in embedding.
//   cNN.bin = header 24 byte + int8 input RetinaFace 224x224x3 (BGR trừ mean, letterbox) + ảnh gốc RGB888.
// Mỗi ảnh in một dòng "CHAIN,..." (định dạng cũ, dùng được analyze_chain.py).
struct ChainHeader {
  int32_t w, h;
  float s, px, py;
  int32_t id;
};
static_assert(sizeof(ChainHeader) == 24, "header");

static bool chain_data_present() {
  FILE *f = fopen("/spiffs/c00.bin", "rb");
  if (f) fclose(f);
  return f != nullptr;
}

static void run_chain(dl::Model *rf, dl::Model *mf) {
  const int RF_IN_BYTES = 224 * 224 * 3;
  dl::TensorBase *rf_in = rf->get_inputs().begin()->second;
  dl::TensorBase *mf_in = mf->get_inputs().begin()->second;
  auto rf_out = rf->get_outputs();
  auto mf_out = mf->get_outputs();
  dl::TensorBase *t_loc = find_out(rf_out, "output0"), *t_lms = find_out(rf_out, "592"), *t_conf = find_out(rf_out, "593");
  dl::TensorBase *t_emb = mf_out.begin()->second;
  if (!t_loc || !t_lms || !t_conf || rf_in->get_size() != RF_IN_BYTES || mf_in->get_size() != 112 * 112 * 3) {
    ESP_LOGE(TAG, "chain: giao dien tensor khong nhu mong doi");
    return;
  }
  float *loc = (float *)heap_caps_malloc(RF_NUM_PRIORS * 4 * sizeof(float), MALLOC_CAP_SPIRAM);
  float *lms = (float *)heap_caps_malloc(RF_NUM_PRIORS * 10 * sizeof(float), MALLOC_CAP_SPIRAM);
  float *conf_f = (float *)heap_caps_malloc(RF_NUM_PRIORS * 2 * sizeof(float), MALLOC_CAP_SPIRAM);
  rf_det_t *dets = (rf_det_t *)heap_caps_malloc(750 * sizeof(rf_det_t), MALLOC_CAP_SPIRAM);
  uint8_t *crop = (uint8_t *)heap_caps_malloc(112 * 112 * 3, MALLOC_CAP_SPIRAM);
  if (!loc || !lms || !conf_f || !dets || !crop) { ESP_LOGE(TAG, "chain: het bo nho"); return; }

  int count = 0, found = 0;
  for (int idx = 0;; idx++) {
    char path[32];
    snprintf(path, sizeof(path), "/spiffs/c%02d.bin", idx);
    FILE *f = fopen(path, "rb");
    if (!f) break;
    ChainHeader h;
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
    to_float_into(t_loc, loc);
    to_float_into(t_lms, lms);
    to_float_into(t_conf, conf_f);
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
  heap_caps_free(loc); heap_caps_free(lms); heap_caps_free(conf_f); heap_caps_free(dets); heap_caps_free(crop);
  printf("CHAIN_DONE,%d,%d\n", count, found);
  ESP_LOGI(TAG, "Chain xong. %d anh, %d tim thay mat; PSRAM trong %u KB", count, found, psram_kb());
}

extern "C" void app_main(void) {
  mem("boot");
  esp_vfs_spiffs_conf_t conf = {};
  conf.base_path = "/spiffs";
  conf.partition_label = "models";
  conf.max_files = 8;
  if (esp_vfs_spiffs_register(&conf) != ESP_OK) {
    ESP_LOGE(TAG, "SPIFFS mount failed: chua uploadfs?");
    return;
  }
  size_t total = 0, used = 0;
  esp_spiffs_info("models", &total, &used);
  ESP_LOGI(TAG, "SPIFFS: %u KB dung / %u KB", (unsigned)(used / 1024), (unsigned)(total / 1024));

  ESP_LOGI(TAG, "[EXP] truoc khi nap model: noi bo trong %u KB, khoi lien lon nhat %u KB", heap_kb(),
           (unsigned)(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) / 1024));
  // Thi nghiem max_internal_size da tat (xem KET_LUAN_SESSION_2026-11-29.md): cap >= 32 KB noi bo bi crash.
  // for (auto &e : g_models) if (strcmp(e.p, "pc")) exp_internal(e);
  // 1. Nạp lần lượt, ghi chênh lệch PSRAM sau mỗi model
  for (auto &e : g_models) {
    unsigned before = psram_kb();
    int64_t t0 = esp_timer_get_time();
    e.model = new dl::Model((std::string("/spiffs/") + e.p + "_model.espdl").c_str(), fbs::MODEL_LOCATION_IN_SDCARD);
    ESP_LOGI(TAG, "Load %-14s %lld ms, PSRAM dung them %u KB", e.name, (esp_timer_get_time() - t0) / 1000,
             before - psram_kb());
  }
  mem("sau khi nap ca 3");

  if (chain_data_present()) {  // có ảnh thật (cNN.bin): chạy chuỗi, bỏ qua phần golden
    run_chain(g_models[0].model, g_models[1].model);
    return;
  }

  // 2. Chạy từng model khi cả ba cùng nằm trong bộ nhớ
  const int N = 10;
  for (auto &e : g_models) {
    ESP_LOGI(TAG, "---- %s ----", e.name);
    auto inputs = e.model->get_inputs();
    auto outputs = e.model->get_outputs();
    std::vector<uint8_t> in;
    if (inputs.size() != 1 || !read_file(std::string("/spiffs/") + e.p + "_in.bin", in)) {
      ESP_LOGE(TAG, "khong doc duoc input");
      continue;
    }
    dl::TensorBase *it = inputs.begin()->second;
    if ((int)in.size() != it->get_size()) {
      ESP_LOGE(TAG, "input size %u != tensor %d", (unsigned)in.size(), it->get_size());
      continue;
    }
    // esp-dl có thể dùng lại vùng đệm đầu vào cho activation, nên nạp lại ảnh trước MỖI lần run.
    auto set_in = [&]() { memcpy(it->data, in.data(), in.size()); };
    ESP_LOGI(TAG, "input %s size=%d exp=%d", inputs.begin()->first.c_str(), it->get_size(), (int)it->exponent);

    for (int i = 0; i < 3; i++) { set_in(); e.model->run(); }
    int64_t acc = 0;
    for (int i = 0; i < N; i++) {
      set_in();
      int64_t ts = esp_timer_get_time();
      e.model->run();
      acc += esp_timer_get_time() - ts;
    }
    ESP_LOGI(TAG, "run(): %.1f ms trung binh (%d lan, khong tinh nap anh)", acc / 1000.0 / N, N);
    set_in();
    e.model->run();  // một lần run sạch để đối chiếu đầu ra
    mem("sau run");
    for (auto &kv : outputs) {
      ESP_LOGI(TAG, "output %s size=%d dtype=%s exp=%d", kv.first.c_str(), kv.second->get_size(),
               dl::dtype_to_string(kv.second->dtype), (int)kv.second->exponent);
      compare(e, kv.first, kv.second);
    }
    if (!strcmp(e.p, "mf")) {
      // Thu lam tron dau vao: in.bin dung q = v-127; bien the 128 la q = v-128 = (q-1) kep -128.
      dl::TensorBase *ot = outputs.begin()->second;
      std::vector<float> e127(ot->get_size());
      float sc = std::ldexp(1.0f, (int)ot->exponent);
      for (int i = 0; i < ot->get_size(); i++) e127[i] = ((const int8_t *)ot->data)[i] * sc;
      for (size_t i = 0; i < in.size(); i++) {
        int v = (int)(int8_t)in[i] - 1;
        ((int8_t *)it->data)[i] = v < -128 ? -128 : v;
      }
      e.model->run();
      compare(e, outputs.begin()->first, ot, "[off128]");
      double d = 0, a = 0, b = 0;
      for (int i = 0; i < ot->get_size(); i++) {
        double y = ((const int8_t *)ot->data)[i] * sc;
        d += e127[i] * y; a += e127[i] * e127[i]; b += y * y;
      }
      ESP_LOGI(TAG, "  embedding off127 vs off128 cosine=%.5f", d / (std::sqrt(a) * std::sqrt(b) + 1e-12));
    }
    if (!strcmp(e.p, "rf")) decode_rf(outputs);
    if (!strcmp(e.p, "pc")) decode_pico(outputs);
  }

  // 3. Chạy lại vòng 2 (xen kẽ ba model) để kiểm không rò bộ nhớ
  unsigned p0 = psram_kb();
  for (int round = 0; round < 3; round++)
    for (auto &e : g_models) e.model->run();
  ESP_LOGI(TAG, "Xen ke 3 vong x 3 model: PSRAM free %u -> %u KB", p0, psram_kb());
  for (auto &e : g_models) {
    if (!strcmp(e.p, "pc")) continue;
    ESP_LOGI(TAG, "==== PROFILE %s ====", e.name);
    auto inputs = e.model->get_inputs();
    std::vector<uint8_t> in;
    read_file(std::string("/spiffs/") + e.p + "_in.bin", in);
    memcpy(inputs.begin()->second->data, in.data(), in.size());
    e.model->profile_module(true);
  }
  ESP_LOGI(TAG, "Xong.");
}
