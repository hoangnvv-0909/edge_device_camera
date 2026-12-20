// camera_test: nhận diện mặt chạy trọn trên ESP32-S3 (hướng 2, chốt 19/12/2026).
//   camera RGB565 -> RGB888 -> letterbox 224 -> RetinaFace -> rf_decode -> landmark về khung camera
//   -> fa_align_112 -> MobileFaceNet -> embedding -> so với CSDL trên flash -> in kết quả.
// Đăng ký bằng nút BOOT: bấm nhanh = đăng ký người mới (5 mẫu); giữ >= 3 s = xóa toàn bộ CSDL.
// CSDL lưu ở /spiffs/facedb.bin (chỉ embedding, không lưu ảnh). Lưu ý: uploadfs sẽ xóa CSDL.
//
// Dòng log (đọc bằng pio device monitor):
//   CAM_OK,PID=0x3660,...           khởi tạo camera thành công
//   REC,<khung>,<id|unknown>,<cos>,<score mặt>,<bề rộng mặt px>,T,<grab>,<pre>,<rf>,<align>,<mf>,<tổng> ms
//   NOFACE,<khung>,<độ sáng TB>      (in mỗi 10 khung không thấy mặt)
//   ENROLL_SAMPLE,<i>/<n>,... ENROLL_DONE,<id>,<cos nhỏ nhất với mẫu TB>
//   MEM,<khung>,<SRAM trống KB>,<PSRAM trống KB>   (mỗi 50 khung)
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "cam_preproc.h"
#include "camera_pins.h"
#include "detect_decode.h"
#include "dl_model_base.hpp"
#include "driver/gpio.h"
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_spiffs.h"
#include "esp_timer.h"
#include "face_align.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "camera_test";

// ---- Tham số ----
#define FRAME_SIZE FRAMESIZE_QVGA  // 320x240; đổi sang FRAMESIZE_VGA nếu mặt quá nhỏ ở xa
#define RGB565_BIG_ENDIAN 1        // esp32-camera trả byte cao trước; nếu màu sai (da xanh) đổi 0
#define FB_COUNT 2                 // 2 bộ đệm + GRAB_LATEST cho khung mới nhất; crash thì đổi 1
#define MATCH_THR 0.34f            // ngưỡng cosine INT8 trên chip (pair_test: 0,33 đến 0,35)
#define DET_THR 0.5f
#define ENROLL_N 5                 // số mẫu mỗi lần đăng ký
#define ENROLL_MIN_SCORE 0.8f      // chỉ lấy mẫu khi mặt rõ
#define ENROLL_MIN_FACE_PX 40      // và đủ to (bề rộng box trong khung camera)
#define MAX_PEOPLE 64
#define EMB_DIM 128
#define DB_PATH "/spiffs/facedb.bin"

static unsigned psram_kb() { return heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024; }
static unsigned heap_kb() { return heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024; }

// ---- Nút BOOT: task riêng đọc mỗi 20 ms ----
enum { CMD_NONE = 0, CMD_ENROLL = 1, CMD_CLEAR = 2 };
static std::atomic<int> g_cmd{CMD_NONE};

static void button_task(void *) {
  gpio_config_t io = {};
  io.pin_bit_mask = 1ULL << BTN_GPIO;
  io.mode = GPIO_MODE_INPUT;
  io.pull_up_en = GPIO_PULLUP_ENABLE;
  gpio_config(&io);
  int64_t down = 0;
  for (;;) {
    int64_t now = esp_timer_get_time();
    int lv = gpio_get_level((gpio_num_t)BTN_GPIO);
    if (lv == 0 && down == 0) down = now;
    if (lv == 1 && down != 0) {
      int64_t dur = now - down;
      down = 0;
      if (dur >= 3000000) g_cmd = CMD_CLEAR;
      else if (dur >= 50000) g_cmd = CMD_ENROLL;
    }
    vTaskDelay(pdMS_TO_TICKS(20));
  }
}

// ---- CSDL khuôn mặt ----
struct Person {
  int32_t id;
  float emb[EMB_DIM];  // trung bình các mẫu đã chuẩn hóa L2, rồi chuẩn hóa lại
};
static std::vector<Person> g_db;

static void db_save() {
  FILE *f = fopen(DB_PATH, "wb");
  if (!f) { ESP_LOGE(TAG, "khong ghi duoc %s", DB_PATH); return; }
  uint32_t hdr[2] = {0x31424446u /* "FDB1" */, (uint32_t)g_db.size()};
  fwrite(hdr, sizeof(hdr), 1, f);
  if (!g_db.empty()) fwrite(g_db.data(), sizeof(Person), g_db.size(), f);
  fclose(f);
}

static void db_load() {
  g_db.clear();
  FILE *f = fopen(DB_PATH, "rb");
  if (!f) return;
  uint32_t hdr[2];
  if (fread(hdr, sizeof(hdr), 1, f) == 1 && hdr[0] == 0x31424446u && hdr[1] <= MAX_PEOPLE) {
    g_db.resize(hdr[1]);
    if (hdr[1] && fread(g_db.data(), sizeof(Person), hdr[1], f) != hdr[1]) g_db.clear();
  }
  fclose(f);
}

static void l2norm(float *v, int n) {
  double s = 0;
  for (int i = 0; i < n; i++) s += (double)v[i] * v[i];
  float k = s > 0 ? (float)(1.0 / std::sqrt(s)) : 0.f;
  for (int i = 0; i < n; i++) v[i] *= k;
}

static float dot(const float *a, const float *b, int n) {
  float s = 0;
  for (int i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

// ---- Camera ----
static bool camera_start() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = CAM_PIN_D0; c.pin_d1 = CAM_PIN_D1; c.pin_d2 = CAM_PIN_D2; c.pin_d3 = CAM_PIN_D3;
  c.pin_d4 = CAM_PIN_D4; c.pin_d5 = CAM_PIN_D5; c.pin_d6 = CAM_PIN_D6; c.pin_d7 = CAM_PIN_D7;
  c.pin_xclk = CAM_PIN_XCLK; c.pin_pclk = CAM_PIN_PCLK; c.pin_vsync = CAM_PIN_VSYNC; c.pin_href = CAM_PIN_HREF;
  c.pin_sccb_sda = CAM_PIN_SIOD; c.pin_sccb_scl = CAM_PIN_SIOC; c.sccb_i2c_port = 1;
  c.pin_pwdn = CAM_PIN_PWDN; c.pin_reset = CAM_PIN_RESET;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_RGB565;
  c.frame_size = FRAME_SIZE;
  c.jpeg_quality = 12;
  c.fb_count = FB_COUNT;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = FB_COUNT > 1 ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;
  esp_err_t e = esp_camera_init(&c);
  if (e != ESP_OK) {
    printf("CAM_FAIL,err=0x%x (kiem camera_pins.h va cap camera)\n", e);
    return false;
  }
  sensor_t *s = esp_camera_sensor_get();
  printf("CAM_OK,PID=0x%04x,MIDH=0x%02x,MIDL=0x%02x\n", s->id.PID, s->id.MIDH, s->id.MIDL);
  if (s->id.PID == OV3660_PID) {  // như ví dụ CameraWebServer của esp32-camera
    s->set_vflip(s, 1);
    s->set_brightness(s, 1);
    s->set_saturation(s, -2);
  }
  return true;
}

static dl::TensorBase *find_out(const std::map<std::string, dl::TensorBase *> &o, const char *name) {
  auto it = o.find(name);
  return it == o.end() ? nullptr : it->second;
}

static void to_float_into(dl::TensorBase *t, float *dst) {
  int n = t->get_size();
  if (t->dtype == dl::DATA_TYPE_FLOAT) {
    memcpy(dst, t->data, n * sizeof(float));
  } else {
    float s = std::ldexp(1.0f, (int)t->exponent);
    for (int i = 0; i < n; i++) dst[i] = ((const int8_t *)t->data)[i] * s;
  }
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
  ESP_LOGI(TAG, "Nap 2 model xong: SRAM trong %u KB, PSRAM trong %u KB", heap_kb(), psram_kb());

  dl::TensorBase *rf_in = rf->get_inputs().begin()->second;
  dl::TensorBase *mf_in = mf->get_inputs().begin()->second;
  auto rf_out = rf->get_outputs();
  dl::TensorBase *t_loc = find_out(rf_out, "output0"), *t_lms = find_out(rf_out, "592"), *t_conf = find_out(rf_out, "593");
  dl::TensorBase *t_emb = mf->get_outputs().begin()->second;
  if (!t_loc || !t_lms || !t_conf || rf_in->get_size() != NET_SIZE * NET_SIZE * 3 ||
      mf_in->get_size() != 112 * 112 * 3 || t_emb->get_size() != EMB_DIM) {
    ESP_LOGE(TAG, "giao dien tensor khong nhu mong doi");
    return;
  }

  db_load();
  printf("DB_LOADED,%d nguoi\n", (int)g_db.size());
  xTaskCreate(button_task, "btn", 2048, nullptr, 5, nullptr);
  if (!camera_start()) return;
  ESP_LOGI(TAG, "Sau camera: SRAM trong %u KB, PSRAM trong %u KB", heap_kb(), psram_kb());

  float *loc = (float *)heap_caps_malloc(RF_NUM_PRIORS * 4 * sizeof(float), MALLOC_CAP_SPIRAM);
  float *lms = (float *)heap_caps_malloc(RF_NUM_PRIORS * 10 * sizeof(float), MALLOC_CAP_SPIRAM);
  float *conf_f = (float *)heap_caps_malloc(RF_NUM_PRIORS * 2 * sizeof(float), MALLOC_CAP_SPIRAM);
  rf_det_t *dets = (rf_det_t *)heap_caps_malloc(750 * sizeof(rf_det_t), MALLOC_CAP_SPIRAM);
  uint8_t *crop = (uint8_t *)heap_caps_malloc(112 * 112 * 3, MALLOC_CAP_SPIRAM);
  uint8_t *rgb = nullptr;  // cấp theo kích thước khung đầu tiên
  size_t rgb_cap = 0;
  if (!loc || !lms || !conf_f || !dets || !crop) { ESP_LOGE(TAG, "het bo nho"); return; }

  float emb[EMB_DIM], acc[EMB_DIM], samples[ENROLL_N][EMB_DIM];
  int enroll_left = 0, noface = 0;
  printf("READY: bam BOOT de dang ky nguoi moi, giu BOOT >= 3 s de xoa CSDL\n");

  for (int frame = 0;; frame++) {
    int cmd = g_cmd.exchange(CMD_NONE);
    if (cmd == CMD_CLEAR) {
      g_db.clear();
      db_save();
      enroll_left = 0;
      printf("DB_CLEARED\n");
    } else if (cmd == CMD_ENROLL) {
      if (g_db.size() >= MAX_PEOPLE) printf("ENROLL_FAIL,CSDL day (%d)\n", MAX_PEOPLE);
      else { enroll_left = ENROLL_N; printf("ENROLL_START: nhin thang vao camera\n"); }
    }

    int64_t t0 = esp_timer_get_time();
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) { printf("GRAB_FAIL,%d\n", frame); vTaskDelay(pdMS_TO_TICKS(100)); continue; }
    int w = fb->width, h = fb->height;
    size_t need = (size_t)w * h * 3;
    if (fb->format != PIXFORMAT_RGB565 || fb->len != (size_t)w * h * 2) {
      printf("FRAME_BAD,fmt=%d,len=%u,%dx%d\n", fb->format, (unsigned)fb->len, w, h);
      esp_camera_fb_return(fb);
      continue;
    }
    if (need > rgb_cap) {
      heap_caps_free(rgb);
      rgb = (uint8_t *)heap_caps_malloc(need, MALLOC_CAP_SPIRAM);
      rgb_cap = rgb ? need : 0;
      if (!rgb) { ESP_LOGE(TAG, "het PSRAM cho khung"); esp_camera_fb_return(fb); return; }
      printf("FRAME,%dx%d,len=%u\n", w, h, (unsigned)fb->len);
    }
    int64_t t1 = esp_timer_get_time();
    cp_rgb565_to_rgb888(fb->buf, w, h, RGB565_BIG_ENDIAN, rgb);
    esp_camera_fb_return(fb);
    float s; int px, py;
    cp_letterbox_rf(rgb, w, h, NET_SIZE, (int8_t *)rf_in->data, &s, &px, &py);
    int64_t t2 = esp_timer_get_time();
    rf->run();
    to_float_into(t_loc, loc);
    to_float_into(t_lms, lms);
    to_float_into(t_conf, conf_f);
    int n = rf_decode(loc, conf_f, lms, DET_THR, 0.4f, dets, 750);
    int64_t t3 = esp_timer_get_time();

    if (n <= 0) {
      if (++noface % 10 == 1) {
        unsigned long sum = 0;
        for (size_t i = 0; i < need; i += 3 * 7) sum += rgb[i] + rgb[i + 1] + rgb[i + 2];
        printf("NOFACE,%d,sang=%lu\n", frame, sum / (3 * (need / 21 + 1)));
      }
    } else {
      noface = 0;
      const rf_det_t &d = dets[0];  // mặt điểm cao nhất
      float lm[10];
      for (int k = 0; k < 5; k++) {
        lm[2 * k] = (d.kps[2 * k] - px) / s;
        lm[2 * k + 1] = (d.kps[2 * k + 1] - py) / s;
      }
      int face_px = (int)((d.x2 - d.x1) / s);
      int ar = fa_align_112(rgb, w, h, w * 3, FA_RGB888, lm, crop);
      int64_t t4 = esp_timer_get_time();
      if (ar != 0) {
        printf("ALIGN_FAIL,%d\n", frame);
      } else {
        fa_quantize_mfn(crop, FA_MFN_OFFSET, (int8_t *)mf_in->data);
        mf->run();
        to_float_into(t_emb, emb);
        l2norm(emb, EMB_DIM);
        int64_t t5 = esp_timer_get_time();

        int best = -1;
        float best_cos = -2.f;
        for (size_t i = 0; i < g_db.size(); i++) {
          float c = dot(emb, g_db[i].emb, EMB_DIM);
          if (c > best_cos) { best_cos = c; best = (int)i; }
        }
        int64_t t6 = esp_timer_get_time();
        if (best >= 0 && best_cos >= MATCH_THR)
          printf("REC,%d,%d,%.3f,%.2f,%d", frame, (int)g_db[best].id, best_cos, d.score, face_px);
        else
          printf("REC,%d,unknown,%.3f,%.2f,%d", frame, best_cos, d.score, face_px);
        printf(",T,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f\n", (t1 - t0) / 1e3, (t2 - t1) / 1e3, (t3 - t2) / 1e3,
               (t4 - t3) / 1e3, (t5 - t4) / 1e3, (t6 - t0) / 1e3);

        if (enroll_left > 0) {
          if (n != 1 || d.score < ENROLL_MIN_SCORE || face_px < ENROLL_MIN_FACE_PX) {
            printf("ENROLL_SKIP,%d mat,score=%.2f,mat=%dpx (can 1 mat, score>=%.1f, >=%dpx)\n", n, d.score, face_px,
                   ENROLL_MIN_SCORE, ENROLL_MIN_FACE_PX);
          } else {
            int i = ENROLL_N - enroll_left;
            memcpy(samples[i], emb, sizeof(emb));
            printf("ENROLL_SAMPLE,%d/%d\n", i + 1, ENROLL_N);
            if (--enroll_left == 0) {
              memset(acc, 0, sizeof(acc));
              for (int k = 0; k < ENROLL_N; k++)
                for (int j = 0; j < EMB_DIM; j++) acc[j] += samples[k][j];
              l2norm(acc, EMB_DIM);
              float mn = 1.f;
              for (int k = 0; k < ENROLL_N; k++) mn = std::fmin(mn, dot(acc, samples[k], EMB_DIM));
              Person p;
              p.id = g_db.empty() ? 1 : g_db.back().id + 1;
              memcpy(p.emb, acc, sizeof(acc));
              g_db.push_back(p);
              db_save();
              printf("ENROLL_DONE,id=%d,cos_min=%.3f,tong=%d nguoi\n", (int)p.id, mn, (int)g_db.size());
            }
          }
        }
      }
    }
    if (frame % 50 == 0) printf("MEM,%d,%u,%u\n", frame, heap_kb(), psram_kb());
    vTaskDelay(1);  // nhường CPU cho task nút và watchdog
  }
}
