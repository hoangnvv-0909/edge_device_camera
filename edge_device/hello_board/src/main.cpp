// Task thử board ESP32-S3 N8R8: in thông tin chip, kiểm PSRAM, nháy LED, đo CPU.
// Chưa dùng model nào; mục đích là xác nhận cáp, cổng COM, flash, PSRAM, nạp được.
#include <Arduino.h>
#include <esp_heap_caps.h>

// LED RGB onboard của DevKitC-1: GPIO48 (bản v1.0) hoặc GPIO38 (bản v1.1).
// Nếu LED không sáng thì đổi số này.
#ifndef RGB_PIN
#define RGB_PIN 48
#endif

static void print_info() {
  Serial.println("\n===== ESP32-S3 board check =====");
  Serial.printf("Chip       : %s rev %d, %d core, %u MHz\n", ESP.getChipModel(),
                ESP.getChipRevision(), ESP.getChipCores(), ESP.getCpuFreqMHz());
  Serial.printf("Flash      : %u KB\n", ESP.getFlashChipSize() / 1024);
  Serial.printf("Heap free  : %u KB\n", ESP.getFreeHeap() / 1024);
  Serial.printf("PSRAM total: %u KB, free: %u KB\n", ESP.getPsramSize() / 1024,
                ESP.getFreePsram() / 1024);
  Serial.println(psramFound() ? "PSRAM OK (mong đợi ~8192 KB)"
                              : "PSRAM KHONG THAY: kiểm memory_type = qio_opi");
}

// Cấp phát 4 MB trong PSRAM, ghi rồi đọc lại để kiểm bộ nhớ.
static void psram_test() {
  const size_t n = 4 * 1024 * 1024;
  uint8_t *p = (uint8_t *)heap_caps_malloc(n, MALLOC_CAP_SPIRAM);
  if (!p) { Serial.println("PSRAM test: cấp phát 4 MB THAT BAI"); return; }
  uint32_t t0 = micros();
  for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(i * 31 + 7);
  size_t bad = 0;
  for (size_t i = 0; i < n; i++) bad += (p[i] != (uint8_t)(i * 31 + 7));
  uint32_t dt = micros() - t0;
  Serial.printf("PSRAM test : 4 MB ghi+đọc, %u loi, %u ms\n", (unsigned)bad, dt / 1000);
  heap_caps_free(p);
}

// Vòng nhân-cộng int8 (giống lõi conv) để có con số tốc độ CPU thô.
static void cpu_bench() {
  static int8_t a[1024], b[1024];
  for (int i = 0; i < 1024; i++) { a[i] = i * 3; b[i] = i * 5; }
  volatile int32_t acc = 0;
  const int reps = 20000;  // 20000 * 1024 = 20.48 M MAC
  uint32_t t0 = micros();
  for (int r = 0; r < reps; r++) {
    int32_t s = 0;
    for (int i = 0; i < 1024; i++) s += a[i] * b[i];
    acc += s;
  }
  uint32_t dt = micros() - t0;
  Serial.printf("CPU bench  : 20.48 M MAC int8 trong %u ms (%.1f MMAC/s, C thuần, không dùng SIMD)\n",
                dt / 1000, 20.48f / (dt / 1e6f));
}

void setup() {
  Serial.begin(115200);
  delay(1500);  // chờ monitor kết nối
  print_info();
  psram_test();
  cpu_bench();
  Serial.println("Xong. LED sẽ nháy xanh/đỏ mỗi giây, kèm bộ đếm.");
}

void loop() {
  static uint32_t n = 0;
  bool on = n & 1;
  neopixelWrite(RGB_PIN, on ? 0 : 20, on ? 20 : 0, 0);  // đỏ <-> xanh lá
  Serial.printf("tick %u  heap=%u KB  psram=%u KB\n", n++, ESP.getFreeHeap() / 1024,
                ESP.getFreePsram() / 1024);
  delay(1000);
}
