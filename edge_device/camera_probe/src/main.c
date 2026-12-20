// Do tim bang chan va cam bien camera. Voi moi bang chan:
//   1. Bat XCLK 20 MHz, quet I2C 0x08..0x77 tren cap SDA/SCL cua bang do (OV3660/OV5640 o 0x3C, OV2640 o 0x30).
//   2. esp_camera_init: doc PID cam bien qua SCCB, chup thu mot khung QVGA RGB565.
// Chi doc, khong ghi gi len flash. Dong ket qua: SCAN,... va PROBE,...
#include <stdio.h>
#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "driver/ledc.h"
#include "esp_camera.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

typedef struct { const char *name; int xclk, sda, scl, d0, d1, d2, d3, d4, d5, d6, d7, vsync, href, pclk, pwdn, reset; } pinmap_t;

static const pinmap_t MAPS[] = {
  // Freenove ESP32-S3-WROOM CAM, ESP32-S3-EYE, nhieu board "ESP32-S3-CAM" N16R8 pho thong
  {"freenove_eye_generic", 15, 4, 5, 11, 9, 8, 10, 12, 18, 17, 16, 6, 7, 13, -1, -1},
  // XIAO ESP32S3 Sense
  {"xiao_s3_sense", 10, 40, 39, 15, 17, 18, 16, 14, 12, 11, 48, 38, 47, 13, -1, -1},
  // DFRobot FireBeetle 2 ESP32-S3
  {"firebeetle2_s3", 45, 1, 2, 39, 40, 41, 4, 7, 8, 46, 48, 6, 42, 5, -1, -1},
  // LILYGO T-Camera S3
  {"lilygo_tcamera_s3", 38, 5, 4, 14, 47, 48, 21, 13, 11, 10, 9, 8, 18, 12, -1, 39},
};

// Bat XCLK bang LEDC (cam bien can xung clock moi tra loi I2C), quet dia chi, roi tat.
static void i2c_scan(const pinmap_t *m) {
  ledc_timer_config_t t = {.speed_mode = LEDC_LOW_SPEED_MODE, .duty_resolution = LEDC_TIMER_1_BIT,
                           .timer_num = LEDC_TIMER_1, .freq_hz = 20000000, .clk_cfg = LEDC_AUTO_CLK};
  ledc_channel_config_t ch = {.gpio_num = m->xclk, .speed_mode = LEDC_LOW_SPEED_MODE, .channel = LEDC_CHANNEL_1,
                              .timer_sel = LEDC_TIMER_1, .duty = 1, .hpoint = 0};
  bool clk = ledc_timer_config(&t) == ESP_OK && ledc_channel_config(&ch) == ESP_OK;
  if (m->reset >= 0) { gpio_set_direction(m->reset, GPIO_MODE_OUTPUT); gpio_set_level(m->reset, 1); }
  if (m->pwdn >= 0) { gpio_set_direction(m->pwdn, GPIO_MODE_OUTPUT); gpio_set_level(m->pwdn, 0); }
  vTaskDelay(pdMS_TO_TICKS(50));

  i2c_master_bus_config_t bc = {.i2c_port = I2C_NUM_0, .sda_io_num = m->sda, .scl_io_num = m->scl,
                                .clk_source = I2C_CLK_SRC_DEFAULT, .glitch_ignore_cnt = 7,
                                .flags.enable_internal_pullup = true};
  i2c_master_bus_handle_t bus;
  printf("SCAN,%s,xclk=%s,sda=%d,scl=%d,found:", m->name, clk ? "on" : "FAIL", m->sda, m->scl);
  if (i2c_new_master_bus(&bc, &bus) == ESP_OK) {
    int n = 0;
    for (int a = 0x08; a <= 0x77; a++)
      if (i2c_master_probe(bus, a, 20) == ESP_OK) { printf(" 0x%02x", a); n++; }
    printf(n ? "\n" : " none\n");
    i2c_del_master_bus(bus);
  } else {
    printf(" bus_fail\n");
  }
  ledc_stop(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_1, 0);
  gpio_reset_pin(m->xclk);
}

void app_main(void) {
  vTaskDelay(pdMS_TO_TICKS(1500));
  printf("PROBE_START\n");
  int n = (int)(sizeof(MAPS) / sizeof(MAPS[0]));
  for (int i = 0; i < n; i++) i2c_scan(&MAPS[i]);
  for (int i = 0; i < n; i++) {
    const pinmap_t *m = &MAPS[i];
    camera_config_t c = {0};
    c.ledc_channel = LEDC_CHANNEL_0; c.ledc_timer = LEDC_TIMER_0;
    c.pin_d0 = m->d0; c.pin_d1 = m->d1; c.pin_d2 = m->d2; c.pin_d3 = m->d3;
    c.pin_d4 = m->d4; c.pin_d5 = m->d5; c.pin_d6 = m->d6; c.pin_d7 = m->d7;
    c.pin_xclk = m->xclk; c.pin_pclk = m->pclk; c.pin_vsync = m->vsync; c.pin_href = m->href;
    c.pin_sccb_sda = m->sda; c.pin_sccb_scl = m->scl; c.sccb_i2c_port = 1;
    c.pin_pwdn = m->pwdn; c.pin_reset = m->reset;
    c.xclk_freq_hz = 20000000; c.pixel_format = PIXFORMAT_RGB565; c.frame_size = FRAMESIZE_QVGA;
    c.jpeg_quality = 12; c.fb_count = 1; c.fb_location = CAMERA_FB_IN_PSRAM; c.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    esp_err_t e = esp_camera_init(&c);
    if (e == ESP_OK) {
      sensor_t *s = esp_camera_sensor_get();
      printf("PROBE,%s,OK,PID=0x%04x,MIDH=0x%02x,MIDL=0x%02x\n", m->name, s->id.PID, s->id.MIDH, s->id.MIDL);
      camera_fb_t *fb = esp_camera_fb_get();
      if (fb) { printf("PROBE,%s,FRAME,%dx%d,len=%u,fmt=%d\n", m->name, fb->width, fb->height, (unsigned)fb->len, fb->format); esp_camera_fb_return(fb); }
      else printf("PROBE,%s,FRAME,FAIL\n", m->name);
      esp_camera_deinit();
      break;
    }
    printf("PROBE,%s,FAIL,err=0x%x\n", m->name, e);
    esp_camera_deinit();
    vTaskDelay(pdMS_TO_TICKS(300));
  }
  printf("PROBE_DONE\n");
  while (1) vTaskDelay(pdMS_TO_TICKS(1000));
}
