// ESP32-S3-EYE live keyword spotting: built-in microphone -> log-mel -> int8 BC-ResNet-2
// -> detected word on the USB serial monitor and, over ESP-NOW, to demo/wroom_outputs.
// Say one of: down go left no off on right stop up yes.
//
//   idf.py -B build_s3_live -DKWS_APP=live -DIDF_TARGET=esp32s3 -DSDKCONFIG=sdkconfig.s3_live
//     "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults.esp32s3;sdkconfig.defaults.live" build
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "dl_model_base.hpp"
#include "driver/gpio.h"
#include "driver/i2s_std.h"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "frontend.h"
#include "nvs_flash.h"

// ---- settings you may want to change ----
static const float THRESHOLD = 0.70f;     // raise if it fires by mistake, lower if it misses words
static const float RELEASE = 0.40f;       // re-arm once the word's score drops below this
static const int MUTE_MS = 700;           // minimum time between two detections
static const float TARGET_RMS = 0.0641f;  // loudness of the training clips (rig/listen.py)
static const float MAX_GAIN = 60.0f;      // most the quiet microphone signal is amplified
static const float MIN_CONTRAST_DB = 8;   // loudest vs quietest 20 ms; below this nobody spoke
static const int RADIO_CHANNEL = 1;       // must match wroom_outputs.ino

// ESP32-S3-EYE wiring (inside the board)
#define MIC_BCLK GPIO_NUM_41
#define MIC_WS GPIO_NUM_42
#define MIC_DIN GPIO_NUM_2
#define LED GPIO_NUM_3

#define CLASSES 12
#define FEAT (frontend::MELS * frontend::FRAMES)
static const char *LABELS[CLASSES] = {"silence", "unknown", "down", "go", "left", "no",
                                      "off", "on", "right", "stop", "up", "yes"};
static const char *TAG = "live";
extern const uint8_t model_espdl[] asm("_binary_model_espdl_start");

struct __attribute__((packed)) Packet {  // same struct in wroom_outputs.ino
    char magic[4];
    uint32_t seq;
    uint8_t cls;
    uint8_t percent;
};
static const uint8_t EVERYONE[6] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff};

// ---- microphone: a task fills a 2 s ring; the main loop copies out the newest second ----
static const int RING = 2 * frontend::SR;
static float *s_ring;
static std::atomic<uint32_t> s_written{0};
static i2s_chan_handle_t s_rx;

static void mic_task(void *)
{
    static int32_t buf[2 * 256];
    float level[2] = {0, 0};
    int ch = 0;
    uint32_t w = 0;
    for (;;) {
        size_t got = 0;
        if (i2s_channel_read(s_rx, buf, sizeof(buf), &got, portMAX_DELAY) != ESP_OK) continue;
        int n = got / 8;
        if (n == 0) continue;
        // The microphone drives one stereo slot and the other stays constant: follow the live one.
        for (int c = 0; c < 2; c++) {
            float d = 0;
            for (int i = 1; i < n; i++) d += fabsf((float)buf[2 * i + c] - (float)buf[2 * (i - 1) + c]);
            level[c] = 0.95f * level[c] + 0.05f * d;
        }
        if (level[1 - ch] > 4 * level[ch]) ch = 1 - ch;
        for (int i = 0; i < n; i++) s_ring[(w + i) % RING] = buf[2 * i + ch] / 2147483648.0f;
        w += n;
        s_written.store(w);
    }
}

static void mic_start()
{
    s_ring = (float *)heap_caps_calloc(RING, sizeof(float), MALLOC_CAP_SPIRAM);
    assert(s_ring);
    i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    ESP_ERROR_CHECK(i2s_new_channel(&cc, NULL, &s_rx));
    i2s_std_config_t sc = {};
    sc.clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(frontend::SR);
    sc.slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO);
    sc.gpio_cfg.mclk = I2S_GPIO_UNUSED;
    sc.gpio_cfg.bclk = MIC_BCLK;
    sc.gpio_cfg.ws = MIC_WS;
    sc.gpio_cfg.dout = I2S_GPIO_UNUSED;
    sc.gpio_cfg.din = MIC_DIN;
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(s_rx, &sc));
    ESP_ERROR_CHECK(i2s_channel_enable(s_rx));
    xTaskCreatePinnedToCore(mic_task, "mic", 4096, NULL, 15, NULL, 0);
}

// ---- wireless link ----
static void radio_start()
{
    esp_err_t e = nvs_flash_init();
    if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        e = nvs_flash_init();
    }
    ESP_ERROR_CHECK(e);
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t wc = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&wc));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_channel(RADIO_CHANNEL, WIFI_SECOND_CHAN_NONE));
    ESP_ERROR_CHECK(esp_now_init());
    esp_now_peer_info_t peer = {};
    memcpy(peer.peer_addr, EVERYONE, 6);
    peer.channel = RADIO_CHANNEL;
    peer.ifidx = WIFI_IF_STA;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
}

static void radio_send(int cls, float p)
{
    static uint32_t seq = esp_random();  // random start, so a restart is not taken for a repeat
    Packet k = {{'K', 'W', 'S', '1'}, ++seq, (uint8_t)cls, (uint8_t)(p * 100)};
    for (int i = 0; i < 3; i++) {  // broadcast has no acknowledgement; the receiver drops repeats
        esp_now_send(EVERYONE, (const uint8_t *)&k, sizeof(k));
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

static dl::Model *load_model(int internal)
{
    return new dl::Model((const char *)model_espdl, fbs::MODEL_LOCATION_IN_FLASH_RODATA, internal,
                         dl::MEMORY_MANAGER_GREEDY, nullptr, false);
}

extern "C" void app_main(void)
{
    // Model first, while internal RAM is whole; Wi-Fi afterwards takes what is left. If the
    // fast internal arena does not fit, fall back to PSRAM (slower, same answers).
    dl::Model *model = load_model(100 * 1024);
    dl::TensorBase *in = model->get_inputs().begin()->second, *out = model->get_outputs().begin()->second;
    if (!in->data || !out->data) {
        ESP_LOGW(TAG, "internal RAM too small for the model, using PSRAM (slower)");
        delete model;
        model = load_model(0);
        in = model->get_inputs().begin()->second;
        out = model->get_outputs().begin()->second;
    }
    if (!in->data || !out->data || in->get_size() != FEAT || out->get_size() != CLASSES) {
        ESP_LOGE(TAG, "model did not load; stopping");
        return;
    }
    const float in_scale = DL_RESCALE(in->get_exponent()), out_scale = DL_SCALE(out->get_exponent());

    float *x = (float *)heap_caps_malloc(frontend::SR * sizeof(float), MALLOC_CAP_SPIRAM);
    float *feat = (float *)heap_caps_malloc(FEAT * sizeof(float), MALLOC_CAP_SPIRAM);
    assert(x && feat);
    frontend::init();
    gpio_set_direction(LED, GPIO_MODE_OUTPUT);
    radio_start();
    mic_start();
    ESP_LOGI(TAG, "ready, free internal RAM %u B. Say: down go left no off on right stop up yes",
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));

    float prev[CLASSES] = {};
    int fired = -1, ticks = 0;
    int64_t mute_until = 0;
    while (s_written.load() < (uint32_t)frontend::SR) vTaskDelay(pdMS_TO_TICKS(50));

    for (;;) {
        int64_t t0 = esp_timer_get_time();
        uint32_t end = s_written.load();
        float mean = 0;
        for (int i = 0; i < frontend::SR; i++) mean += x[i] = s_ring[(end - frontend::SR + i) % RING];
        mean /= frontend::SR;

        // loudness of the second, and of each 20 ms piece of it
        float sum = 0, lo = 1e9f, hi = 0;
        for (int f = 0; f < 50; f++) {
            float e = 0;
            for (int i = 0; i < 320; i++) {
                float v = x[f * 320 + i] -= mean;
                e += v * v;
            }
            sum += e;
            if (e < lo) lo = e;
            if (e > hi) hi = e;
        }
        const float rms = sqrtf(sum / frontend::SR), contrast = 10 * log10f((hi + 1e-9f) / (lo + 1e-9f));
        float gain = TARGET_RMS / (rms + 1e-9f);
        if (gain > MAX_GAIN) gain = MAX_GAIN;
        for (int i = 0; i < frontend::SR; i++) x[i] *= gain;

        frontend::compute(x, feat);
        int8_t *dst = (int8_t *)in->data;
        for (int i = 0; i < FEAT; i++) dst[i] = dl::quantize<int8_t>(feat[i], in_scale);
        int64_t t1 = esp_timer_get_time();
        model->run();
        int64_t t2 = esp_timer_get_time();

        // softmax, then average with the previous window
        const int8_t *q = (const int8_t *)out->data;
        float p[CLASSES], z = 0, sm[CLASSES];
        int best = 0;
        for (int c = 1; c < CLASSES; c++)
            if (q[c] > q[best]) best = c;
        for (int c = 0; c < CLASSES; c++) z += p[c] = expf((q[c] - q[best]) * out_scale);
        for (int c = 0; c < CLASSES; c++) {
            p[c] /= z;
            sm[c] = 0.5f * (p[c] + prev[c]);
            prev[c] = p[c];
        }
        int k = 0;
        for (int c = 1; c < CLASSES; c++)
            if (sm[c] > sm[k]) k = c;

        if (fired >= 0 && sm[fired] < RELEASE && t2 >= mute_until) fired = -1;
        if (fired < 0 && k >= 2 && sm[k] >= THRESHOLD && contrast >= MIN_CONTRAST_DB && t2 >= mute_until) {
            fired = k;
            mute_until = t2 + MUTE_MS * 1000LL;
            printf(">>> %s  (%d%%)\n", LABELS[k], (int)(sm[k] * 100));
            radio_send(k, sm[k]);
        }
        gpio_set_level(LED, t2 < mute_until);
        if (++ticks % 4 == 0)
            printf("mic %6.1f dBFS  contrast %4.1f dB  hears: %-8s %3d%%  [audio %d ms, model %d ms]\n",
                   20 * log10f(rms + 1e-9f), contrast, LABELS[k], (int)(sm[k] * 100),
                   (int)((t1 - t0) / 1000), (int)((t2 - t1) / 1000));
        vTaskDelay(1);
    }
}
