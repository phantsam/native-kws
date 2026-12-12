// ESP-WROOM-32 "hands": receives the word heard by the ESP32-S3-EYE over ESP-NOW and drives
// the relay, two LEDs and a speaker (GPIO 25 -> 330 ohm -> speaker -> GND, no amplifier).
//
// TEST WITHOUT THE S3: open Serial Monitor at 115200 and type a word (on, off, up, ...),
// or "test" to try every part in turn.
//
// Arduino IDE: board "ESP32 Dev Module".
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>

const int GREEN = 32, RED = 33, RELAY = 26, SPEAKER = 25;
const bool RELAY_ON_LEVEL = LOW;  // if the relay works backwards, change LOW to HIGH
const int RADIO_CHANNEL = 1;      // must match app_live.cpp

const char *LABELS[12] = {"silence", "unknown", "down", "go", "left", "no",
                          "off", "on", "right", "stop", "up", "yes"};
enum { DOWN = 2, GO, LEFT, NO, OFF, ON, RIGHT, STOP, UP, YES };

struct __attribute__((packed)) Packet {  // same struct in app_live.cpp
  char magic[4];
  uint32_t seq;
  uint8_t cls;
  uint8_t percent;
};

QueueHandle_t inbox;
bool green = false, red = false;

void lights() {
  digitalWrite(GREEN, green);
  digitalWrite(RED, red);
}

void relay(bool on) {
  digitalWrite(RELAY, on ? RELAY_ON_LEVEL : !RELAY_ON_LEVEL);
}

void beep(int hz, int ms) {
  ledcWriteTone(SPEAKER, hz);
  delay(ms);
  ledcWrite(SPEAKER, 0);  // pin low: no current through the speaker between beeps
}

void blink(bool g, bool r, int times) {
  for (int i = 0; i < times; i++) {
    digitalWrite(GREEN, g);
    digitalWrite(RED, r);
    delay(150);
    digitalWrite(GREEN, LOW);
    digitalWrite(RED, LOW);
    delay(150);
  }
  lights();
}

void act(int word) {
  switch (word) {
    case ON:    relay(true);  green = true;  red = false; lights(); beep(1200, 150); break;
    case OFF:   relay(false); green = false; red = true;  lights(); beep(500, 150); break;
    case STOP:  relay(false); green = red = false;        lights(); beep(300, 400); break;
    case GO:    beep(1000, 100); blink(true, true, 3); break;
    case YES:   beep(1200, 80); beep(1600, 120); blink(true, false, 2); break;
    case NO:    beep(600, 80);  beep(400, 120);  blink(false, true, 2); break;
    case LEFT:  green = !green; lights(); beep(800, 100); break;
    case RIGHT: red = !red;     lights(); beep(900, 100); break;
    case UP:    beep(800, 100);  beep(1200, 100); beep(1800, 150); break;
    case DOWN:  beep(1800, 100); beep(1200, 100); beep(800, 150); break;
  }
}

void selfTest() {
  Serial.println("green LED"); blink(true, false, 3);
  Serial.println("red LED");   blink(false, true, 3);
  Serial.println("speaker");   beep(500, 300); beep(1000, 300); beep(1500, 300);
  Serial.println("relay (listen for clicks)");
  for (int i = 0; i < 3; i++) { relay(true); delay(500); relay(false); delay(500); }
  Serial.println("test finished");
}

void onReceive(const esp_now_recv_info_t *, const uint8_t *data, int len) {
  Packet p;
  if (len != sizeof(p)) return;
  memcpy(&p, data, sizeof(p));
  if (memcmp(p.magic, "KWS1", 4) == 0 && p.cls >= DOWN && p.cls <= YES) xQueueSend(inbox, &p, 0);
}

void setup() {
  gpio_set_level((gpio_num_t)RELAY, !RELAY_ON_LEVEL);  // keep the relay off while the pin becomes an output
  pinMode(RELAY, OUTPUT);
  relay(false);
  pinMode(GREEN, OUTPUT);
  pinMode(RED, OUTPUT);
  ledcAttach(SPEAKER, 1000, 10);

  Serial.begin(115200);
  inbox = xQueueCreate(16, sizeof(Packet));
  WiFi.mode(WIFI_STA);
  esp_wifi_set_channel(RADIO_CHANNEL, WIFI_SECOND_CHAN_NONE);
  if (esp_now_init() != ESP_OK) {
    Serial.println("ESP-NOW failed to start; restarting");
    delay(1000);
    ESP.restart();
  }
  esp_now_register_recv_cb(onReceive);
  blink(true, true, 2);
  beep(1000, 150);
  Serial.println("\nREADY. Waiting for words from the S3. Type a word, or 'test'.");
}

void loop() {
  static uint32_t lastSeq = 0;
  Packet p;
  if (xQueueReceive(inbox, &p, pdMS_TO_TICKS(20)) && p.seq != lastSeq) {  // each word is sent 3 times
    lastSeq = p.seq;
    Serial.printf("heard: %s (%d%%)\n", LABELS[p.cls], p.percent);
    act(p.cls);
  }
  if (Serial.available()) {
    Serial.setTimeout(50);
    String s = Serial.readStringUntil('\n');
    s.trim();
    s.toLowerCase();
    if (s == "test") selfTest();
    for (int i = DOWN; i <= YES; i++)
      if (s == LABELS[i]) {
        Serial.printf("typed: %s\n", LABELS[i]);
        act(i);
      }
  }
}
