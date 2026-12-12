// Circuit test for the ESP-WROOM-32. No Wi-Fi, no voice: it only tries each part in turn.
// Arduino IDE board: "ESP32 Dev Module".  Serial Monitor: 115200.

const int GREEN = 32, RED = 33, RELAY = 26, SPEAKER = 25;

void blinkLed(int pin) {
  for (int i = 0; i < 3; i++) {
    digitalWrite(pin, HIGH);
    delay(400);
    digitalWrite(pin, LOW);
    delay(400);
  }
}

void playTone(int hz) {
  ledcWriteTone(SPEAKER, hz);
  delay(400);
  ledcWrite(SPEAKER, 0);
  delay(200);
}

void setup() {
  Serial.begin(115200);
  pinMode(GREEN, OUTPUT);
  pinMode(RED, OUTPUT);
  pinMode(RELAY, OUTPUT);
  digitalWrite(RELAY, HIGH);
  ledcAttach(SPEAKER, 1000, 10);
  delay(1000);
  Serial.println("\n=== CIRCUIT TEST STARTED ===");
}

void loop() {
  Serial.println("\n1. GREEN LED: should blink 3 times");
  blinkLed(GREEN);
  delay(1000);

  Serial.println("2. RED LED: should blink 3 times");
  blinkLed(RED);
  delay(1000);

  Serial.println("3. SPEAKER: should play 3 tones");
  playTone(500);
  playTone(1000);
  playTone(1500);
  delay(1000);

  Serial.println("4. RELAY pin LOW for 2 seconds: should click (motor spins)");
  digitalWrite(RELAY, LOW);
  delay(2000);
  Serial.println("   RELAY pin HIGH: should click again (motor stops)");
  digitalWrite(RELAY, HIGH);
  delay(2000);

  Serial.println("=== Finished. Repeating in 3 seconds ===");
  delay(3000);
}
