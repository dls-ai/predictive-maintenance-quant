// UC-061 motor lights: polls the light server and glows red (Critical), blue (Warning) or green (Normal).
// Board: ESP32 Dev Module (Arduino IDE, "esp32" board package). No extra libraries needed.
//
// Wiring (each LED: GPIO -> 220 ohm resistor -> LED long leg; short leg -> GND):
//   RED   -> GPIO 25     BLUE  -> GPIO 26     GREEN -> GPIO 27
// One common-cathode RGB LED works too (common leg to GND). Common-anode: set COMMON_ANODE true
// and put the common leg on 3V3.
#include <WiFi.h>
#include <HTTPClient.h>

#include "wifi_config.h"  // Wi-Fi name, password and server URL: copy wifi_config.example.h

const int PIN_RED = 25, PIN_BLUE = 26, PIN_GREEN = 27;
// Buzzer + leg -> GPIO 33, - leg -> GND. Beeps while the state is Warning (active buzzer: sounds on plain power).
const int PIN_BUZZER = 33;
const bool COMMON_ANODE = false;
const unsigned long POLL_MS = 300;

void show(bool r, bool b, bool g) {
  digitalWrite(PIN_RED, r != COMMON_ANODE);
  digitalWrite(PIN_BLUE, b != COMMON_ANODE);
  digitalWrite(PIN_GREEN, g != COMMON_ANODE);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_RED, OUTPUT);
  pinMode(PIN_BLUE, OUTPUT);
  pinMode(PIN_GREEN, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  show(true, true, true);  // lamp test: all three on for 1 s at power-up, plus a short beep
  digitalWrite(PIN_BUZZER, HIGH);
  delay(200);
  digitalWrite(PIN_BUZZER, LOW);
  delay(800);
  show(false, false, false);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
}

void loop() {
  static String last = "";
  static bool beep = false;
  if (WiFi.status() != WL_CONNECTED) {
    show(false, false, false);
    digitalWrite(PIN_BUZZER, LOW);
    Serial.println("Wi-Fi connecting...");
    delay(500);
    return;
  }
  HTTPClient http;
  http.setTimeout(1000);
  http.begin(SERVER);
  String c = http.GET() == 200 ? http.getString() : "off";  // server down -> lights off
  http.end();
  c.trim();
  show(c == "red", c == "blue", c == "green");
  beep = (c == "blue") ? !beep : false;  // Warning: on/off every poll
  digitalWrite(PIN_BUZZER, beep);
  if (c != last) {
    Serial.println("light: " + c);
    last = c;
  }
  delay(POLL_MS);
}
