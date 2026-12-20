// KitchenGuard kitchen node (ESP32)
//   Sends:    fridge temperature, sensor faults, online/offline status
//   Receives: entrance light (ok / missing / off) and ventilation fan (on / off)
//
// Libraries: PubSubClient 2.8.0, OneWire 2.3.8, DallasTemperature 4.1.0

#include <DallasTemperature.h>
#include <OneWire.h>
#include <PubSubClient.h>
#include <WiFi.h>
#include <sys/time.h>

#include "config.h"
#include "secrets.h"

const char* TOPIC_STATUS = "kitchenguard/" SITE "/" DEVICE "/status";
const char* TOPIC_EVENTS = "kitchenguard/" SITE "/" DEVICE "/events";
const char* TOPIC_APPLIED = "kitchenguard/" SITE "/" DEVICE "/applied";
const char* TOPIC_TELEMETRY = "kitchenguard/" SITE "/fridge/telemetry";
const char* TOPIC_LIGHT = "kitchenguard/" SITE "/actuators/entrance_light";
const char* TOPIC_FAN = "kitchenguard/" SITE "/actuators/vent_fan";

WiFiClient network;
PubSubClient mqtt(network);
OneWire oneWire(PIN_TEMPERATURE);
DallasTemperature probe(&oneWire);

enum Light { LIGHT_OFF, LIGHT_OK, LIGHT_MISSING };
Light light = LIGHT_OFF;

bool reading = false;        // a temperature conversion is running
bool faultReported = false;  // report each fault once, not every 10 seconds
unsigned long readingStarted = 0;
unsigned long lastTelemetry = 0;
unsigned long lastMqttAttempt = 0;

// ---------- Helpers ----------

// Current UTC time as a JSON field, or nothing before the clock is set over the
// internet. Without it, the ingest service uses the time of arrival.
String timeField() {
  timeval now;
  gettimeofday(&now, nullptr);
  if (now.tv_sec < 1700000000) return "";
  tm utc;
  gmtime_r(&now.tv_sec, &utc);
  char text[48];
  size_t length = strftime(text, sizeof(text), "\"ts\":\"%Y-%m-%dT%H:%M:%S", &utc);
  snprintf(text + length, sizeof(text) - length, ".%03ldZ\",", now.tv_usec / 1000);
  return text;
}

// A random ID, so the database can spot an event that arrives twice.
String randomUuid() {
  uint8_t b[16];
  esp_fill_random(b, sizeof(b));
  b[6] = (b[6] & 0x0F) | 0x40;
  b[8] = (b[8] & 0x3F) | 0x80;
  char text[37];
  snprintf(text, sizeof(text),
           "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", b[0], b[1],
           b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
  return text;
}

bool publishJson(const char* topic, const String& fields) {
  String message = "{" + timeField() + "\"site\":\"" SITE "\",\"device\":\"" DEVICE "\"," + fields + "}";
  Serial.printf("%s %s\n", topic, message.c_str());
  return mqtt.publish(topic, message.c_str());
}

// ---------- Light and fan ----------

void updateLight() {
  bool on = light == LIGHT_OK || (light == LIGHT_MISSING && (millis() / BLINK_MS) % 2 == 0);
  digitalWrite(PIN_ENTRANCE_LIGHT, on ? HIGH : LOW);
}

// Nobody is in control without MQTT, so switch everything off.
void failSafe() {
  light = LIGHT_OFF;
  updateLight();
  digitalWrite(PIN_VENT_FAN, LOW);
}

void onMessage(char* topicBuffer, byte* payload, unsigned int length) {
  // Copy first: publishing reuses the buffer that holds the topic and payload.
  String topic(topicBuffer);
  String state;
  for (unsigned int i = 0; i < length; i++) state += (char)payload[i];

  String actuator;
  if (topic == TOPIC_LIGHT && (state == "ok" || state == "missing" || state == "off")) {
    light = state == "ok" ? LIGHT_OK : state == "missing" ? LIGHT_MISSING : LIGHT_OFF;
    updateLight();
    actuator = "entrance_light";
  } else if (topic == TOPIC_FAN && (state == "on" || state == "off")) {
    digitalWrite(PIN_VENT_FAN, state == "on" ? HIGH : LOW);
    actuator = "vent_fan";
  } else {
    Serial.printf("Ignored: %s %s\n", topic.c_str(), state.c_str());
    return;
  }
  // Report what we switched and when, to measure the delay from camera to light.
  publishJson(TOPIC_APPLIED, "\"actuator\":\"" + actuator + "\",\"state\":\"" + state + "\"");
}

// ---------- Connection ----------

void keepConnected() {
  if (WiFi.status() == WL_CONNECTED && mqtt.loop()) return;

  failSafe();
  if (WiFi.status() != WL_CONNECTED) return;  // Wi-Fi reconnects by itself
  if (lastMqttAttempt != 0 && millis() - lastMqttAttempt < MQTT_RETRY_MS) return;
  lastMqttAttempt = millis();

  Serial.printf("Wi-Fi %s, connecting to MQTT at %s... ", WiFi.localIP().toString().c_str(), MQTT_HOST);
  // Last Will: if we vanish, the broker publishes "offline" for us.
  if (mqtt.connect(DEVICE, MQTT_USER, MQTT_PASSWORD, TOPIC_STATUS, 1, true, "offline")) {
    Serial.println("connected");
    mqtt.publish(TOPIC_STATUS, "online", true);
    mqtt.subscribe(TOPIC_LIGHT, 1);  // the broker now sends the last known states again
    mqtt.subscribe(TOPIC_FAN, 1);
  } else {
    Serial.printf("failed, code %d\n", mqtt.state());
  }
}

// ---------- Temperature ----------

void reportTemperature(float celsius) {
  const char* fault = nullptr;
  if (celsius == DEVICE_DISCONNECTED_C) fault = "disconnected";
  else if (celsius == 85.0f) fault = "power_on_value";  // what it says before its first reading

  if (fault == nullptr) {
    faultReported = false;
    publishJson(TOPIC_TELEMETRY, "\"temp_c\":" + String(celsius, 2) + ",\"rssi\":" + WiFi.RSSI() +
                                     ",\"uptime_s\":" + (uint32_t)(esp_timer_get_time() / 1000000));
  } else if (!faultReported) {
    faultReported = publishJson(TOPIC_EVENTS, "\"type\":\"sensor_fault\",\"event_id\":\"" + randomUuid() +
                                                  "\",\"reason\":\"" + fault + "\"");
  }
}

// Start a reading, carry on with other work, and collect the result later.
void updateTemperature() {
  if (!reading && (lastTelemetry == 0 || millis() - lastTelemetry >= TELEMETRY_EVERY_MS)) {
    lastTelemetry = millis();
    probe.begin();  // finds the probe again if it was unplugged
    probe.setWaitForConversion(false);
    probe.requestTemperatures();
    readingStarted = millis();
    reading = true;
  }
  if (reading && millis() - readingStarted >= CONVERSION_MS) {
    reading = false;
    if (mqtt.connected()) reportTemperature(probe.getTempCByIndex(0));
  }
}

// ---------- Arduino ----------

void setup() {
  pinMode(PIN_VENT_FAN, OUTPUT);
  pinMode(PIN_ENTRANCE_LIGHT, OUTPUT);
  failSafe();
  Serial.begin(115200);
  Serial.println("\nKitchenGuard kitchen node");

  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  configTime(0, 0, "pool.ntp.org");  // UTC

  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setCallback(onMessage);
  mqtt.setBufferSize(512);
  mqtt.setKeepAlive(MQTT_KEEPALIVE_S);
  mqtt.setSocketTimeout(3);
}

void loop() {
  keepConnected();
  updateLight();
  updateTemperature();
}
