// Settings for the kitchen node. Passwords and addresses are in secrets.h.
#pragma once

#define SITE   "demo-kitchen"  // must match "site" in config/kitchenguard.yaml
#define DEVICE "kitchen_node"

// Pins
const int PIN_TEMPERATURE = 4;     // DS18B20 data
const int PIN_ENTRANCE_LIGHT = 2;  // onboard LED. Connect nothing else here: boot pin
const int PIN_VENT_FAN = 25;       // IRF520 module, SIG

// Timing in milliseconds
const unsigned long TELEMETRY_EVERY_MS = 10000;
const unsigned long CONVERSION_MS = 800;  // the DS18B20 needs up to 750 ms per reading
const unsigned long BLINK_MS = 125;       // on 125 ms, off 125 ms = 4 blinks per second
const unsigned long MQTT_RETRY_MS = 5000;
const int MQTT_KEEPALIVE_S = 10;          // the broker reports us offline after about 15 s
