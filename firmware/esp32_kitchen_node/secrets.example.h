// Copy this file to secrets.h and fill it in. secrets.h is never committed.
#pragma once

#define WIFI_SSID     "your-2.4GHz-network"  // the ESP32 cannot use 5 GHz
#define WIFI_PASSWORD "change_me"
#define MQTT_HOST     "192.168.1.10"         // IP of the computer running Docker
#define MQTT_PORT     1883
#define MQTT_USER     "kitchenguard"         // same as in .env
#define MQTT_PASSWORD "change_me"
