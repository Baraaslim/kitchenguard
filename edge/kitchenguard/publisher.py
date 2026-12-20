"""Publish events and metrics over MQTT."""

import json

import paho.mqtt.client as mqtt
from dotenv import dotenv_values

from .config import PROJECT_ROOT


class Publisher:
    """Sends JSON messages in the background, so a slow network never slows the video.

    If the broker is down the video keeps running. Events wait in memory and are
    sent after reconnecting; metrics are dropped, because a new one comes every second.
    """

    def __init__(self, settings, site, camera):
        self.topic = f"kitchenguard/{site}/{camera}"
        secrets = dotenv_values(PROJECT_ROOT / ".env")
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.username_pw_set(secrets.get("MQTT_USER"), secrets.get("MQTT_PASSWORD"))
        self.client.on_connect = self._on_connect
        self.client.on_connect_fail = self._on_connect_fail
        self.client.connect_async(settings["host"], settings["port"])
        self.client.loop_start()
        self._last_event = None

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        print(f"MQTT connection: {reason_code}")

    def _on_connect_fail(self, client, userdata):
        print("MQTT broker not reachable, retrying. Is Docker running?")

    def publish_event(self, event):
        # QoS 1: the broker must confirm it, otherwise it is sent again.
        self._last_event = self.client.publish(f"{self.topic}/events", json.dumps(event), qos=1)

    def publish_metrics(self, metrics):
        self.client.publish(f"{self.topic}/metrics", json.dumps(metrics), qos=0)

    def close(self):
        """Give the last events a moment to leave before disconnecting."""
        if self._last_event is not None and self.client.is_connected():
            self._last_event.wait_for_publish(timeout=3)
        self.client.disconnect()
        self.client.loop_stop()
