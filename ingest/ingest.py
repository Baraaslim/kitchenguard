"""Read MQTT messages and write them to TimescaleDB."""

import json
import os
import time

import paho.mqtt.client as mqtt
import psycopg
from psycopg.types.json import Jsonb

# "+" matches any one level: kitchenguard/<site>/<camera>/...
TOPICS = [
    ("kitchenguard/+/+/metrics", 0),  # QoS 0: losing one of these is harmless
    ("kitchenguard/+/+/events", 1),   # QoS 1: redelivered until we confirm it
    ("kitchenguard/+/fridge/telemetry", 0),
    ("kitchenguard/+/+/status", 1),
    ("kitchenguard/+/+/applied", 0),
    ("kitchenguard/+/actuators/+", 1),
]
EVENT_COLUMNS = ["ts", "event_id", "site", "camera", "type", "track_id", "zone", "dwell_s",
                 "snapshot_key"]


def store_metrics(cursor, data):
    cursor.execute(
        """INSERT INTO metrics (ts, site, camera, people, fps, inference_ms, ppe_compliance_pct)
           VALUES (%s, %s, %s, %s, %s, %s, %s)""",
        (data["ts"], data["site"], data["camera"], data["people"], data.get("fps"),
         data.get("inference_ms"), data.get("ppe_compliance_pct")),
    )
    for zone, people in data.get("occupancy", {}).items():
        cursor.execute(
            "INSERT INTO zone_occupancy (ts, site, camera, zone, people) VALUES (%s, %s, %s, %s, %s)",
            (data["ts"], data["site"], data["camera"], zone, people),
        )


def store_event(cursor, data):
    data.setdefault("camera", data.pop("device", None))  # events from the ESP32
    values = [data.get(column) for column in EVENT_COLUMNS]
    details = {key: value for key, value in data.items() if key not in EVENT_COLUMNS}
    cursor.execute(
        """INSERT INTO events (ts, event_id, site, camera, type, track_id, zone, dwell_s,
                               snapshot_key, details)
           VALUES (COALESCE(%s, now()), %s, %s, %s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT DO NOTHING""",
        (*values, Jsonb(details)),
    )


def store_telemetry(cursor, data):
    cursor.execute(
        """INSERT INTO fridge_telemetry (ts, site, device, temperature_c, rssi, uptime_s)
           VALUES (COALESCE(%s, now()), %s, %s, %s, %s, %s)""",
        (data.get("ts"), data["site"], data["device"], data["temp_c"], data.get("rssi"),
         data.get("uptime_s")),
    )


def store_status(cursor, data):
    cursor.execute("INSERT INTO node_status (ts, site, device, status) VALUES (now(), %s, %s, %s)",
                   (data["site"], data["device"], data["status"]))


def store_actuator(cursor, data):
    cursor.execute(
        """INSERT INTO actuator_log (ts, site, actuator, state, stage)
           VALUES (COALESCE(%s, now()), %s, %s, %s, %s)""",
        (data.get("ts"), data["site"], data["actuator"], data["state"], data["stage"]),
    )


def route(message):
    """Pick the right store function from the topic. Returns None if there is nothing to store."""
    _, site, device, kind = message.topic.split("/")
    if kind == "status" or device == "actuators":
        # These are plain text, and the broker repeats the last one each time we connect.
        if message.retain:
            return None
        text = message.payload.decode()
        if kind == "status":
            return store_status, {"site": site, "device": device, "status": text}
        return store_actuator, {"site": site, "actuator": kind, "state": text, "stage": "command"}

    data = json.loads(message.payload)
    if kind == "applied":
        return store_actuator, {**data, "stage": "applied"}
    return {"metrics": store_metrics, "events": store_event, "telemetry": store_telemetry}[kind], data


class Database:
    """Keeps one connection open and reconnects when it is lost."""

    def __init__(self):
        self.connection = None

    def save(self, handler, data):
        """Store one message. Waits for the database if it is down."""
        while True:
            try:
                if self.connection is None or self.connection.closed:
                    self.connection = psycopg.connect(connect_timeout=5)  # reads PG* variables
                    print("Connected to TimescaleDB")
                with self.connection.transaction(), self.connection.cursor() as cursor:
                    handler(cursor, data)
                return
            except psycopg.OperationalError as error:
                print(f"Database not available, retrying: {error}")
                if self.connection is not None:
                    self.connection.close()
                time.sleep(2)


def on_connect(client, database, flags, reason_code, properties):
    print(f"MQTT connection: {reason_code}")
    if not reason_code.is_failure:
        client.subscribe(TOPICS)


def on_message(client, database, message):
    try:
        routed = route(message)
        if routed:
            database.save(*routed)
    except (ValueError, KeyError, TypeError, AttributeError, psycopg.Error) as error:
        # A broken message will never become valid, so log it and move on.
        print(f"Skipped bad message on {message.topic}: {error!r}")
    client.ack(message.mid, message.qos)  # only now may the broker forget it


def main():
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="kitchenguard-ingest",
        clean_session=False,  # the broker keeps our events while we are offline
        userdata=Database(),
        manual_ack=True,
    )
    client.username_pw_set(os.environ["MQTT_USER"], os.environ["MQTT_PASSWORD"])
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect_async(os.environ["MQTT_HOST"], 1883)
    client.loop_forever(retry_first_connection=True)


if __name__ == "__main__":
    main()
