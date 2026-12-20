# Architecture

## From frame to alert

1. **Read** the newest frame. If the app is slower than a live camera, old frames are skipped instead of
   building up a delay. Frames larger than 1280 pixels are made smaller first.
2. **Find and follow people.** YOLO26n-pose gives a box and 17 body points per person. ByteTrack keeps
   the same number on the same person from frame to frame.
3. **Place them in zones.** A person is where their feet are: the bottom center of the box. A change
   must last 0.5 s before it counts, so standing on a border does not create many events.
4. **Check PPE** on every third frame. Each item goes to the closest person it fits, using the body
   points. Results are smoothed over 2 s, and an item must be missing for 5 s to be a violation.
5. **Apply the rules:** handwash, PPE missing too long, entrance light, fan.
6. **Publish** events, one metrics message per second, and commands over MQTT.
7. **Store and alert.** The ingest service writes to TimescaleDB. Grafana reads it, draws the
   dashboard, and sends the Telegram messages.

## Handwash rule

```mermaid
stateDiagram-v2
    [*] --> Unknown: first seen inside
    Unknown --> NeedsWash: comes in through the entrance
    Unknown --> Clean: 20 s at the sink
    NeedsWash --> Clean: 20 s at the sink, without leaving
    Clean --> NeedsWash: comes in again
    NeedsWash --> NeedsWash: over 3 s in prep = violation
```

Someone first seen in the middle of the kitchen is "unknown" and is not accused. This also happens when
the tracker loses a person and gives them a new number.

## Parts

| Part | Where | Job |
| --- | --- | --- |
| Vision app | `edge/`, runs on Windows to use the GPU directly | Everything that needs the picture |
| Mosquitto | Docker | Passes messages between all parts |
| Ingest service | `ingest/`, Docker | Writes messages to the database |
| TimescaleDB | Docker, tables in `db/init.sql` | PostgreSQL that stores time-series in time slices |
| Grafana | Docker, set up from `config/grafana/` | Dashboard and alerts, with a read-only database login |
| Kitchen node | `firmware/`, ESP32 | Fridge temperature, entrance light, fan |

## MQTT topics

All start with `kitchenguard/<site>/`.

| Topic | Content |
| --- | --- |
| `<camera>/metrics` | Every second: people, FPS, inference time, people per zone, PPE compliance |
| `<camera>/events` | `zone_enter`, `zone_exit`, `track_end`, `ppe_violation`, `ppe_prolonged`, `hygiene_violation` |
| `fridge/telemetry` | Every 10 s: temperature, Wi-Fi signal, uptime |
| `kitchen_node/status` | `online` or `offline`, retained. The broker sends `offline` if the node disappears |
| `kitchen_node/events` | `sensor_fault` |
| `kitchen_node/applied` | What the node really switched |
| `actuators/entrance_light` | `ok`, `missing` or `off`, retained |
| `actuators/vent_fan` | `on` or `off`, retained |

A retained message is kept by the broker and given to anyone who connects later, so a restarted ESP32
knows the current state at once.

## When something fails

| Failure | What happens |
| --- | --- |
| Ingest service or database is down | The broker keeps the events. The ingest service confirms a message only after it is stored. An event delivered twice is saved once |
| Broker is down | The vision app keeps running. Events are lost if the app closes before the broker is back |
| Camera stream drops | The app reconnects |
| ESP32 loses the connection | Light and fan switch off, and their state returns on reconnection |
| Fridge probe fails | A fault event is stored instead of a temperature. An active fridge alarm stays on |

## Using it in a real restaurant

This version runs on one laptop. In a restaurant, a small industrial computer with a GPU would sit on
site and read the existing CCTV cameras. The database and Grafana would move to a server, so a manager
could open the dashboard for several branches from a browser. That needs HTTPS, a login per user, and
encrypted MQTT. The `site` field in every message already separates the branches.
