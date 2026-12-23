# KitchenGuard

![tests](https://github.com/Baraaslim/kitchenguard/actions/workflows/tests.yml/badge.svg)

**A camera that checks food-safety rules in a restaurant kitchen, and acts on them.**

KitchenGuard analyzes a kitchen camera on the device itself. It follows each worker with an anonymous
number, checks for a hairnet or hat, apron and gloves, measures time in each area, and notices when
someone starts preparing food without washing their hands. An ESP32 in the kitchen watches the fridge,
shows the PPE result on a light at the entrance, and switches a ventilation fan. Only problems that need a person go to Telegram.

![Person tracking, zones and PPE checks on a stock clip](docs/images/demo.gif)

*Stock footage. The worker has an apron and gloves but no hat.*

## Results

| What | Result |
| --- | --- |
| Person model, TensorRT FP16 instead of PyTorch FP32 | **3.1x faster** (16.6 → 5.3 ms per frame), same people found in 600 of 600 |
| Complete app on a GTX 1650 Ti laptop | 26–28 FPS from a 30 FPS feed |
| Camera frame → row in the database | 22–41 ms (median) |
| Light command → ESP32 → confirmation | 109 ms (median), 50 of 50 answered |
| Hairnet detection, after removing near-duplicate test pictures | AP50 0.935 |
| Ingest service or database stopped during a test | 0 of 22 events lost |

How each number was measured, and what did not work, is in [docs/results.md](docs/results.md).

## How it works

```mermaid
flowchart LR
    cam[Camera<br/>RTSP, USB or file] --> edge
    subgraph laptop[Edge device: laptop with NVIDIA GPU]
        edge[Vision app<br/>tracking, zones, PPE, rules]
    end
    edge -- events, metrics --> mqtt[(MQTT<br/>Mosquitto)]
    edge -- light and fan commands --> mqtt
    mqtt <--> esp[ESP32 kitchen node<br/>fridge probe, light, fan]
    mqtt --> ingest[Ingest service<br/>Python]
    ingest --> db[(TimescaleDB)]
    db --> grafana[Grafana<br/>dashboard and alerts]
    grafana --> telegram[Telegram<br/>supervisor group]
```

The camera is the brain and the ESP32 is the hands. Video is analyzed on the device and never sent
anywhere: only numbers and events leave it. More detail: [docs/architecture.md](docs/architecture.md).

![Grafana dashboard during a run on stock footage](docs/images/dashboard.png)

## Not everything is an alarm

If every event sends a message, people stop reading them. So each event has a level:

| Level | What happened | What the system does |
| --- | --- | --- |
| 1. Log | People per zone, time in each zone, short PPE problems | Dashboard only |
| 2. Nudge | Someone at the entrance without full PPE | Light at the entrance blinks; solid when complete |
| 3. Supervisor | PPE missing for over 2 minutes in the prep area, or food prep without washing hands | Telegram message |
| 4. Alarm | Fridge above 5 °C for 15 minutes without a break | Telegram alarm, repeated every 30 minutes |

## Design decisions

- **On the device, not in the cloud.** No picture of a worker is ever stored or sent, only events and
  numbers. The app does not depend on the internet.
- **Anonymous by design.** "Person 7" lasts for one visit. There is no face recognition, and no
  guessing of gender or age.
- **Two PPE models.** My own model, trained on public data, works for hairnets but failed on aprons and
  gloves: they appeared in too few different scenes. An open-vocabulary model (YOLOE), which finds
  objects by name without training, covers those two.
- **"Cannot see" is not "missing".** If the hands are hidden, gloves are unknown, not a violation.
- **The handwash rule allows for the layout.** The way to the sink can lead through the prep area, so
  walking through is fine; staying there unwashed is not.
- **Safe when something fails.** If the ESP32 loses its connection it switches its outputs off, and the
  broker marks it offline. A broken probe sends a fault, never a fake temperature.

## Status and limits

Working: tracking, zones, PPE, the handwash rule, the data stack, the dashboard, Telegram alerts, and
the ESP32 with fridge probe, entrance light and
ventilation fan (on and off, at low speed).

Not built yet: phone use and idle time (`activity.py` is a placeholder).

Known limits:

- **Aprons** seen from the side or behind are often missed, which caused two wrong "no apron"
  violations in four test clips.
- **Handwashing** means standing at the sink long enough. The camera does not check the washing itself.
- **The fan** switches on and off but turns slowly: the IRF520 MOSFET opens only partly at 3.3 V (4 V of
  12 V measured at the fan). A logic-level MOSFET would give full speed.
- Tested with one camera, on a laptop instead of an industrial edge computer.

## Run it

You need Windows, an NVIDIA GPU, Python 3.11 and Docker Desktop. Run everything from the project folder.

1. **Get the code and choose passwords.** Replace every `change_me` in `.env`.
   ```
   git clone https://github.com/Baraaslim/kitchenguard.git
   cd kitchenguard
   copy .env.example .env
   ```
2. **Start the broker, database, ingest service and dashboard.**
   ```
   docker compose up -d --build
   ```
3. **Install the vision app.** This is a large download.
   ```
   py -3.11 -m venv edge/.venv
   edge/.venv/Scripts/python -m pip install -r edge/requirements.txt
   ```
4. **Get the models.** The person model downloads itself on the first run. For aprons and gloves:
   ```
   edge/.venv/Scripts/python -m pip install git+https://github.com/ultralytics/CLIP.git
   edge/.venv/Scripts/python tools/prepare_ppe_vocabulary.py
   ```
   For hairnets, train the model on Google Colab as described in
   [training/train_ppe.py](training/train_ppe.py) and save it as `edge/models/ppe_best.pt`. Without a
   model, the app skips that item and says so.
5. **Try it on a video of a kitchen.**
   ```
   edge/.venv/Scripts/python edge/main.py --source my_clip.mp4 --zones config/zones_demo.yaml
   ```
   The dashboard is at http://localhost:3000 (user `admin`, password from `.env`).
6. **Use your own camera.** Set `camera.source` in
   [config/kitchenguard.yaml](config/kitchenguard.yaml), draw the zones, then start the app.
   ```
   edge/.venv/Scripts/python tools/draw_zones.py
   edge/.venv/Scripts/python edge/main.py
   ```

Optional:

- **Faster person model:** `edge/.venv/Scripts/python tools/export_tensorrt.py`
- **Telegram:** create a bot with @BotFather, add it to a group, put the token and group ID in `.env`,
  and run `docker compose up -d` again.
- **Tests:** `edge/.venv/Scripts/python -m pytest tests`

## ESP32 kitchen node

Copy `secrets.example.h` to `secrets.h` in
[firmware/esp32_kitchen_node](firmware/esp32_kitchen_node), fill in the Wi-Fi and MQTT details, and
upload with the Arduino IDE (board: ESP32 Dev Module). It needs the PubSubClient, OneWire and
DallasTemperature libraries.

| From | To |
| --- | --- |
| DS18B20 adapter VCC / DAT / GND | ESP32 3V3 / GPIO 4 / GND |
| Entrance light | The LED on the board (GPIO 2) |
| MOSFET module signal / GND | ESP32 GPIO 25 / GND |
| 12 V adapter + / − | MOSFET module VIN / GND. Never to the ESP32 |
| Fan red / black | MOSFET module V+ / V− |

## Next

1. Detect phone use, which should also require washing hands again.
2. Collect more varied pictures of aprons and gloves, and train one model for all three items.
3. Replace the MOSFET, and move the app to an edge computer such as an NVIDIA Jetson.

## Built with

Python, PyTorch, Ultralytics YOLO26 and YOLOE, ByteTrack, TensorRT, OpenCV, MQTT (Mosquitto),
TimescaleDB, Grafana, Docker Compose, and ESP32 firmware in C++.

Training data, both CC BY 4.0, from Roboflow Universe:
[KitchenHygiene](https://universe.roboflow.com/kitchen-hygiene-efuu5/kitchenhygiene) and
[kitchen by Maria](https://universe.roboflow.com/maria-maqk2/kitchen-c0nwl). Test clips are stock
footage from Pexels.
