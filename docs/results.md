# Results

Every number here comes from a test that was actually run, with how it was measured.
Machine: laptop with an NVIDIA GeForce GTX 1650 Ti (4 GB), plugged in. Date: 2026-12-20.

## Person model: PyTorch vs TensorRT

YOLO26n-pose at 640x480. 300 frames of a stock kitchen clip with two workers, 3 rounds, versions
taking turns. "Full step" includes preparing the frame and reading the result, but not video
decoding, tracking or drawing. Run with `tools/benchmark.py`.

| Version | Model only (ms) | Full step, mean (ms) | Full step, p95 (ms) | FPS | Speedup | Same people as FP32 |
| --- | --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | 14.2 | 16.6 | 17.6 | 60 | 1.00x | 600/600 |
| PyTorch FP16 | 20.1 | 22.8 | 24.4 | 44 | 0.73x | 600/600 |
| TensorRT FP16 | 2.9 | 5.3 | 5.9 | 187 | 3.10x | 600/600 |

"Same people" compares detections above 50% confidence, with box overlap (IoU) of at least 0.9.

## Complete app

A stock clip played as if it were a live 720p camera: 30 FPS, newest frame only. Person tracking, both
PPE models, all rules and publishing were running. 1,500 frames per clip.

| Clip | FPS, average (lowest) | Frame → database, median | 95th percentile |
| --- | --- | --- | --- |
| kitchen_baking (1 person) | 26.5 (21.9) | 22 ms | 73 ms |
| kitchen_two (2 people) | 28.4 (23.7) | 41 ms | 70 ms |

Frame → database is the time from receiving a frame to the once-per-second metrics row being stored.
The delay of a real camera and its network comes on top and is not measured yet.

## Reliability

22 events were sent while a part of the system was stopped, then it was started again.

| Stopped | Events lost |
| --- | --- |
| Ingest service | 0 of 22 |
| Database | 0 of 22 |

## PPE model: training

YOLO26n fine-tuned on Google Colab (T4) for up to 50 epochs with `training/train_ppe.py`, using
KitchenHygiene v2 and kitchen (Maria) v4 from Roboflow Universe.

Most pictures in the public validation and test sets were near copies of training pictures: 794 of
914 in validation and 433 of 485 in test for KitchenHygiene. Those scores would be too high, so
look-alike pictures were grouped and each group was put in only one split.

Test set after cleaning: 250 pictures.

| Class | Test boxes | Precision | Recall | AP50 | Used in the app |
| --- | --- | --- | --- | --- | --- |
| Hairnet | 305 | 0.905 | 0.898 | 0.935 | Yes |
| Apron | 4 | - | 0.000 | 0.000 | No |
| Gloves | 8 | - | 0.000 | 0.000 | No |

Aprons and gloves failed here and on new video. They appear in only 9 and 7 look-alike groups, so
there was too little variety to learn from, or to measure them properly.

## PPE in the app: new video

Aprons and gloves come from the open-vocabulary model YOLOE-26s instead, without training. Four
stock clips that were not used for training, made smaller to 1280 pixels and checked every 3rd frame. "Found" is the share of
checks in which the item was detected on a person who was wearing it.

| Clip | Hat | Apron | Gloves | Violations raised |
| --- | --- | --- | --- | --- |
| baker_gloves | 236/236 (chef hat) | 219/236 | 236/236 | None, correct |
| kitchen_baking | Not worn | 81/136 | 132/136 | No hat, correct |
| kitchen_two (2 people) | Not worn | 578/850 | Not worn | No hat and no gloves for both, correct; gloves reported twice for one person; **no apron for one person, wrong** |
| kitchen_dishes | Not worn | 31/178 | Not worn | No hat and no gloves, correct; **no apron, wrong** |

The confidence threshold and picture size for aprons and gloves were chosen on these same clips, so
this is a check that it works, not an independent accuracy score.

The violations come from running the complete app. At first it gave the models the original 4K frames,
and it wrongly reported "no apron" on baker_gloves too, and for both people on kitchen_two. Making the
frames smaller with better-quality resizing removed two of those errors.

## ESP32 kitchen node

Measured on December 20, 2026 with the real board on 2.4 GHz home Wi-Fi (signal about -47 dBm).

| What | Result | How |
| --- | --- | --- |
| Light command, there and back | Median 109 ms, 95th percentile 124 ms, max 212 ms (50 of 50 answered) | Time from sending the MQTT command on the laptop to receiving the board's "applied" message |
| Board loses power | Shown as offline 16 s after its last reading | USB cable pulled out; the broker sent the Last Will (one test) |
| Probe not connected | `sensor_fault` event, no temperature stored | Happened for real because of a wiring mistake |
| Fan through the IRF520 module | **Too weak**: 4 V of the 12 V supply reached the fan; it started late and turned slowly | Multimeter across the fan while the ESP32 pin was on. The same fan runs well directly on the adapter |
| Fridge alarm to Telegram | Arrived; Grafana needed 0.4 s to send it | Probe at room temperature, waiting time cut from 15 min to 1 min for the test (one test) |

The light time does not include the camera or the AI.

## Known limits

- Aprons seen from the side or from behind are often missed.
- One visible glove counts as wearing gloves.
- A person who leaves the picture for more than a moment gets a new ID.
- The fan needs a logic-level MOSFET. The IRF520 is made for about 10 V on its gate and opens only
  partly with the ESP32's 3.3 V, so it drops about 8 V and warms up.
