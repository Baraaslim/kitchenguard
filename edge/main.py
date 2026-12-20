"""Entry point: reads the camera, runs the pipeline and shows the result.

Run from the project folder:
    edge/.venv/Scripts/python edge/main.py
"""

import argparse
import json
import time
from collections import deque

import cv2

from kitchenguard.actuators import Actuators, VentFan, entrance_light
from kitchenguard.config import ZONES_PATH, load_config, load_zones, project_path
from kitchenguard.events import make_event, make_metrics
from kitchenguard.hygiene import HandwashRule
from kitchenguard.overlay import draw_people, draw_ppe, draw_status, draw_zones
from kitchenguard.ppe import PpeDetector, PpeMonitor, ProlongedMissing, attach
from kitchenguard.publisher import Publisher
from kitchenguard.tracker import PersonTracker
from kitchenguard.video_source import VideoSource
from kitchenguard.zones import COOKING, ENTRANCE, KITCHEN, PREP, ZoneMonitor, floor_point

WINDOW = "KitchenGuard (press q to quit)"


def parse_args():
    parser = argparse.ArgumentParser(description="KitchenGuard edge vision app")
    parser.add_argument("--source", help="override camera.source from the config")
    parser.add_argument("--zones", default=ZONES_PATH, help="zones file for this video")
    parser.add_argument("--no-window", action="store_true", help="run without showing video")
    parser.add_argument("--no-publish", action="store_true", help="do not send anything over MQTT")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config()
    site, camera = config["site"], config["camera"]["id"]
    tracker = PersonTracker(config["person_model"])
    zones = load_zones(project_path(args.zones))
    if not zones:
        print("No zones drawn yet. Run tools/draw_zones.py first to get zone events.")
    monitor = ZoneMonitor(zones, **config["zone_rules"])

    handwash = HandwashRule(**config["handwash"])

    ppe = config["ppe"]
    ppe_models = [m for m in ppe["models"] if project_path(m["weights"]).exists()]
    for model in ppe["models"]:
        if model not in ppe_models:
            print(f"No PPE model at {model['weights']}, so {', '.join(model['items'])} not checked.")
    ppe_detector = PpeDetector(ppe_models, ppe["device"]) if ppe_models else None
    ppe_kinds = [kind for model in ppe_models for kind in model["items"]]
    ppe_monitor = PpeMonitor(ppe_kinds, ppe["grace_s"], ppe["window_s"], ppe["min_seen_share"])
    prolonged = ProlongedMissing(ppe["prep_alert_s"])
    ppe_items = []

    source = VideoSource(args.source or config["camera"]["source"])

    publisher = None if args.no_publish else Publisher(config["mqtt"], site, camera)

    def report(events):
        for event in events:
            message = make_event(event, site, camera)
            print(json.dumps(message))
            if publisher:
                publisher.publish_event(message)

    def switch(name, state):
        print(f"{name}: {state}")
        if publisher:
            publisher.publish_actuator(name, state)

    actuators = Actuators(switch)
    fan = VentFan(config["actuators"]["vent_fan_off_delay_s"])

    next_metrics = 0.0
    finish_times = deque(maxlen=30)  # FPS is averaged over the last 30 frames
    frame_count = 0
    fps = 0.0
    seen_ids = set()

    try:
        while args.max_frames is None or frame_count < args.max_frames:
            frame = source.read()
            if frame is None:  # end of a video file
                break

            people = tracker.update(frame)
            seen_ids.update(person.track_id for person in people)
            frame_count += 1

            height, width = frame.shape[:2]
            positions = {p.track_id: floor_point(p.box, width, height) for p in people}
            report(monitor.update(positions, source.timestamp))
            report(handwash.update(monitor.zones_by_person(), source.timestamp))

            in_kitchen = monitor.people_in(KITCHEN)
            if ppe_detector and frame_count % ppe["every_n_frames"] == 0:
                ppe_items = ppe_detector.detect(frame) if people else []
                report(ppe_monitor.update(people, attach(ppe_items, people), in_kitchen,
                                          source.timestamp))
                report(prolonged.update({track_id: ppe_monitor.statuses(track_id)
                                         for track_id in monitor.people_in(PREP)},
                                        source.timestamp))

            actuators.set("entrance_light", entrance_light(
                [ppe_monitor.statuses(track_id) for track_id in monitor.people_in(ENTRANCE)]))
            actuators.set("vent_fan", fan.update(bool(monitor.people_in(COOKING)), source.timestamp))

            finish_times.append(time.perf_counter())
            if len(finish_times) > 1:
                fps = (len(finish_times) - 1) / (finish_times[-1] - finish_times[0])

            if publisher and source.timestamp >= next_metrics:
                next_metrics = source.timestamp + config["mqtt"]["metrics_every_s"]
                publisher.publish_metrics(make_metrics(
                    source.timestamp, site, camera, len(people), fps, tracker.inference_ms,
                    monitor.occupancy(), ppe_monitor.compliance_pct(in_kitchen)))

            if not args.no_window:
                draw_zones(frame, zones, monitor.occupancy())
                draw_people(frame, people, handwash)
                if ppe_detector:
                    draw_ppe(frame, ppe_items, people, ppe_monitor)
                draw_status(frame, fps, tracker.inference_ms, len(people))
                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break  # window closed with the X button
    except KeyboardInterrupt:
        pass
    finally:
        report(monitor.close())  # people still inside when we stop
        actuators.set("entrance_light", "off")  # nobody is watching any more
        actuators.set("vent_fan", "off")
        source.close()
        if publisher:
            publisher.close()
        cv2.destroyAllWindows()

    print(f"Frames: {frame_count} | last FPS: {fps:.1f} | "
          f"last inference: {tracker.inference_ms:.1f} ms | IDs seen: {sorted(seen_ids)}")


if __name__ == "__main__":
    main()
