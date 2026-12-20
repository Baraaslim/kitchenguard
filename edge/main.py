"""Entry point: reads the camera, runs the pipeline and shows the result.

Run from the project folder:
    edge/.venv/Scripts/python edge/main.py
"""

import argparse
import json
import time
from collections import deque

import cv2

from kitchenguard.config import load_config, load_zones
from kitchenguard.events import make_event, make_metrics
from kitchenguard.overlay import draw_people, draw_status, draw_zones
from kitchenguard.publisher import Publisher
from kitchenguard.tracker import PersonTracker
from kitchenguard.video_source import VideoSource
from kitchenguard.zones import ZoneMonitor, floor_point

WINDOW = "KitchenGuard (press q to quit)"


def parse_args():
    parser = argparse.ArgumentParser(description="KitchenGuard edge vision app")
    parser.add_argument("--source", help="override camera.source from the config")
    parser.add_argument("--no-window", action="store_true", help="run without showing video")
    parser.add_argument("--no-publish", action="store_true", help="do not send anything over MQTT")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config()
    site, camera = config["site"], config["camera"]["id"]
    tracker = PersonTracker(config["person_model"])
    zones = load_zones()
    if not zones:
        print("No zones drawn yet. Run tools/draw_zones.py first to get zone events.")
    monitor = ZoneMonitor(zones, **config["zone_rules"])
    source = VideoSource(args.source or config["camera"]["source"])

    publisher = None if args.no_publish else Publisher(config["mqtt"], site, camera)

    def report(events):
        for event in events:
            message = make_event(event, site, camera)
            print(json.dumps(message))
            if publisher:
                publisher.publish_event(message)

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

            finish_times.append(time.perf_counter())
            if len(finish_times) > 1:
                fps = (len(finish_times) - 1) / (finish_times[-1] - finish_times[0])

            if publisher and source.timestamp >= next_metrics:
                next_metrics = source.timestamp + config["mqtt"]["metrics_every_s"]
                publisher.publish_metrics(make_metrics(
                    source.timestamp, site, camera, len(people), fps, tracker.inference_ms,
                    monitor.occupancy()))

            if not args.no_window:
                draw_zones(frame, zones, monitor.occupancy())
                draw_people(frame, people)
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
        source.close()
        if publisher:
            publisher.close()
        cv2.destroyAllWindows()

    print(f"Frames: {frame_count} | last FPS: {fps:.1f} | "
          f"last inference: {tracker.inference_ms:.1f} ms | IDs seen: {sorted(seen_ids)}")


if __name__ == "__main__":
    main()
