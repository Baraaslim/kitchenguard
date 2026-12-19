"""Click zone polygons on a frame and save them to config/zones.yaml.

Run from the project folder:
    edge/.venv/Scripts/python tools/draw_zones.py
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edge"))

from kitchenguard.config import ZONES_PATH, load_config, load_zones  # noqa: E402
from kitchenguard.video_source import VideoSource  # noqa: E402

ZONE_NAMES = ["kitchen", "entrance", "prep", "cooking", "sink"]
WINDOW = "Draw zones"
DISPLAY_WIDTH = 960
SNAP = 0.02  # clicks this close to the picture edge land exactly on the edge
ENTER, BACKSPACE, ESC = 13, 8, 27


def snap(value):
    if value < SNAP:
        return 0.0
    if value > 1 - SNAP:
        return 1.0
    return round(value, 4)


class ZoneEditor:
    """Holds the zones while they are drawn. Points are stored as 0-1 of the
    picture size, so the zones still fit if the camera resolution changes."""

    def __init__(self, frame, zones):
        height = round(frame.shape[0] * DISPLAY_WIDTH / frame.shape[1])
        self.image = cv2.resize(frame, (DISPLAY_WIDTH, height))
        self.zones = dict(zones)
        self.index = 0
        self.points = []
        self.message = ""

    @property
    def done(self):
        return self.index >= len(ZONE_NAMES)

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and not self.done:
            height, width = self.image.shape[:2]
            self.points.append([snap(x / width), snap(y / height)])

    def on_key(self, key):
        self.message = "" if key != -1 else self.message
        name = ZONE_NAMES[self.index]
        if key == ENTER:
            if 0 < len(self.points) < 3:
                self.message = "A zone needs at least 3 points"
                return
            if self.points:
                self.zones[name] = self.points
            self.points = []
            self.index += 1
        elif key == BACKSPACE and self.points:
            self.points.pop()
        elif key == ord("d"):
            self.zones.pop(name, None)
            self.points = []

    def render(self):
        image = self.image.copy()
        size = [image.shape[1], image.shape[0]]
        for name, polygon in self.zones.items():
            points = (np.array(polygon) * size).astype(np.int32)
            cv2.polylines(image, [points], True, (200, 200, 200), 1)
            x, y = points[0].tolist()
            write(image, name, x + 5, max(y - 5, 75))
        if self.points:
            points = (np.array(self.points) * size).astype(np.int32)
            cv2.polylines(image, [points], False, (80, 200, 120), 2)
            for point in points:
                cv2.circle(image, tuple(point.tolist()), 5, (80, 200, 120), -1)
        if not self.done:
            cv2.rectangle(image, (0, 0), (image.shape[1], 55), (30, 30, 30), -1)
            write(image, f"Draw zone: {ZONE_NAMES[self.index]}   {self.message}", 10, 22)
            write(image, "Click corners | ENTER next (no clicks = keep) | "
                         "BACKSPACE undo | D delete zone | ESC quit without saving", 10, 45)
        return image


def write(image, text, x, y):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA)


def save_zones(zones, path=ZONES_PATH):
    lines = ["# Zone polygons, written by tools/draw_zones.py.",
             "# Each point is [x, y] from 0 to 1: 0,0 is top left and 1,1 is bottom right.",
             "zones:" if zones else "zones: {}"]
    lines += [f"  {name}: {polygon}" for name, polygon in zones.items()]
    text = "\n".join(lines) + "\n"
    yaml.safe_load(text)  # never save a file we could not read back
    path.write_text(text, encoding="utf-8")


def window_closed():
    return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def pick_frame(source):
    """Show live video until SPACE is pressed. Returns None if the user quits."""
    frame = None
    while True:
        new_frame = source.read()
        if new_frame is None and frame is None:
            return None
        frame = frame if new_frame is None else new_frame  # a file holds its last frame
        preview = ZoneEditor(frame, {}).image
        write(preview, "Put the camera in its final position, then press SPACE (ESC quits)", 10, 22)
        cv2.imshow(WINDOW, preview)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            return frame
        if key == ESC or window_closed():
            return None


def main():
    parser = argparse.ArgumentParser(description="Draw KitchenGuard zones")
    parser.add_argument("--source", help="override camera.source from the config")
    args = parser.parse_args()

    source = VideoSource(args.source or load_config()["camera"]["source"])
    try:
        frame = pick_frame(source)
    finally:
        source.close()
    if frame is None:
        print("Stopped. Nothing was saved.")
        return

    editor = ZoneEditor(frame, load_zones())
    cv2.setMouseCallback(WINDOW, editor.on_mouse)
    while not editor.done:
        cv2.imshow(WINDOW, editor.render())
        key = cv2.waitKey(20)
        if key == ESC or window_closed():
            print("Stopped. Nothing was saved.")
            return
        editor.on_key(key)
    cv2.destroyAllWindows()
    save_zones(editor.zones)
    print(f"Saved {len(editor.zones)} zones to {ZONES_PATH}: {', '.join(editor.zones)}")


if __name__ == "__main__":
    main()
