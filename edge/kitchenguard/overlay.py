"""Draw boxes, IDs, skeletons and zones on the frame."""

import cv2
import numpy as np

# Pairs of keypoints to connect. Order of the 17 COCO keypoints: 0 nose, 1-2 eyes,
# 3-4 ears, 5-6 shoulders, 7-8 elbows, 9-10 wrists, 11-12 hips, 13-14 knees, 15-16 ankles.
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
MIN_KEYPOINT_CONFIDENCE = 0.5
COLORS = [
    (80, 200, 120), (60, 160, 255), (255, 170, 60),
    (200, 110, 240), (70, 220, 230), (240, 220, 80),
]  # blue, green, red order (OpenCV)


PPE_NAMES = {"head": "hat", "body": "apron", "hands": "gloves"}
PPE_STATUS_TEXT = {"present": "OK", "missing": "MISSING", "unknown": "?"}
PPE_STATUS_COLORS = {"present": (80, 200, 120), "missing": (90, 90, 240),
                     "unknown": (180, 180, 180)}


HANDWASH_TEXT = {"needs_wash": "  WASH HANDS", "clean": "  hands clean", "unknown": ""}


def draw_people(frame, people, handwash):
    for person in people:
        color = COLORS[person.track_id % len(COLORS)]
        x1, y1, x2, y2 = person.box.astype(int).tolist()
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = HANDWASH_TEXT[handwash.state(person.track_id)]
        _label(frame, f"Person {person.track_id}  {person.confidence:.0%}{text}", x1, y1, color)

        points = person.keypoints
        visible = points[:, 2] >= MIN_KEYPOINT_CONFIDENCE
        for a, b in SKELETON:
            if visible[a] and visible[b]:
                cv2.line(frame, _pixel(points[a]), _pixel(points[b]), color, 2)
        for point in points[visible]:
            cv2.circle(frame, _pixel(point), 3, (255, 255, 255), -1)


def draw_ppe(frame, items, people, monitor):
    """Draw each PPE item, and a checklist under each person's name."""
    for item in items:
        x1, y1, x2, y2 = item.box.astype(int).tolist()
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
    for person in people:
        x, y = int(person.box[0]), max(int(person.box[1]), 22)
        for kind, status in monitor.statuses(person.track_id).items():
            y += 24
            _label(frame, f"{PPE_NAMES[kind]}: {PPE_STATUS_TEXT[status]}", x, y,
                   PPE_STATUS_COLORS[status])


def draw_zones(frame, zones, occupancy):
    """Draw each zone outline with the number of people inside it."""
    height, width = frame.shape[:2]
    for name, polygon in zones.items():
        points = (np.array(polygon) * [width, height]).astype(np.int32)
        cv2.polylines(frame, [points], True, (255, 255, 255), 2)
        x, y = points[0].tolist()
        _label(frame, f"{name}: {occupancy.get(name, 0)}", x, y, (255, 255, 255))


def draw_status(frame, fps, inference_ms, people_count):
    text = f"FPS {fps:.1f}   inference {inference_ms:.0f} ms   people {people_count}"
    _label(frame, text, 0, frame.shape[0], (230, 230, 230))


def _pixel(point):
    return int(point[0]), int(point[1])


def _label(frame, text, x, bottom, color):
    """Dark text on a filled background, kept inside the top of the picture."""
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    bottom = max(bottom, height + 10)
    cv2.rectangle(frame, (x, bottom - height - 10), (x + width + 8, bottom), color, -1)
    cv2.putText(frame, text, (x + 4, bottom - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (20, 20, 20), 1, cv2.LINE_AA)
