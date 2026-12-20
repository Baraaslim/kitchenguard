"""Detect hygiene PPE and attach each item to the right person."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import project_path

# Keypoint numbers in the 17-point COCO skeleton
HEAD = [0, 1, 2, 3, 4]
SHOULDERS = [5, 6]
WRISTS = [9, 10]
HIPS = [11, 12]
MIN_KEYPOINT_CONFIDENCE = 0.5

PRESENT, MISSING, UNKNOWN = "present", "missing", "unknown"


@dataclass
class Item:
    kind: str          # "head", "body" or "hands"
    box: np.ndarray    # x1, y1, x2, y2 in pixels
    confidence: float


class PpeDetector:
    """Runs the PPE models and translates their classes to head, body and hands.

    Two models, because each is good at different items: our own trained model finds
    hairnets, and the open-vocabulary model YOLOE finds aprons and gloves.
    """

    def __init__(self, models, device):
        from ultralytics import YOLO

        self.device = device
        self.inference_ms = 0.0
        self.models = []
        for settings in models:
            kinds = {name: kind for kind, names in settings["items"].items() for name in names}
            model = YOLO(str(project_path(settings["weights"])))
            unknown = set(kinds) - set(model.names.values())
            if unknown:
                raise ValueError(f"{settings['weights']} has no class named {unknown}")
            self.models.append((model, settings, kinds))

    def detect(self, frame):
        items = []
        self.inference_ms = 0.0
        for model, settings, kinds in self.models:
            result = model.predict(
                frame, conf=settings["min_confidence"], imgsz=settings["image_size"],
                device=self.device, verbose=False,
            )[0]
            self.inference_ms += result.speed["inference"]
            for box, confidence, number in zip(result.boxes.xyxy.cpu().numpy(),
                                               result.boxes.conf.tolist(),
                                               result.boxes.cls.tolist()):
                kind = kinds.get(result.names[int(number)])
                if kind:
                    items.append(Item(kind, box, confidence))
        return items


def visible_points(person, numbers):
    points = person.keypoints[numbers]
    return points[points[:, 2] >= MIN_KEYPOINT_CONFIDENCE][:, :2]


def can_judge(person, kind):
    """Is that part of the body visible? A hidden hand is not a missing glove."""
    if kind == "head":
        return len(visible_points(person, HEAD)) > 0
    if kind == "hands":
        return len(visible_points(person, WRISTS)) > 0
    return len(visible_points(person, SHOULDERS)) > 0 and len(visible_points(person, HIPS)) > 0


def distance_to(item, person):
    """How far the item is from where it should be, as a share of the person's height.

    Returns None if the item cannot belong to this person.
    """
    x1, y1, x2, y2 = person.box
    width, height = x2 - x1, y2 - y1
    center = np.array([(item.box[0] + item.box[2]) / 2, (item.box[1] + item.box[3]) / 2])
    margin = 0.05 * height  # gloves and hats often stick out of the person box a little
    if not (x1 - margin <= center[0] <= x2 + margin and y1 - margin <= center[1] <= y2 + margin):
        return None
    down = (center[1] - y1) / height  # 0 is the top of the person, 1 is the bottom

    if item.kind == "head":
        points = visible_points(person, HEAD)
        anchor = points.mean(axis=0) if len(points) else np.array([(x1 + x2) / 2, y1])
        fits = down <= 0.3 or (len(points) and np.linalg.norm(center - anchor) <= 0.15 * height)
    elif item.kind == "hands":
        points = visible_points(person, WRISTS)
        if not len(points):
            return None
        anchor = min(points, key=lambda point: np.linalg.norm(center - point))
        fits = np.linalg.norm(center - anchor) <= 0.15 * height
    else:
        anchor = np.array([(x1 + x2) / 2, y1 + 0.5 * height])
        fits = 0.2 <= down <= 0.9
    return np.linalg.norm(center - anchor) / height if fits else None


def attach(items, people):
    """Give each item to the closest person it fits. Returns {track_id: {kinds}}."""
    worn = {person.track_id: set() for person in people}
    for item in items:
        distances = {p.track_id: distance_to(item, p) for p in people}
        distances = {track_id: d for track_id, d in distances.items() if d is not None}
        if distances:
            worn[min(distances, key=distances.get)].add(item.kind)
    return worn


@dataclass
class _ItemState:
    seen: deque = field(default_factory=deque)  # (time, was it detected?) in the window
    missing_since: float | None = None
    reported: bool = False


class PpeMonitor:
    """Smooths the detections over time and raises each violation once."""

    def __init__(self, kinds, grace_s, window_s, min_seen_share):
        self.kinds = kinds
        self.grace_s = grace_s
        self.window_s = window_s
        self.min_seen_share = min_seen_share
        self._tracks = {}
        self._last_seen = {}

    def update(self, people, worn, in_kitchen, now):
        """in_kitchen: track IDs inside the kitchen zone. Returns a list of events."""
        events = []
        for person in people:
            track_id = person.track_id
            self._last_seen[track_id] = now
            states = self._tracks.setdefault(track_id, {k: _ItemState() for k in self.kinds})
            for kind, state in states.items():
                if can_judge(person, kind):
                    state.seen.append((now, kind in worn.get(track_id, ())))
                while state.seen and now - state.seen[0][0] > self.window_s:
                    state.seen.popleft()

                status = self._status(state)
                if status == PRESENT or track_id not in in_kitchen:
                    state.missing_since, state.reported = None, False
                elif status == MISSING:
                    if state.missing_since is None:
                        state.missing_since = now
                    if not state.reported and now - state.missing_since >= self.grace_s:
                        state.reported = True
                        events.append({"type": "ppe_violation", "ts": now,
                                       "track_id": track_id, "item": kind})

        for track_id in [t for t, seen in self._last_seen.items() if now - seen > 5]:
            del self._tracks[track_id], self._last_seen[track_id]
        return events

    def _status(self, state):
        if len(state.seen) < 3:
            return UNKNOWN
        share = sum(found for _, found in state.seen) / len(state.seen)
        return PRESENT if share >= self.min_seen_share else MISSING

    def statuses(self, track_id):
        """{"head": "present", ...} for one person."""
        states = self._tracks.get(track_id, {})
        return {kind: self._status(state) for kind, state in states.items()}

    def compliance_pct(self, track_ids):
        """Of all items we can judge on these people, the share that is worn."""
        known = [status for track_id in track_ids for status in self.statuses(track_id).values()
                 if status != UNKNOWN]
        if not known:
            return None
        return round(100 * known.count(PRESENT) / len(known), 1)


class ProlongedMissing:
    """Raises one event when an item stays missing too long in the prep zone.

    The normal violation goes on the dashboard. This one is worth a message to the supervisor.
    """

    def __init__(self, after_s):
        self.after_s = after_s
        self._since = {}  # (track_id, kind) -> when it went missing
        self._reported = set()

    def update(self, in_prep, now):
        """in_prep: {track_id: {kind: status}} for people in the prep zone. Returns events."""
        status = {(track_id, kind): s for track_id, kinds in in_prep.items()
                  for kind, s in kinds.items()}
        for key in list(self._since):  # put it on, or left the zone: start over
            if status.get(key, PRESENT) == PRESENT:
                del self._since[key]
                self._reported.discard(key)

        events = []
        for key, value in status.items():
            if value != MISSING:
                continue
            missing_s = now - self._since.setdefault(key, now)
            if missing_s >= self.after_s and key not in self._reported:
                self._reported.add(key)
                events.append({"type": "ppe_prolonged", "ts": now, "track_id": key[0],
                               "item": key[1], "zone": "prep", "missing_s": round(missing_s, 1)})
        return events
