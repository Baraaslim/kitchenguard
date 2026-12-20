"""Decide which zone a person is in; count occupancy and dwell time."""

from dataclasses import dataclass, field

import cv2
import numpy as np

KITCHEN = "kitchen"
ENTRANCE = "entrance"
COOKING = "cooking"
PREP = "prep"
SINK = "sink"


def floor_point(box, width, height):
    """Where the person stands: bottom center of the box, as 0-1 of the frame size."""
    x1, _, x2, y2 = box
    return min(max((x1 + x2) / 2 / width, 0), 1), min(max(y2 / height, 0), 1)


def point_in_polygon(point, polygon):
    contour = np.array(polygon, dtype=np.float32)
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0


@dataclass
class _Track:
    last_seen: float
    inside: dict = field(default_factory=dict)    # zone -> time the person entered
    changing: dict = field(default_factory=dict)  # zone -> time a possible change began
    was_in_a_zone: bool = False
    kitchen_s: float = 0.0


class ZoneMonitor:
    """Turns positions into zone_enter, zone_exit and track_end events.

    Zones may overlap: someone in "prep" is normally also in "kitchen".
    Time is passed in, not read from a clock, so tests do not have to wait.
    """

    def __init__(self, zones, confirm_s, track_lost_s):
        self.zones = zones
        self.confirm_s = confirm_s
        self.track_lost_s = track_lost_s
        self._tracks = {}

    def update(self, positions, now):
        """positions: {track_id: (x, y)} for this frame. Returns a list of events."""
        events = []
        for track_id, point in positions.items():
            track = self._tracks.setdefault(track_id, _Track(last_seen=now))
            track.last_seen = now
            for name, polygon in self.zones.items():
                events += self._check_zone(track_id, track, name,
                                           point_in_polygon(point, polygon), now)

        for track_id, track in list(self._tracks.items()):
            if now - track.last_seen >= self.track_lost_s:
                events += self._end_track(track_id)
        return events

    def _check_zone(self, track_id, track, zone, is_inside, now):
        if is_inside == (zone in track.inside):
            track.changing.pop(zone, None)  # no change, or it was only a flicker
            return []

        started = track.changing.setdefault(zone, now)
        if now - started < self.confirm_s:
            return []

        # Confirmed. Use the time the change began, not the time we became sure.
        del track.changing[zone]
        if is_inside:
            track.inside[zone] = started
            track.was_in_a_zone = True
            return [{"type": "zone_enter", "ts": started, "track_id": track_id, "zone": zone}]
        return [self._exit(track_id, track, zone, started)]

    def _exit(self, track_id, track, zone, when):
        dwell = when - track.inside.pop(zone)
        if zone == KITCHEN:
            track.kitchen_s += dwell
        return {"type": "zone_exit", "ts": when, "track_id": track_id,
                "zone": zone, "dwell_s": round(dwell, 2)}

    def _end_track(self, track_id):
        """Close every open zone at the last moment the person was really seen."""
        track = self._tracks.pop(track_id)
        events = [
            self._exit(track_id, track, zone, track.changing.get(zone, track.last_seen))
            for zone in list(track.inside)
        ]
        if track.was_in_a_zone:  # ignore short false detections
            events.append({"type": "track_end", "ts": track.last_seen, "track_id": track_id,
                           "kitchen_s": round(track.kitchen_s, 2)})
        return events

    def people_in(self, zone):
        """Track IDs that are inside this zone right now."""
        return {track_id for track_id, track in self._tracks.items() if zone in track.inside}

    def zones_by_person(self):
        """{track_id: the zones that person is in right now}."""
        return {track_id: set(track.inside) for track_id, track in self._tracks.items()}

    def occupancy(self):
        """{zone: number of people inside right now}."""
        return {
            zone: sum(zone in track.inside for track in self._tracks.values())
            for zone in self.zones
        }

    def close(self):
        """End all tracks, for when the program stops."""
        return [event for track_id in list(self._tracks) for event in self._end_track(track_id)]
