"""Rules that turn what the camera sees into commands for the ESP32."""

from .ppe import MISSING, PRESENT


def entrance_light(statuses):
    """statuses: one {"head": "present", ...} per person in the entrance zone.

    "missing" if anyone lacks an item, "ok" only when every item was seen on everyone,
    and "off" when nobody is there or we cannot tell yet.
    """
    items = [status for person in statuses for status in person.values()]
    if MISSING in items:
        return "missing"
    if items and all(status == PRESENT for status in items):
        return "ok"
    return "off"


class VentFan:
    """On while someone is cooking, off only after the zone was empty for a while.

    The delay stops the fan from switching on and off each time someone steps away.
    """

    def __init__(self, off_delay_s):
        self.off_delay_s = off_delay_s
        self._last_occupied = None

    def update(self, is_occupied, now):
        if is_occupied:
            self._last_occupied = now
        if self._last_occupied is None or now - self._last_occupied >= self.off_delay_s:
            return "off"
        return "on"


class Actuators:
    """Sends a command only when it changes, not on every frame."""

    def __init__(self, publish):
        self._publish = publish
        self._sent = {}

    def set(self, name, state):
        if self._sent.get(name) != state:
            self._sent[name] = state
            self._publish(name, state)
