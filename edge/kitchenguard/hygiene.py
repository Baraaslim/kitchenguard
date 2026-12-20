"""Handwash rule: a state machine per tracked person.

    came in or used a phone          stayed at the sink long enough
    ----------------------> NEEDS_WASH ----------------------> CLEAN

Staying in the prep zone while NEEDS_WASH is a violation.
The camera sees that someone stands at the sink, not that they really wash.
"""

from dataclasses import dataclass

from .zones import ENTRANCE, PREP, SINK

NEEDS_WASH, CLEAN, UNKNOWN = "needs_wash", "clean", "unknown"


@dataclass
class _Person:
    state: str = UNKNOWN  # first seen in the middle of the kitchen: do not accuse anyone
    at_entrance: bool = False
    sink_since: float | None = None
    prep_since: float | None = None
    reported: bool = False


class HandwashRule:
    """Time is passed in, not read from a clock, so tests do not have to wait."""

    def __init__(self, min_wash_s, prep_pass_s):
        self.min_wash_s = min_wash_s
        self.prep_pass_s = prep_pass_s  # walking through prep to reach the sink is allowed
        self._people = {}

    def update(self, zones_by_person, now):
        """zones_by_person: {track_id: zones the person is in}. Returns a list of events."""
        self._people = {i: p for i, p in self._people.items() if i in zones_by_person}
        events = []
        for track_id, zones in zones_by_person.items():
            person = self._people.setdefault(track_id, _Person())
            if ENTRANCE in zones and not person.at_entrance:  # only at the moment of entering
                self.require_wash(track_id)
            person.at_entrance = ENTRANCE in zones

            # Leaving the sink restarts the timer: two short visits are not one wash.
            person.sink_since = _since(person.sink_since, SINK in zones, now)
            if person.sink_since is not None and now - person.sink_since >= self.min_wash_s:
                person.state = CLEAN

            person.prep_since = _since(person.prep_since, PREP in zones, now)
            if (person.state == NEEDS_WASH and not person.reported and person.prep_since is not None
                    and now - person.prep_since >= self.prep_pass_s):
                person.reported = True
                events.append({"type": "hygiene_violation", "ts": now, "track_id": track_id,
                               "zone": PREP, "reason": "no_handwash"})
        return events

    def require_wash(self, track_id):
        """The person came in or used a phone. A later violation counts as a new one."""
        person = self._people.setdefault(track_id, _Person())
        person.state = NEEDS_WASH
        person.reported = False
        person.sink_since = None  # only time at the sink from now on counts

    def state(self, track_id):
        person = self._people.get(track_id)
        return person.state if person else UNKNOWN


def _since(started, is_inside, now):
    """When the current stay began, or None if the person is not in the zone."""
    if not is_inside:
        return None
    return now if started is None else started
