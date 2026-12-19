"""Tests for zone and dwell logic."""

import pytest

from kitchenguard.events import make_event
from kitchenguard.zones import ZoneMonitor, floor_point, point_in_polygon

# Kitchen is the whole frame, prep is its right half.
ZONES = {
    "kitchen": [[0, 0], [1, 0], [1, 1], [0, 1]],
    "prep": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]],
}
LEFT, RIGHT = (0.2, 0.5), (0.8, 0.5)


def run(monitor, steps):
    """steps: list of (time, {track_id: point}). Returns all events."""
    return [event for now, people in steps for event in monitor.update(people, now)]


def summary(events):
    return [(e["type"], e.get("zone")) for e in events]


@pytest.fixture
def monitor():
    return ZoneMonitor(ZONES, confirm_s=0.5, track_lost_s=2.0)


def test_point_in_polygon_works_for_l_shape():
    l_shape = [[0, 0], [1, 0], [1, 0.5], [0.5, 0.5], [0.5, 1], [0, 1]]
    assert point_in_polygon((0.25, 0.9), l_shape)
    assert not point_in_polygon((0.9, 0.9), l_shape)


def test_floor_point_is_bottom_center_and_stays_in_frame():
    assert floor_point((100, 50, 300, 400), 400, 800) == (0.5, 0.5)
    assert floor_point((100, 50, 300, 900), 400, 800) == (0.5, 1)


def test_enter_and_exit_with_dwell(monitor):
    steps = [(t, {1: RIGHT if 2 <= t < 7 else LEFT}) for t in range(10)]
    events = run(monitor, steps)
    assert summary(events) == [("zone_enter", "kitchen"), ("zone_enter", "prep"),
                               ("zone_exit", "prep")]
    assert events[-1]["dwell_s"] == 5


def test_short_flicker_is_ignored(monitor):
    steps = [(t / 10, {1: RIGHT if t in (20, 21) else LEFT}) for t in range(40)]
    assert summary(run(monitor, steps)) == [("zone_enter", "kitchen")]


def test_lost_person_is_closed_at_last_seen_time(monitor):
    events = run(monitor, [(0, {1: LEFT}), (1, {1: LEFT}), (4, {1: LEFT}), (5, {}), (6, {})])
    assert events[-2]["type"] == "zone_exit" and events[-2]["dwell_s"] == 4
    assert events[-1]["type"] == "track_end" and events[-1]["kitchen_s"] == 4


def test_brief_gap_keeps_the_visit_open(monitor):
    run(monitor, [(0, {1: LEFT}), (1, {1: LEFT})])
    assert run(monitor, [(2, {}), (2.5, {1: LEFT})]) == []
    assert monitor.occupancy()["kitchen"] == 1


def test_occupancy_counts_people_per_zone(monitor):
    run(monitor, [(t, {1: LEFT, 2: RIGHT, 3: RIGHT}) for t in range(2)])
    assert monitor.occupancy() == {"kitchen": 3, "prep": 2}


def test_false_detection_makes_no_events(monitor):
    assert run(monitor, [(0, {9: LEFT}), (0.1, {}), (3, {})]) == []


def test_close_ends_open_visits(monitor):
    run(monitor, [(0, {1: LEFT}), (3, {1: LEFT})])
    assert summary(monitor.close()) == [("zone_exit", "kitchen"), ("track_end", None)]


def test_event_has_common_fields():
    event = make_event({"type": "zone_enter", "ts": 0, "track_id": 1}, "site1", "cam1")
    assert event["ts"] == "1970-01-01T00:00:00.000Z"
    assert (event["site"], event["camera"], event["track_id"]) == ("site1", "cam1", 1)
