"""Tests for attaching PPE items to people."""

import numpy as np
import pytest

from kitchenguard.ppe import Item, PpeMonitor, ProlongedMissing, attach
from kitchenguard.tracker import Person


def person(track_id, x, hands_visible=True):
    """A standing person, 100 wide and 400 tall, with the left edge at x."""
    points = np.zeros((17, 3))
    points[0:5] = [x + 50, 40, 0.9]       # head
    points[5:7] = [x + 50, 90, 0.9]       # shoulders
    points[9:11] = [x + 20, 210, 0.9 if hands_visible else 0.1]
    points[11:13] = [x + 50, 220, 0.9]    # hips
    return Person(track_id, np.array([x, 0, x + 100, 400]), 0.9, points)


def item(kind, x, y, size=20):
    return Item(kind, np.array([x - size, y - size, x + size, y + size]), 0.9)


def test_items_go_to_the_right_place():
    worn = attach([item("head", 50, 20), item("body", 50, 180), item("hands", 22, 215)],
                  [person(1, 0)])
    assert worn == {1: {"head", "body", "hands"}}


def test_hat_held_in_the_hand_does_not_count():
    assert attach([item("head", 20, 210)], [person(1, 0)]) == {1: set()}


def test_gloves_far_from_the_wrists_do_not_count():
    assert attach([item("hands", 50, 380)], [person(1, 0)]) == {1: set()}


def test_item_goes_to_the_closest_person_only():
    assert attach([item("body", 135, 200)], [person(1, 0), person(2, 80)]) == {1: set(), 2: {"body"}}


def make_monitor():
    return PpeMonitor(["head", "body", "hands"], grace_s=5, window_s=2, min_seen_share=0.3)


def run(monitor, worn_at, seconds, in_kitchen=frozenset({1}), who=None):
    """worn_at: function of time -> set of items. Ten checks per second."""
    events = []
    for step in range(seconds * 10):
        now = step / 10
        events += monitor.update([who or person(1, 0)], {1: worn_at(now)}, in_kitchen, now)
    return events


def test_missing_item_is_reported_once_after_the_grace_time():
    events = run(make_monitor(), lambda t: {"body", "hands"}, 20)
    assert [(e["type"], e["item"]) for e in events] == [("ppe_violation", "head")]
    assert events[0]["ts"] == pytest.approx(5.2, abs=0.2)


def test_one_bad_moment_does_not_raise_a_violation():
    everything = {"head", "body", "hands"}
    assert run(make_monitor(), lambda t: set() if 8 < t < 11 else everything, 20) == []


def test_no_violation_outside_the_kitchen():
    assert run(make_monitor(), lambda t: set(), 20, in_kitchen=frozenset()) == []


def test_hidden_hands_are_unknown_not_missing():
    monitor = make_monitor()
    events = run(monitor, lambda t: {"head", "body"}, 20, who=person(1, 0, hands_visible=False))
    assert events == []
    assert monitor.statuses(1)["hands"] == "unknown"
    assert monitor.compliance_pct({1}) == 100


def test_compliance_is_the_share_of_items_worn():
    monitor = make_monitor()
    run(monitor, lambda t: {"head", "body"}, 3)
    assert monitor.compliance_pct({1}) == pytest.approx(66.7)


def test_prolonged_missing_is_reported_once_after_the_limit():
    rule = ProlongedMissing(after_s=120)
    events = [e for t in range(300) for e in rule.update({1: {"hands": "missing"}}, t)]
    assert [(e["ts"], e["item"], e["track_id"]) for e in events] == [(120, "hands", 1)]


def test_prolonged_missing_restarts_when_worn_or_outside_prep():
    rule = ProlongedMissing(after_s=120)
    for interruption in ({1: {"hands": "present"}}, {}):
        for t in range(100):
            assert rule.update({1: {"hands": "missing"}}, t) == []
        assert rule.update(interruption, 100) == []
        for t in range(101, 200):
            assert rule.update({1: {"hands": "missing"}}, t) == []
        rule.update({}, 200)
