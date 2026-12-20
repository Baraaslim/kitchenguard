"""Tests for the handwash rule."""

import pytest

from kitchenguard.hygiene import CLEAN, NEEDS_WASH, UNKNOWN, HandwashRule


@pytest.fixture
def rule():
    return HandwashRule(min_wash_s=20, prep_pass_s=3)


def walk(rule, *stays, track_id=1):
    """stays: (zone, seconds), one after the other. Returns the event types with their time."""
    events, tick = [], getattr(rule, "test_tick", 0)  # 10 ticks per second
    for zone, seconds in stays:
        for _ in range(seconds * 10):
            found = rule.update({track_id: {"kitchen", zone}}, tick / 10)
            events += [(e["type"], tick / 10) for e in found]
            tick += 1
    rule.test_tick = tick
    return events


def test_washing_before_prep_is_fine(rule):
    assert walk(rule, ("entrance", 2), ("sink", 21), ("prep", 60)) == []
    assert rule.state(1) == CLEAN


def test_prep_without_washing_is_one_violation(rule):
    events = walk(rule, ("entrance", 2), ("prep", 60))
    assert events == [("hygiene_violation", 5.0)]  # entered prep at 2 s, 3 s allowed


def test_walking_through_prep_to_the_sink_is_allowed(rule):
    assert walk(rule, ("entrance", 2), ("prep", 2), ("sink", 21), ("prep", 60)) == []


def test_short_wash_does_not_count(rule):
    assert len(walk(rule, ("entrance", 2), ("sink", 10), ("prep", 10))) == 1
    assert rule.state(1) == NEEDS_WASH


def test_two_short_washes_do_not_add_up(rule):
    stays = ("entrance", 2), ("sink", 12), ("cooking", 2), ("sink", 12), ("prep", 10)
    assert len(walk(rule, *stays)) == 1


def test_coming_back_in_needs_a_new_wash(rule):
    walk(rule, ("entrance", 2), ("sink", 21), ("prep", 5))
    assert len(walk(rule, ("entrance", 2), ("prep", 10))) == 1


def test_phone_use_needs_a_new_wash(rule):
    walk(rule, ("entrance", 2), ("sink", 21), ("prep", 5))
    rule.require_wash(1)
    assert len(walk(rule, ("prep", 10))) == 1


def test_overlapping_entrance_and_prep_is_still_one_violation(rule):
    events = [e for t in range(60) for e in rule.update({1: {"entrance", "prep"}}, t)]
    assert len(events) == 1


def test_person_first_seen_inside_is_not_accused(rule):
    assert walk(rule, ("prep", 60)) == []
    assert rule.state(1) == UNKNOWN


def test_people_are_independent(rule):
    walk(rule, ("entrance", 2), ("sink", 21))
    events = [e for t in range(100, 110)
              for e in rule.update({1: {"prep"}, 2: {"entrance"} if t < 102 else {"prep"}}, t)]
    assert [e["track_id"] for e in events] == [2]
