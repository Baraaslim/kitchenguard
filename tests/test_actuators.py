"""Tests for the entrance light and ventilation fan rules."""

from kitchenguard.actuators import Actuators, VentFan, entrance_light

FULL = {"head": "present", "body": "present", "hands": "present"}


def test_light_is_off_when_nobody_is_at_the_entrance():
    assert entrance_light([]) == "off"


def test_light_is_ok_only_with_every_item():
    assert entrance_light([FULL]) == "ok"
    assert entrance_light([{**FULL, "hands": "unknown"}]) == "off"


def test_one_person_without_an_item_is_enough_for_missing():
    assert entrance_light([FULL, {**FULL, "head": "missing"}]) == "missing"


def test_fan_stays_on_until_the_zone_was_empty_long_enough():
    fan = VentFan(off_delay_s=60)
    assert fan.update(False, 0) == "off"
    assert fan.update(True, 10) == "on"
    assert fan.update(False, 69) == "on"
    assert fan.update(True, 69.5) == "on"   # someone came back: the wait starts again
    assert fan.update(False, 129) == "on"
    assert fan.update(False, 130) == "off"


def test_commands_are_sent_only_when_they_change():
    sent = []
    actuators = Actuators(lambda name, state: sent.append((name, state)))
    for state in ("off", "off", "missing", "missing", "ok"):
        actuators.set("entrance_light", state)
    assert [state for _, state in sent] == ["off", "missing", "ok"]
