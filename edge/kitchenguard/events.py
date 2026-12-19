"""Schemas for the event and metric messages."""

from datetime import datetime, timezone


def iso_utc(seconds):
    """Seconds since 1970 -> '2026-12-19T10:15:30.123Z'."""
    moment = datetime.fromtimestamp(seconds, tz=timezone.utc)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def make_event(event, site, camera):
    """Add the fields every message must have: UTC time, site and camera."""
    return {**event, "ts": iso_utc(event["ts"]), "site": site, "camera": camera}
