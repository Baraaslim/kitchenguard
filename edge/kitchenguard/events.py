"""Schemas for the event and metric messages."""

import uuid
from datetime import datetime, timezone


def iso_utc(seconds):
    """Seconds since 1970 -> '2026-12-19T10:15:30.123Z'."""
    moment = datetime.fromtimestamp(seconds, tz=timezone.utc)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def make_event(event, site, camera):
    """Add the fields every event needs. event_id lets the database spot duplicates."""
    return {**event, "ts": iso_utc(event["ts"]), "event_id": str(uuid.uuid4()),
            "site": site, "camera": camera}


def make_metrics(timestamp, site, camera, people, fps, inference_ms, occupancy,
                 ppe_compliance_pct=None):
    """The once-per-second status message."""
    return {"ts": iso_utc(timestamp), "site": site, "camera": camera, "people": people,
            "fps": round(fps, 1), "inference_ms": round(inference_ms, 1), "occupancy": occupancy,
            "ppe_compliance_pct": ppe_compliance_pct}
