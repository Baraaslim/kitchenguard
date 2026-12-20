-- TimescaleDB tables and hypertables. Runs once, when the database is first created.
-- A hypertable looks like a normal table but is stored in time slices ("chunks"),
-- so a query for the last hour does not have to search through last month.

CREATE EXTENSION IF NOT EXISTS timescaledb;

-- One row per second per camera.
CREATE TABLE metrics (
    ts           TIMESTAMPTZ NOT NULL,  -- when the frame was captured
    site         TEXT NOT NULL,
    camera       TEXT NOT NULL,
    people       INTEGER NOT NULL,
    fps          REAL,
    inference_ms REAL,
    ppe_compliance_pct REAL,            -- filled from the PPE step
    received_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
SELECT create_hypertable('metrics', by_range('ts'));

-- One row per second per zone.
CREATE TABLE zone_occupancy (
    ts     TIMESTAMPTZ NOT NULL,
    site   TEXT NOT NULL,
    camera TEXT NOT NULL,
    zone   TEXT NOT NULL,
    people INTEGER NOT NULL
);
SELECT create_hypertable('zone_occupancy', by_range('ts'));

-- One row per thing that happened.
CREATE TABLE events (
    ts           TIMESTAMPTZ NOT NULL,
    event_id     UUID NOT NULL,
    site         TEXT NOT NULL,
    camera       TEXT NOT NULL,         -- the camera or device that sent it
    type         TEXT NOT NULL,
    track_id     INTEGER,               -- anonymous, restarts with the edge app
    zone         TEXT,
    dwell_s      REAL,
    snapshot_key TEXT,                  -- image name in MinIO, filled from the snapshot step
    details      JSONB NOT NULL DEFAULT '{}',  -- any other fields of the event
    received_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (event_id, ts)          -- a message delivered twice is stored once
);
SELECT create_hypertable('events', by_range('ts'));
CREATE INDEX ON events (type, ts DESC);

-- Fridge temperature from the ESP32.
CREATE TABLE fridge_telemetry (
    ts            TIMESTAMPTZ NOT NULL,
    site          TEXT NOT NULL,
    device        TEXT NOT NULL,
    temperature_c REAL NOT NULL,
    rssi          INTEGER,               -- Wi-Fi signal in dBm, closer to 0 is better
    uptime_s      INTEGER,               -- falls back to 0 when the ESP32 restarts
    received_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
SELECT create_hypertable('fridge_telemetry', by_range('ts'));

-- "online" or "offline", one row per change.
CREATE TABLE node_status (
    ts     TIMESTAMPTZ NOT NULL,
    site   TEXT NOT NULL,
    device TEXT NOT NULL,
    status TEXT NOT NULL
);
SELECT create_hypertable('node_status', by_range('ts'));

-- Every command to the light and fan, and the ESP32's answer that it switched.
CREATE TABLE actuator_log (
    ts          TIMESTAMPTZ NOT NULL,
    site        TEXT NOT NULL,
    actuator    TEXT NOT NULL,           -- "entrance_light" or "vent_fan"
    state       TEXT NOT NULL,
    stage       TEXT NOT NULL,           -- "command" from the edge app, "applied" by the ESP32
    received_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
SELECT create_hypertable('actuator_log', by_range('ts'));

-- Grafana only needs to read, so its login cannot change or delete anything.
\getenv grafana_password GRAFANA_DB_PASSWORD
CREATE ROLE grafana_reader LOGIN PASSWORD :'grafana_password';
GRANT SELECT ON ALL TABLES IN SCHEMA public TO grafana_reader;
