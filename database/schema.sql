-- =====================================================================
-- RedLine Hyderabad - database schema (SQLite 3, PostgreSQL-compatible)
-- =====================================================================
-- Conventions
--   * snake_case, singular-ish table names, surrogate integer PKs where the
--     natural key is long (trip logs, reports, predictions).
--   * every child table has a FOREIGN KEY with the right ON DELETE action.
--   * every query path used by the API has a supporting index.
--   * timestamps are stored as TEXT 'YYYY-MM-DD HH:MM' (local Hyderabad time)
--     so SQLite date functions work; Postgres users can cast to timestamp.
-- =====================================================================

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------- routes
CREATE TABLE IF NOT EXISTS routes (
    route_id     TEXT PRIMARY KEY,                 -- TGSRTC route number, e.g. '219', '10H'
    route_number TEXT NOT NULL,
    name         TEXT NOT NULL,                    -- human corridor name
    start_stop   TEXT NOT NULL,
    end_stop     TEXT NOT NULL,
    type         TEXT NOT NULL                     -- City Ordinary / Metro Express / ...
);

-- ---------------------------------------------------------------- stops
CREATE TABLE IF NOT EXISTS stops (
    stop_id       TEXT PRIMARY KEY,                -- GTFS stop_id
    name          TEXT NOT NULL,
    latitude      REAL NOT NULL CHECK (latitude BETWEEN -90 AND 90),
    longitude     REAL NOT NULL CHECK (longitude BETWEEN -180 AND 180),
    area          TEXT,
    near_colleges INTEGER NOT NULL DEFAULT 0,      -- campuses within 1.5 km
    near_offices  INTEGER NOT NULL DEFAULT 0       -- office hubs within 1.5 km
);

-- ------------------------------------------------------- route_stops (sequence)
CREATE TABLE IF NOT EXISTS route_stops (
    route_id             TEXT NOT NULL REFERENCES routes(route_id) ON DELETE CASCADE,
    direction            INTEGER NOT NULL CHECK (direction IN (0, 1)),
    stop_id              TEXT NOT NULL REFERENCES stops(stop_id) ON DELETE CASCADE,
    stop_order           INTEGER NOT NULL,
    scheduled_offset_min INTEGER NOT NULL,         -- minutes after departure
    PRIMARY KEY (route_id, direction, stop_order)
);
CREATE INDEX IF NOT EXISTS idx_route_stops_stop ON route_stops(stop_id);

-- ---------------------------------------------------------------- schedules
CREATE TABLE IF NOT EXISTS schedules (
    schedule_id    TEXT PRIMARY KEY,               -- e.g. '219-0-0815'
    route_id       TEXT NOT NULL REFERENCES routes(route_id) ON DELETE CASCADE,
    direction_id   INTEGER NOT NULL CHECK (direction_id IN (0, 1)),
    departure_time TEXT NOT NULL,                  -- 'HH:MM'
    depart_min     INTEGER NOT NULL,               -- minutes after midnight
    day_type       TEXT NOT NULL DEFAULT 'daily'
);
CREATE INDEX IF NOT EXISTS idx_schedules_route ON schedules(route_id, direction_id, depart_min);

-- ---------------------------------------------------------------- weather
CREATE TABLE IF NOT EXISTS weather (
    date          TEXT NOT NULL,                   -- 'YYYY-MM-DD'
    hour          INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
    rainfall_mm   REAL NOT NULL DEFAULT 0,
    temperature_c REAL,
    condition     TEXT,
    PRIMARY KEY (date, hour)
);
CREATE INDEX IF NOT EXISTS idx_weather_date ON weather(date);

-- ---------------------------------------------------------------- events
CREATE TABLE IF NOT EXISTS events (
    event_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    date         TEXT NOT NULL,
    name         TEXT NOT NULL,
    type         TEXT NOT NULL CHECK (type IN ('holiday', 'festival', 'exam', 'event')),
    impact_level INTEGER NOT NULL CHECK (impact_level BETWEEN 0 AND 3),
    UNIQUE (date, name)
);
CREATE INDEX IF NOT EXISTS idx_events_date ON events(date);

-- ---------------------------------------------------------------- trip_logs
-- One row per (trip, stop): the scheduled vs actual arrival and the crowd seen.
CREATE TABLE IF NOT EXISTS trip_logs (
    log_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    trip_id        TEXT NOT NULL,
    route_id       TEXT NOT NULL REFERENCES routes(route_id) ON DELETE CASCADE,
    direction      INTEGER NOT NULL,
    stop_id        TEXT NOT NULL REFERENCES stops(stop_id) ON DELETE CASCADE,
    stop_order     INTEGER NOT NULL,
    date           TEXT NOT NULL,                  -- service date
    scheduled_time TEXT NOT NULL,                  -- 'YYYY-MM-DD HH:MM'
    actual_time    TEXT NOT NULL,
    delay_min      REAL NOT NULL,
    crowd_level    TEXT NOT NULL CHECK (crowd_level IN ('Empty', 'Moderate', 'Packed')),
    crowd_score    REAL NOT NULL CHECK (crowd_score BETWEEN 0 AND 100),
    hour           INTEGER NOT NULL,
    dow            INTEGER NOT NULL,               -- 0=Mon
    rainfall_mm    REAL NOT NULL DEFAULT 0,
    temperature_c  REAL,
    is_holiday     INTEGER NOT NULL DEFAULT 0,
    source         TEXT NOT NULL DEFAULT 'simulated'
                   CHECK (source IN ('simulated', 'commuter', 'official'))
);
CREATE INDEX IF NOT EXISTS idx_trip_logs_route_stop_time ON trip_logs(route_id, stop_id, scheduled_time);
CREATE INDEX IF NOT EXISTS idx_trip_logs_date          ON trip_logs(date);
CREATE INDEX IF NOT EXISTS idx_trip_logs_route_date    ON trip_logs(route_id, date);
CREATE INDEX IF NOT EXISTS idx_trip_logs_route_time    ON trip_logs(route_id, scheduled_time);
CREATE INDEX IF NOT EXISTS idx_trip_logs_hour          ON trip_logs(hour);

-- ---------------------------------------------------------------- commuter_reports
CREATE TABLE IF NOT EXISTS commuter_reports (
    report_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    route_id       TEXT NOT NULL REFERENCES routes(route_id) ON DELETE CASCADE,
    stop_id        TEXT REFERENCES stops(stop_id) ON DELETE SET NULL,
    timestamp      TEXT NOT NULL,                  -- 'YYYY-MM-DD HH:MM'
    reported_delay INTEGER NOT NULL CHECK (reported_delay BETWEEN 0 AND 180),
    reported_crowd TEXT NOT NULL CHECK (reported_crowd IN ('Empty', 'Moderate', 'Packed')),
    user_note      TEXT,
    used_in_training INTEGER NOT NULL DEFAULT 0,   -- 1 once a retrain has consumed it
    created_at     TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_reports_route_time ON commuter_reports(route_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_reports_used ON commuter_reports(used_in_training);

-- ---------------------------------------------------------------- predictions
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    route_id         TEXT NOT NULL REFERENCES routes(route_id) ON DELETE CASCADE,
    stop_id          TEXT REFERENCES stops(stop_id) ON DELETE SET NULL,
    target_time      TEXT NOT NULL,
    predicted_delay  REAL NOT NULL,
    predicted_low    REAL,
    predicted_high   REAL,
    predicted_crowd  TEXT NOT NULL,
    confidence       REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    model_version    TEXT NOT NULL,
    created_at       TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_route ON predictions(route_id, target_time);

-- ---------------------------------------------------------------- model_registry
CREATE TABLE IF NOT EXISTS model_registry (
    model_version TEXT PRIMARY KEY,                -- e.g. 'delay-xgb-v3'
    model_type    TEXT NOT NULL,
    target        TEXT NOT NULL,                   -- 'delay' or 'crowd'
    trained_on    TEXT NOT NULL,                   -- date range used
    mae           REAL,
    rmse          REAL,
    accuracy      REAL,
    f1_macro      REAL,
    n_training_rows INTEGER,
    metrics_json  TEXT,                            -- full metric payload
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

-- =====================================================================
-- Analytical views (used by /insights and the dashboard)
-- =====================================================================

-- average delay and crowding by hour of day
CREATE VIEW IF NOT EXISTS v_delay_by_hour AS
SELECT hour,
       ROUND(AVG(delay_min), 2)                        AS avg_delay,
       ROUND(AVG(crowd_score), 1)                      AS avg_crowd,
       COUNT(*)                                        AS n
FROM trip_logs GROUP BY hour;

-- weather impact: dry vs light vs heavy rain
CREATE VIEW IF NOT EXISTS v_delay_by_weather AS
SELECT CASE WHEN rainfall_mm <= 0.2 THEN 'dry'
            WHEN rainfall_mm <= 2   THEN 'light rain'
            WHEN rainfall_mm <= 8   THEN 'rain'
            ELSE 'heavy rain' END                      AS bucket,
       ROUND(AVG(delay_min), 2)                        AS avg_delay,
       ROUND(AVG(crowd_score), 1)                      AS avg_crowd,
       COUNT(*)                                        AS n
FROM trip_logs GROUP BY bucket;

-- busiest routes
CREATE VIEW IF NOT EXISTS v_route_stats AS
SELECT r.route_id, r.name, r.type,
       COUNT(*)                                        AS observations,
       ROUND(AVG(t.delay_min), 2)                      AS avg_delay,
       ROUND(AVG(t.crowd_score), 1)                    AS avg_crowd,
       ROUND(SUM(CASE WHEN t.crowd_level = 'Packed' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS packed_pct
FROM trip_logs t JOIN routes r USING (route_id)
GROUP BY r.route_id, r.name, r.type;

-- weekly heatmap: day-of-week x hour
CREATE VIEW IF NOT EXISTS v_weekly_heatmap AS
SELECT dow, hour, ROUND(AVG(delay_min), 2) AS avg_delay, ROUND(AVG(crowd_score), 1) AS avg_crowd
FROM trip_logs GROUP BY dow, hour;
