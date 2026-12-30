CREATE TABLE sessions (
    id TEXT PRIMARY KEY, project TEXT NOT NULL, environment TEXT NOT NULL,
    created INTEGER NOT NULL CHECK(typeof(created) = 'integer' AND created >= 0),
    updated INTEGER NOT NULL CHECK(typeof(updated) = 'integer' AND updated >= 0)
);
CREATE TABLE turns (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions ON DELETE CASCADE,
    number INTEGER NOT NULL CHECK(typeof(number) = 'integer' AND number > 0),
    request TEXT NOT NULL, model TEXT, state TEXT NOT NULL,
    cancel_requested INTEGER NOT NULL CHECK(typeof(cancel_requested) = 'integer' AND cancel_requested IN (0, 1)),
    error TEXT,
    started INTEGER NOT NULL CHECK(typeof(started) = 'integer' AND started >= 0),
    ended INTEGER CHECK(ended IS NULL OR (typeof(ended) = 'integer' AND ended >= 0)),
    UNIQUE(session_id, number)
);
CREATE TABLE steps (
    id TEXT PRIMARY KEY, turn_id TEXT NOT NULL REFERENCES turns ON DELETE CASCADE,
    number INTEGER NOT NULL CHECK(typeof(number) = 'integer' AND number > 0),
    state TEXT NOT NULL, name TEXT, arguments TEXT,
    result TEXT, tool_call_id TEXT,
    input_count INTEGER NOT NULL CHECK(typeof(input_count) = 'integer' AND input_count >= 0),
    format_retries INTEGER NOT NULL CHECK(typeof(format_retries) = 'integer' AND format_retries BETWEEN 0 AND 2),
    connection_retries INTEGER NOT NULL CHECK(typeof(connection_retries) = 'integer' AND connection_retries >= 0),
    feedback TEXT,
    started INTEGER NOT NULL CHECK(typeof(started) = 'integer' AND started >= 0),
    ended INTEGER CHECK(ended IS NULL OR (typeof(ended) = 'integer' AND ended >= 0)),
    UNIQUE(turn_id, number)
);
CREATE TABLE inputs (
    turn_id TEXT NOT NULL REFERENCES turns ON DELETE CASCADE,
    number INTEGER NOT NULL CHECK(typeof(number) = 'integer' AND number > 0),
    step_id TEXT REFERENCES steps ON DELETE CASCADE, kind TEXT NOT NULL,
    text TEXT NOT NULL,
    received INTEGER NOT NULL CHECK(typeof(received) = 'integer' AND received >= 0),
    PRIMARY KEY(turn_id, number)
);
CREATE UNIQUE INDEX one_answer ON inputs(step_id) WHERE kind = 'answer';
CREATE TABLE events (
    session_id TEXT NOT NULL REFERENCES sessions ON DELETE CASCADE,
    number INTEGER NOT NULL CHECK(typeof(number) = 'integer' AND number > 0),
    turn_id TEXT NOT NULL REFERENCES turns ON DELETE CASCADE, step_id TEXT REFERENCES steps ON DELETE CASCADE,
    event TEXT NOT NULL,
    recorded INTEGER NOT NULL CHECK(typeof(recorded) = 'integer' AND recorded >= 0),
    duration_ns INTEGER CHECK(duration_ns IS NULL OR (typeof(duration_ns) = 'integer' AND duration_ns >= 0)),
    details TEXT NOT NULL,
    PRIMARY KEY(session_id, number)
);
PRAGMA user_version = 1;
