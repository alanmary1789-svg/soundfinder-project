PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT NOT NULL,
    start_sec REAL NOT NULL DEFAULT 0.0,
    end_sec REAL NOT NULL DEFAULT -1.0,
    file_size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    format TEXT NOT NULL,
    sample_rate INTEGER,
    channels INTEGER,
    duration_sec REAL,
    instrument_class TEXT,
    class_confidence REAL,
    classifier_version TEXT,
    status TEXT NOT NULL DEFAULT 'indexed',
    error_message TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(file_path, start_sec, end_sec)
);

CREATE INDEX IF NOT EXISTS idx_samples_path ON samples(file_path);
CREATE INDEX IF NOT EXISTS idx_samples_instrument ON samples(instrument_class);
CREATE INDEX IF NOT EXISTS idx_samples_status ON samples(status);

CREATE TABLE IF NOT EXISTS sample_vectors (
    sample_id INTEGER NOT NULL,
    feature_version TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector_blob BLOB NOT NULL,
    PRIMARY KEY (sample_id, feature_version),
    FOREIGN KEY (sample_id) REFERENCES samples(id) ON DELETE CASCADE
);