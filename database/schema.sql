-- =============================================================
-- Smart Face Recognition Attendance System — Database Schema
-- =============================================================
-- Design notes:
--   * students          : one row per registered person
--   * face_embeddings   : many-to-one with students (5-10 embeddings each)
--   * attendance        : one row per (student, date) — duplicates blocked
--                          at the schema level via a UNIQUE constraint.
-- =============================================================

PRAGMA foreign_keys = ON;  -- SQLite disables FK enforcement by default

CREATE TABLE IF NOT EXISTS students (
    student_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_number  TEXT NOT NULL UNIQUE,
    name         TEXT NOT NULL,
    department   TEXT NOT NULL,
    created_at   TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    embedding_id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id   INTEGER NOT NULL,
    embedding    BLOB NOT NULL,        -- float32 numpy array, serialized via .tobytes()
    embedding_dim INTEGER NOT NULL,    -- vector length, stored to safely deserialize later
    created_at   TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS attendance (
    attendance_id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id    INTEGER NOT NULL,
    date          TEXT NOT NULL,       -- 'YYYY-MM-DD'
    time          TEXT NOT NULL,       -- 'HH:MM:SS'
    status        TEXT NOT NULL DEFAULT 'Present',
    FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE,
    UNIQUE (student_id, date)          -- <-- the actual duplicate-prevention guarantee
);

-- Helpful indexes for lookups we'll do often
CREATE INDEX IF NOT EXISTS idx_embeddings_student ON face_embeddings (student_id);
CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance (date);
CREATE INDEX IF NOT EXISTS idx_attendance_student ON attendance (student_id);
