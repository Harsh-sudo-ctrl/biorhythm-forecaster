-- Biorhythm Forecaster — Full schema (PostgreSQL)
-- Run this once: psql -U postgres -d biorhythm_auth -f sql/schema.sql
-- Safe to re-run (all CREATE IF NOT EXISTS / ALTER IF NOT EXISTS).

-- ─────────────────────────────────────────────────────────────────────────────
-- ORIGINAL TABLES (unchanged — do not modify column names)
-- ─────────────────────────────────────────────────────────────────────────────

-- Users
CREATE TABLE IF NOT EXISTS users (
  id            SERIAL PRIMARY KEY,
  full_name     VARCHAR(100)  NOT NULL,
  email         VARCHAR(255)  NOT NULL UNIQUE,
  password_hash VARCHAR(255)  NOT NULL,
  created_at    TIMESTAMP     NOT NULL DEFAULT NOW(),
  last_login    TIMESTAMP     NULL
);
CREATE INDEX IF NOT EXISTS idx_users_email ON users (email);

-- One row per 10-second prediction epoch
CREATE TABLE IF NOT EXISTS readings (
  id          SERIAL PRIMARY KEY,
  user_id     INT           NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  recorded_at TIMESTAMP     NOT NULL DEFAULT NOW(),
  state_label VARCHAR(60)   NOT NULL,   -- e.g. "Stressed (High Load)"
  state_index SMALLINT      NOT NULL,   -- 0 Baseline 1 Stress 2 Amusement 3 Meditation
  hr_bpm      SMALLINT,
  motion_g    NUMERIC(6,4),
  rmssd_ms    NUMERIC(8,4),
  pnn50       NUMERIC(6,2),
  lf_hf_ratio NUMERIC(8,4)
);
CREATE INDEX IF NOT EXISTS idx_readings_user ON readings (user_id, recorded_at DESC);

-- One row per completed clinical scan (summary)
CREATE TABLE IF NOT EXISTS sessions (
  id              SERIAL PRIMARY KEY,
  user_id         INT         NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  started_at      TIMESTAMP   NOT NULL DEFAULT NOW(),
  duration_s      SMALLINT    NOT NULL,  -- actual seconds recorded
  dominant_state  VARCHAR(60) NOT NULL,
  avg_hr_bpm      NUMERIC(5,1),
  avg_rmssd       NUMERIC(8,4),
  avg_lf_hf       NUMERIC(8,4),
  reading_count   SMALLINT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions (user_id, started_at DESC);

-- ─────────────────────────────────────────────────────────────────────────────
-- v2 ADDITIONS — safe to run on existing database
-- ─────────────────────────────────────────────────────────────────────────────

-- Store model confidence scores as JSON on each row
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS state_probabilities JSONB;
ALTER TABLE readings ADD COLUMN IF NOT EXISTS state_probabilities JSONB;

-- Personal baseline per user (upserted after each completed session set)
CREATE TABLE IF NOT EXISTS user_baselines (
  user_id       INT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
  avg_rmssd     NUMERIC(8,4),
  avg_lf_hf     NUMERIC(8,4),
  avg_hr_bpm    NUMERIC(5,1),
  computed_at   TIMESTAMP NOT NULL DEFAULT NOW(),
  session_count SMALLINT  NOT NULL DEFAULT 0
);
