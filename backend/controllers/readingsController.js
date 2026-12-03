const pool = require('../config/db');

// ─────────────────────────────────────────────────────────────────────────────
// ORIGINAL ENDPOINTS — unchanged
// ─────────────────────────────────────────────────────────────────────────────

// POST /api/readings  — save one 10-second prediction epoch
exports.saveReading = async (req, res) => {
  try {
    const {
      stateLabel, stateIndex, hrBpm,
      motionG, rmssdMs, pnn50, lfHfRatio,
      stateProbabilities   // optional v2 field
    } = req.body;

    await pool.query(
      `INSERT INTO readings
         (user_id, state_label, state_index, hr_bpm, motion_g, rmssd_ms, pnn50, lf_hf_ratio, state_probabilities)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)`,
      [
        req.userId, stateLabel, stateIndex, hrBpm,
        motionG, rmssdMs, pnn50, lfHfRatio,
        stateProbabilities ? JSON.stringify(stateProbabilities) : null
      ]
    );
    return res.status(201).json({ message: 'Reading saved.' });
  } catch (err) {
    console.error('saveReading error:', err);
    return res.status(500).json({ message: 'Could not save reading.' });
  }
};

// GET /api/readings/recent  — last 20 readings for this user (original, unchanged)
exports.getRecent = async (req, res) => {
  try {
    const result = await pool.query(
      `SELECT id, recorded_at, state_label, state_index,
              hr_bpm, motion_g, rmssd_ms, pnn50, lf_hf_ratio, state_probabilities
       FROM readings
       WHERE user_id = $1
       ORDER BY recorded_at DESC
       LIMIT 20`,
      [req.userId]
    );
    return res.json({ readings: result.rows });
  } catch (err) {
    console.error('getRecent error:', err);
    return res.status(500).json({ message: 'Could not fetch readings.' });
  }
};

// POST /api/readings/sessions  — save a completed clinical scan summary (original, unchanged)
exports.saveSession = async (req, res) => {
  try {
    const {
      durationS, dominantState,
      avgHrBpm, avgRmssd, avgLfHf, readingCount,
      stateProbabilities   // optional v2 field
    } = req.body;

    await pool.query(
      `INSERT INTO sessions
         (user_id, duration_s, dominant_state, avg_hr_bpm, avg_rmssd, avg_lf_hf, reading_count, state_probabilities)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8)`,
      [
        req.userId, durationS, dominantState,
        avgHrBpm, avgRmssd, avgLfHf, readingCount,
        stateProbabilities ? JSON.stringify(stateProbabilities) : null
      ]
    );
    return res.status(201).json({ message: 'Session saved.' });
  } catch (err) {
    console.error('saveSession error:', err);
    return res.status(500).json({ message: 'Could not save session.' });
  }
};

// ─────────────────────────────────────────────────────────────────────────────
// v2 NEW ENDPOINTS
// ─────────────────────────────────────────────────────────────────────────────

// GET /api/readings/all  — all readings for this user (no 20-row cap)
//   Query param: ?limit=N  (default 1000, max 5000)
exports.getAllReadings = async (req, res) => {
  try {
    const rawLimit = parseInt(req.query.limit, 10);
    const limit = Number.isFinite(rawLimit) && rawLimit > 0
      ? Math.min(rawLimit, 5000)
      : 1000;

    const result = await pool.query(
      `SELECT id, recorded_at, state_label, state_index,
              hr_bpm, motion_g, rmssd_ms, pnn50, lf_hf_ratio, state_probabilities
       FROM readings
       WHERE user_id = $1
       ORDER BY recorded_at DESC
       LIMIT $2`,
      [req.userId, limit]
    );
    return res.json({ readings: result.rows, count: result.rowCount });
  } catch (err) {
    console.error('getAllReadings error:', err);
    return res.status(500).json({ message: 'Could not fetch readings.' });
  }
};

// GET /api/readings/sessions  — all clinical scan sessions for this user
exports.getSessions = async (req, res) => {
  try {
    const result = await pool.query(
      `SELECT id, started_at, duration_s, dominant_state,
              avg_hr_bpm, avg_rmssd, avg_lf_hf, reading_count, state_probabilities
       FROM sessions
       WHERE user_id = $1
       ORDER BY started_at DESC
       LIMIT 200`,
      [req.userId]
    );
    return res.json({ sessions: result.rows });
  } catch (err) {
    console.error('getSessions error:', err);
    return res.status(500).json({ message: 'Could not fetch sessions.' });
  }
};
