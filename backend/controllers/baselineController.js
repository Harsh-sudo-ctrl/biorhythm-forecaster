const pool = require('../config/db');

// GET /api/baselines/me  — retrieve this user's personal baseline
exports.getBaseline = async (req, res) => {
  try {
    const result = await pool.query(
      `SELECT user_id, avg_rmssd, avg_lf_hf, avg_hr_bpm, computed_at, session_count
       FROM user_baselines
       WHERE user_id = $1`,
      [req.userId]
    );

    if (result.rows.length === 0) {
      return res.json({ baseline: null });
    }
    return res.json({ baseline: result.rows[0] });
  } catch (err) {
    console.error('getBaseline error:', err);
    return res.status(500).json({ message: 'Could not fetch baseline.' });
  }
};

// POST /api/baselines  — upsert this user's personal baseline
//   Body: { avgRmssd, avgLfHf, avgHrBpm, sessionCount }
exports.saveBaseline = async (req, res) => {
  try {
    const { avgRmssd, avgLfHf, avgHrBpm, sessionCount } = req.body;

    await pool.query(
      `INSERT INTO user_baselines (user_id, avg_rmssd, avg_lf_hf, avg_hr_bpm, session_count, computed_at)
       VALUES ($1, $2, $3, $4, $5, NOW())
       ON CONFLICT (user_id) DO UPDATE
         SET avg_rmssd     = EXCLUDED.avg_rmssd,
             avg_lf_hf     = EXCLUDED.avg_lf_hf,
             avg_hr_bpm    = EXCLUDED.avg_hr_bpm,
             session_count = EXCLUDED.session_count,
             computed_at   = NOW()`,
      [req.userId, avgRmssd, avgLfHf, avgHrBpm, sessionCount]
    );

    return res.status(200).json({ message: 'Baseline saved.' });
  } catch (err) {
    console.error('saveBaseline error:', err);
    return res.status(500).json({ message: 'Could not save baseline.' });
  }
};
