const express = require('express');
const requireAuth = require('../middleware/authMiddleware');
const {
  saveReading,
  getRecent,
  saveSession,
  getAllReadings,
  getSessions
} = require('../controllers/readingsController');

const router = express.Router();

// All readings routes require a valid JWT
router.use(requireAuth);

// ── Original endpoints (unchanged) ────────────────────────────────────────────
router.post('/',         saveReading);
router.get('/recent',    getRecent);
router.post('/sessions', saveSession);

// ── v2 additions ───────────────────────────────────────────────────────────────
router.get('/all',      getAllReadings);   // full history, accepts ?limit=N
router.get('/sessions', getSessions);     // GET all sessions (POST still works above)

module.exports = router;
