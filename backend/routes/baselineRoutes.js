const express = require('express');
const requireAuth = require('../middleware/authMiddleware');
const { getBaseline, saveBaseline } = require('../controllers/baselineController');

const router = express.Router();

// All baseline routes require a valid JWT
router.use(requireAuth);

router.get('/me', getBaseline);   // GET /api/baselines/me
router.post('/',  saveBaseline);  // POST /api/baselines

module.exports = router;
