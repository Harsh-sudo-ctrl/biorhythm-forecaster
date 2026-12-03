const express = require('express');
const { body } = require('express-validator');
const rateLimit = require('express-rate-limit');

const { signup, login, getMe } = require('../controllers/authController');
const validate = require('../middleware/validate');
const requireAuth = require('../middleware/authMiddleware');

const router = express.Router();

// Throttle signup/login attempts per IP to slow down brute-force and spam.
const authLimiter = rateLimit({
  windowMs: 15 * 60 * 1000,
  max: 20,
  standardHeaders: true,
  legacyHeaders: false,
  message: { message: 'Too many attempts. Please try again in a few minutes.' }
});

router.post(
  '/signup',
  authLimiter,
  [
    body('fullName')
      .trim()
      .isLength({ min: 2, max: 60 })
      .withMessage('Full name must be between 2 and 60 characters.'),
    body('email')
      .trim()
      .isEmail()
      .withMessage('Enter a valid email address.'),
    body('password')
      .isLength({ min: 8 })
      .withMessage('Password must be at least 8 characters.')
      .matches(/\d/)
      .withMessage('Password must include at least one number.')
      .matches(/[A-Za-z]/)
      .withMessage('Password must include at least one letter.')
  ],
  validate,
  signup
);

router.post(
  '/login',
  authLimiter,
  [
    body('email').trim().isEmail().withMessage('Enter a valid email address.'),
    body('password').notEmpty().withMessage('Password is required.')
  ],
  validate,
  login
);

router.get('/me', requireAuth, getMe);

module.exports = router;
