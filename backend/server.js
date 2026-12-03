require('dotenv').config();

const express = require('express');
const cors    = require('cors');
const helmet  = require('helmet');
const path    = require('path');

const authRoutes     = require('./routes/authRoutes');
const readingsRoutes = require('./routes/readingsRoutes');
const baselineRoutes = require('./routes/baselineRoutes');   // v2

const app  = express();
const PORT = process.env.PORT || 5000;

app.use(helmet({ contentSecurityPolicy: false }));
app.use(cors());
app.use(express.json());

// --- API routes ---
app.use('/api/auth',      authRoutes);
app.use('/api/readings',  readingsRoutes);
app.use('/api/baselines', baselineRoutes);   // v2

app.get('/api/health', (req, res) => res.json({ status: 'ok' }));

// --- Serve the frontend from the same server ---
const frontendPath = path.join(__dirname, '..', 'frontend');
app.use(express.static(frontendPath));

app.get('*', (req, res, next) => {
  if (req.path.startsWith('/api/')) return next();
  res.sendFile(path.join(frontendPath, 'login.html'));
});

app.use((err, req, res, next) => {
  console.error('Unhandled error:', err);
  res.status(500).json({ message: 'Unexpected server error.' });
});

app.listen(PORT, () => {
  console.log(`Biorhythm Forecaster server running on port ${PORT}`);
});
