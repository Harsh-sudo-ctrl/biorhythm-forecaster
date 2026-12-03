# CHANGES.md — Bio-Rhythm Forecaster v2.0

Complete change log for the developer reviewing the diff. Every file that was modified or created is listed, with a description of what changed and why.

---

## New Files Created

### `train_model.py`
**Purpose:** Standalone retraining script for the stacking ensemble ML model.

- Loads WESAD dataset from a configurable `--wesad_path` argument
- Downsamples chest signals from 700 Hz → 70 Hz (via `scipy.signal.decimate`) to match the ESP32 device's output rate
- Extracts an **extended 22-feature vector** per 60-second window:
  - Features [0–16]: original 17 features, identical to those used by `wesad_xgboost.json`
  - Feature [17]: PPG theta band power (4–8 Hz) — tracks 3rd–4th cardiac harmonics
  - Feature [18]: PPG alpha band power (8–13 Hz) — correlates with relaxation
  - Feature [19]: Phasic/tonic EDA energy ratio — distinguishes sympathetic bursts from baseline EDA level
  - Feature [20]: HR slope over the 60-second window (bpm/s) — rising vs falling HR
  - Feature [21]: RR interval kurtosis — captures irregular cardiac rhythm patterns
- Trains a `StackingClassifier` (Random Forest 300 trees + LightGBM 300 estimators + SVM RBF → Logistic Regression meta-learner) using sklearn's built-in 5-fold inner CV for OOF generation
- `compute_sample_weight('balanced')` applied to all three base learners
- Runs full **LOSO cross-validation** and prints per-class F1 scores and overall accuracy before training the final model
- Saves:
  - `stacking_model.pkl` — final model fitted on all subjects
  - `wesad_scaler_v2.pkl` — StandardScaler fitted on all subjects
- Usage: `python train_model.py --wesad_path /path/to/WESAD`

---

### `backend/controllers/baselineController.js`
**Purpose:** New controller for personal baseline endpoints.

- `GET /api/baselines/me` → returns the user's stored baseline (or `null` if not established)
- `POST /api/baselines` → upserts `user_id, avg_rmssd, avg_lf_hf, avg_hr_bpm, session_count` using PostgreSQL `ON CONFLICT DO UPDATE`

---

### `backend/routes/baselineRoutes.js`
**Purpose:** Express router for `/api/baselines`.

- Routes `GET /me` and `POST /` to the baseline controller
- All routes require JWT via `authMiddleware`

---

## Modified Files

### `backend/sql/schema.sql`
**What changed:** Added three SQL statements at the end of the file. All use `IF NOT EXISTS` / `IF NOT EXISTS` guards so the file remains safe to re-run on an existing database.

```sql
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS state_probabilities JSONB;
ALTER TABLE readings ADD COLUMN IF NOT EXISTS state_probabilities JSONB;
CREATE TABLE IF NOT EXISTS user_baselines ( ... );
```

- `state_probabilities` on both `readings` and `sessions` stores the model's 4-class confidence scores as JSON
- `user_baselines` stores each user's personalised average RMSSD, LF/HF, and HR, computed after ≥5 sessions

**Nothing removed.** All original `CREATE TABLE IF NOT EXISTS` statements are unchanged.

---

### `backend/controllers/readingsController.js`
**What changed:**

- `saveReading` — now also accepts the optional `stateProbabilities` field and stores it in the `state_probabilities` JSONB column. Backward compatible: if the field is absent, `NULL` is stored.
- `saveSession` — same optional `stateProbabilities` support added.
- `getRecent` — **unchanged** (still returns last 20 rows).
- `getAllReadings` — **new function** — returns all readings for the user, no 20-row cap, with an optional `?limit=N` query parameter (default 1000, max 5000).
- `getSessions` — **new function** — returns all clinical scan sessions for the user (up to 200).

---

### `backend/routes/readingsRoutes.js`
**What changed:** Added two new routes:

```js
router.get('/all',      getAllReadings);   // full history
router.get('/sessions', getSessions);     // GET all sessions
```

All original routes (`POST /`, `GET /recent`, `POST /sessions`) are **unchanged**.

---

### `backend/server.js`
**What changed:** Added one line to wire in the new baseline routes:

```js
const baselineRoutes = require('./routes/baselineRoutes');
app.use('/api/baselines', baselineRoutes);
```

Everything else is **unchanged**.

---

### `requirements.txt`
**What changed:** Added `lightgbm>=4.0`.

- Required by `train_model.py` at training time
- Also required at inference time in `app.py` when `stacking_model.pkl` is loaded (LightGBM must be importable to unpickle the `LGBMClassifier` inside the StackingClassifier)
- All original dependencies unchanged

---

### `app.py` (complete rewrite)
This is the largest change. The full file was rewritten. Key preserved elements and new additions:

**Preserved exactly (do not break):**
- Serial port opening: `serial.Serial(com_port, 115200, timeout=1)`
- CSV parsing: 6-value split, columns `['Time','ECG','EDA','ACC_X','ACC_Y','ACC_Z']`
- `WINDOW = 4200`, `SLIDE = 700`, `SCAN_INTERVALS = 12`
- `extract_features(df)` — original 17-feature function, unchanged code
- `hrv_bands()`, `eda_decompose()` — unchanged
- All `api_save_reading()`, `api_save_session()` calls — payloads unchanged (extra `stateProbabilities` key added optionally)
- Motion threshold `>= 0.04` G for pausing predictions
- `api_login()` — unchanged
- JWT token management — unchanged
- Login screen HTML — unchanged

**New additions:**

1. **Graceful model loading** — `load_models()` returns `(model, scaler, USE_EXTENDED: bool)`. Tries `stacking_model.pkl` + `wesad_scaler_v2.pkl` first; falls back to `wesad_xgboost.json` + `wesad_scaler.pkl` if either file is missing. `do_extract(df)` dispatches to `extract_features_extended()` or `extract_features()` accordingly.

2. **`extract_features_extended(df)`** — 22-feature extraction. First 17 features are byte-for-byte identical to `extract_features()`. New features: PPG theta/alpha band power, phasic/tonic EDA energy ratio, HR slope, RR kurtosis.

3. **`predict_with_proba(feats_scaled)`** — wraps both XGBoost and StackingClassifier, always returns `(class_idx, probs[4])`.

4. **`pdf_report_full()`** — 4-page dark-themed clinical PDF using `matplotlib.backends.backend_pdf.PdfPages`:
   - Page 1: Patient name, date/time, predicted state, metrics table, confidence bar
   - Page 2: PPG + EDA waveforms with tonic EDA overlay
   - Page 3: HRV power spectrum (LF/HF coloured fill) + state probability bar chart
   - Page 4: Auto-generated clinical interpretation paragraph + recommendations

5. **5-page sidebar navigation** via `st.sidebar.radio` with `st.session_state.page`. Mode/COM/Start controls only rendered when Live Monitor page is selected.

6. **Live Monitor enhancements:**
   - 60-second confidence stacked bar (updates every 10 s)
   - Green/amber/red baseline indicators on RMSSD card
   - After clinical scan completes: auto-update personal baseline (≥5 sessions), auto-select breathing technique, store `st.session_state.last_scan`

7. **My History page:** full readings table, 3 chart tabs (state pie, HR trend, RMSSD trend), auto-generated text insights (time-of-day stress pattern, 7-day RMSSD trend, dominant state, best TOD), clinical session expandable cards, CSV download.

8. **Interventions page:** 4 breathing techniques (Box, 4-7-8, Physiological Sigh, Resonance) each rendered as a self-contained HTML component with requestAnimationFrame circle animation (ease-in-out sine easing, precise per-phase timing), Web Speech API voice cues, start/pause/mute controls, and a science paragraph. Auto-selects Box Breathing when coming from a Stressed clinical scan.

9. **Clinical Report page:** download button for the last generated PDF (stored in `st.session_state.last_pdf`), plus scrollable session history cards.

10. **Settings page:** COM port, preferred breathing technique, PDF name — persisted to `user_config.json`. Personal baseline display. Model/version info.

11. **`api_get_all_readings()`**, **`api_get_sessions()`**, **`api_get_baseline()`**, **`api_save_baseline()`** — new API helper functions.

12. **`load_config()` / `save_config()`** — read/write `user_config.json` in the app directory.

---

## Files NOT Changed

| File | Reason |
|------|--------|
| `backend/controllers/authController.js` | Auth logic unchanged |
| `backend/routes/authRoutes.js` | Auth routes unchanged |
| `backend/middleware/authMiddleware.js` | JWT verification unchanged |
| `backend/middleware/validate.js` | Input validation unchanged |
| `backend/config/db.js` | PostgreSQL pool config unchanged |
| `backend/package.json` | No new Node.js packages needed |
| `backend/.env` / `.env.example` | No new environment variables |
| `wesad_xgboost.json` | Original model preserved for fallback |
| `wesad_scaler.pkl` | Original scaler preserved for fallback |
| `frontend/` | Web login UI unchanged |
| `.gitignore` | Unchanged |

---

## Upgrade Instructions

### 1. Database migration (run once)
```bash
psql -U postgres -d biorhythm_auth -f backend/sql/schema.sql
```
Safe to run on an existing database — all statements use `IF NOT EXISTS` guards.

### 2. Install new Python dependency
```bash
pip install lightgbm>=4.0
```
Or reinstall from requirements: `pip install -r requirements.txt`

### 3. Train the new model (optional — app works without it)
```bash
python train_model.py --wesad_path /path/to/WESAD --output_dir .
```
This creates `stacking_model.pkl` and `wesad_scaler_v2.pkl` in the current directory.
The app automatically detects and uses these files on next startup.

### 4. Restart the backend
```bash
cd backend && npm start
```

### 5. Restart Streamlit
```bash
streamlit run app.py
```

If `stacking_model.pkl` is present → app uses 22-feature stacking ensemble.
If not → app falls back to original XGBoost, zero disruption for existing users.
