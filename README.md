# Bio-Rhythm Forecaster

Real-time biometric stress, affect, and cognitive-state monitoring system combining an **ESP32 wearable telemetry stream**, a **Node.js + PostgreSQL API**, a **PyTorch Hybrid CNN-Transformer** inference engine, and an interactive **Streamlit** clinical dashboard.

---

## Key Features

- **Real-Time ESP32 Telemetry (70 Hz):** Streams 6-column CSV (`Timestamp,ECG,EDA,ACC_X,ACC_Y,ACC_Z`) over USB serial (`115200` baud), sliding 60-second analysis windows every 10 seconds with motion-artifact gating (`>= 0.04 G`).
- **Multi-Generation ML Inference with Graceful Fallback:**
  1. **v4 Hybrid CNN-Transformer (`bio_dl_model_v4_hybrid.pt`):** Fuses calibrated 3-channel raw signals (`[1, 3, 4200]`) with 12 hand-crafted physiological features (`bio_feat_scaler_v4.pkl`, `bio_meta_v4.pkl`), requiring a 60-second per-subject resting calibration (`calibrate_subject()`).
  2. **v3 PyTorch Self-Attention (`bio_dl_model.pt`):** TorchScript tabular attention network over 22 engineered features (`bio_scaler_v3.pkl`).
  3. **v2 Stacking Ensemble (`train_model.py`):** Random Forest + LightGBM + RBF SVM → Logistic Regression meta-learner trained with LOSO cross-validation on WESAD.
  4. **v1 XGBoost Fallback (`wesad_xgboost.json`):** Original 17-feature baseline (`wesad_scaler.pkl`).
- **5-Page Interactive Dashboard (`app.py`):**
  - **Live Monitor:** Real-time waveforms, HR, RMSSD, pNN50, LF/HF, 4-class confidence bar, and green/amber/red personal baseline indicators.
  - **My History:** Full reading table, trend charts (state distribution, HR, RMSSD), automated natural-language insights, expandable clinical scan summaries, and CSV export.
  - **Interventions:** Guided breathing exercises (*Box Breathing 4-4-4-4*, *4-7-8*, *Physiological Sigh*, *Resonance Breathing 5.5s*) with timed animations and offline Web Speech API voice cues.
  - **Clinical Report:** 4-page dark-themed PDF report generated via `matplotlib.backends.backend_pdf.PdfPages` (patient summary, PPG/EDA waveforms, LF/HF HRV spectrum + state probabilities, and automated clinical interpretation).
  - **Settings:** Persistent local preferences (`COM` port, default breathing technique, PDF patient name) and personal baseline status.
- **Personal Baselines & Auth (`backend/`):** JWT-authenticated Express REST API backed by PostgreSQL (`users`, `readings`, `sessions`, `user_baselines`) storing 4-class `state_probabilities` (`JSONB`) and computing user-specific baselines after ≥5 sessions.

---

## Project Structure

```text
biorhythm-full/
├── app.py                        # Streamlit 5-page dashboard & inference pipeline
├── train_model.py                # Standalone LOSO stacking ensemble trainer (WESAD)
├── requirements.txt              # Python dependencies
├── CHANGES.md                    # Detailed v2 upgrade changelog
├── bio_dl_model_v4_hybrid.pt     # Compiled TorchScript v4 Hybrid CNN-Transformer
├── bio_feat_scaler_v4.pkl        # StandardScaler for v4 12-feature branch
├── bio_meta_v4.pkl               # v4 shape & calibration metadata
├── bio_dl_model.pt               # Compiled TorchScript v3 Self-Attention model
├── bio_scaler_v3.pkl             # StandardScaler for v3 22-feature model
├── wesad_xgboost.json            # Fallback v1 XGBoost model (17 features)
├── wesad_scaler.pkl              # Fallback v1 StandardScaler
├── backend/
│   ├── server.js                 # Express server (port 5000)
│   ├── package.json              # Node.js dependencies
│   ├── .env.example              # Environment variable template
│   ├── config/                   # PostgreSQL connection pool
│   ├── controllers/              # Auth, readings/sessions, and baseline logic
│   ├── middleware/               # JWT auth & request validation
│   ├── routes/                   # /api/auth, /api/readings, /api/baselines
│   └── sql/schema.sql            # PostgreSQL schema (idempotent)
└── frontend/                     # Static HTML/CSS/JS auth portal
```

---

## Setup & Running Locally

### 1. Database Setup (PostgreSQL)
Create a database named `biorhythm_auth` and apply the schema:
```bash
psql -U postgres -d biorhythm_auth -f backend/sql/schema.sql
```

### 2. Configure & Start the Backend (`port 5000`)
```bash
cd backend
cp .env.example .env
# Edit .env with your PostgreSQL credentials and a random JWT_SECRET
npm install
npm start
```

### 3. Install Python Dependencies & Launch Dashboard (`port 8501`)
From the project root (`biorhythm-full/`):
```bash
pip install -r requirements.txt
streamlit run app.py
```

### 4. (Optional) Retrain Stacking Ensemble on WESAD
```bash
python train_model.py --wesad_path /path/to/WESAD
```
Generates `stacking_model.pkl` and `wesad_scaler_v2.pkl` with full Leave-One-Subject-Out (LOSO) evaluation.

---

## Hardware Serial Specification

- **Baud Rate:** `115200`
- **Sampling Rate:** `70 Hz`
- **CSV Format:** `Timestamp,ECG,EDA,ACC_X,ACC_Y,ACC_Z` *(Note: `ECG` carries PPG telemetry for backward compatibility).*
