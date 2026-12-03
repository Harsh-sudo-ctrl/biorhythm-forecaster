"""
Bio-Rhythm Forecaster — Enhanced Dashboard v2
==============================================
Pages  : Live Monitor | My History | Interventions | Clinical Report | Settings
Model  : Tries stacking_model.pkl first; falls back to wesad_xgboost.json
Serial : ESP32 at 115200 baud — CSV format: Timestamp,ECG,EDA,ACC_X,ACC_Y,ACC_Z
         (ECG column is PPG — kept for backward compatibility, do NOT rename)
"""

import streamlit as st
import streamlit.components.v1 as components
import serial
import pandas as pd
import numpy as np
import xgboost as xgb
import torch
import joblib
import requests
import time
import io
import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from collections import deque, Counter
from scipy.interpolate import interp1d
from scipy.signal import welch, butter, filtfilt, find_peaks
from scipy.stats import skew, kurtosis

try:
    import lightgbm  # needed at import time when stacking_model.pkl is loaded
except ImportError:
    pass  # graceful — only XGBoost fallback will be used

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bio-Rhythm Forecaster",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background:#0a0e14; }
[data-testid="stSidebar"]          { background:#121826; border-right:1px solid rgba(255,255,255,.07); }
section.main > div                 { padding-top: 1.2rem; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; font-weight:500; }

.bf-card {
    background:linear-gradient(145deg,#121826,#0e1520);
    border:1px solid rgba(255,255,255,.07); border-radius:14px;
    padding:20px 22px; text-align:center; margin-bottom:8px;
}
.bf-card .label { font-size:10px; text-transform:uppercase; letter-spacing:.1em; color:#a8b3c7; margin-bottom:6px; }
.bf-card .value { font-family:'JetBrains Mono',monospace; font-size:2rem; font-weight:600; margin:0; line-height:1; }
.bf-card .unit  { font-size:11px; color:#a8b3c7; }

.indicator-row { display:flex; align-items:center; gap:8px; justify-content:center; margin-top:6px; }
.dot-green  { width:10px; height:10px; border-radius:50%; background:#4caf50; flex-shrink:0; }
.dot-amber  { width:10px; height:10px; border-radius:50%; background:#ff9800; flex-shrink:0; }
.dot-red    { width:10px; height:10px; border-radius:50%; background:#f44336; flex-shrink:0; }
.indicator-label { font-size:10px; color:#a8b3c7; }

.motion-alert {
    background:linear-gradient(90deg,#3d0000,#660000,#3d0000);
    border:1px solid #ff4444; border-radius:10px; padding:14px 20px;
    text-align:center; color:#ffbbbb; font-weight:600; font-size:15px;
    animation:flash 1.2s ease-in-out infinite;
}
@keyframes flash { 0%,100%{opacity:.85} 50%{opacity:1} }

.conf-bar-wrap { margin:10px 0 4px; }
.conf-bar-wrap .cb-label { font-size:10px; text-transform:uppercase; letter-spacing:.08em; color:#a8b3c7; margin-bottom:6px; }
.conf-bar { display:flex; height:20px; border-radius:6px; overflow:hidden; width:100%; }
.conf-bar div { display:flex; align-items:center; justify-content:center;
                font-size:10px; font-family:'JetBrains Mono',monospace; color:rgba(0,0,0,.75); font-weight:600; }

.readings-table { width:100%; border-collapse:collapse; font-size:13px; }
.readings-table th { font-size:10px; text-transform:uppercase; letter-spacing:.08em;
    color:#a8b3c7; padding:10px 12px; border-bottom:1px solid rgba(255,255,255,.07); text-align:left; }
.readings-table td { padding:8px 12px; border-bottom:1px solid rgba(255,255,255,.04);
    font-family:'JetBrains Mono',monospace; font-size:12px; }

.session-card {
    background:#121826; border:1px solid rgba(255,255,255,.07);
    border-radius:12px; padding:16px 18px; margin-bottom:8px;
}
.insight-card {
    background:linear-gradient(135deg,#0e1a2e,#0a0e14);
    border:1px solid rgba(76,224,210,.2); border-radius:12px;
    padding:16px 20px; margin-bottom:10px;
}
.insight-card p { color:#c8d4e8; font-size:13px; line-height:1.7; margin:0; }

.login-wrap { max-width:380px; margin:80px auto 0; background:#121826;
    border:1px solid rgba(255,255,255,.07); border-radius:20px; padding:40px 34px; }
.login-wrap h2 { margin:0 0 6px; font-size:22px; }
.login-wrap p  { color:#a8b3c7; font-size:13px; margin:0 0 24px; }

.page-header { display:flex; align-items:center; gap:12px; margin-bottom:4px; }
</style>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
BACKEND        = "http://localhost:5000"
LABELS         = ['Baseline (Relaxed)', 'Stressed (High Load)', 'Amusement (Aroused)', 'Meditation (Deep Rest)']
COLORS         = ['#4ce0d2', '#ff6b6b', '#f2b84b', '#7c6ff0']
WINDOW         = 4200    # 60 s × 70 Hz
SLIDE          = 700     # 10 s × 70 Hz
SCAN_INTERVALS = 12      # 12 × 10 s = exactly 2 minutes
CONFIG_FILE    = "user_config.json"

# ── Config helpers ─────────────────────────────────────────────────────────────
def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def save_config(cfg):
    try:
        with open(CONFIG_FILE, 'w') as f:
            json.dump(cfg, f, indent=2)
    except Exception:
        pass

# ── Load AI models (graceful fallback) ────────────────────────────────────────
@st.cache_resource
def load_models():
    # 1. Try Hybrid v4 FIRST (raw CNN-Transformer + hand-crafted fusion,
    #    subject-calibrated). Needs two artifacts: a feature scaler and a
    #    metadata/calibration file — see bio_meta_v4.pkl.
    if (os.path.exists("bio_dl_model_v4_hybrid.pt")
            and os.path.exists("bio_feat_scaler_v4.pkl")
            and os.path.exists("bio_meta_v4.pkl")):
        try:
            m    = torch.jit.load("bio_dl_model_v4_hybrid.pt")
            m.eval()
            s    = joblib.load("bio_feat_scaler_v4.pkl")   # scales the 12 hand-crafted feats only
            meta = joblib.load("bio_meta_v4.pkl")
            return m, s, meta, "pytorch_v4_hybrid"
        except Exception as e:
            st.warning(f"v4 hybrid model failed to load, falling back to legacy models: {e}")

    # 2. Try Industry-Level Deep Learning Model (legacy raw-only, single scaler)
    if os.path.exists("bio_dl_model.pt") and os.path.exists("bio_scaler_v3.pkl"):
        try:
            m = torch.jit.load("bio_dl_model.pt")
            m.eval()  # Set to inference mode
            s = joblib.load("bio_scaler_v3.pkl")
            return m, s, None, "pytorch"
        except Exception:
            pass

    # 3. Try Stacking Ensemble
    if os.path.exists("stacking_model.pkl") and os.path.exists("wesad_scaler_v2.pkl"):
        try:
            m = joblib.load("stacking_model.pkl")
            s = joblib.load("wesad_scaler_v2.pkl")
            return m, s, None, "stacking"
        except Exception:
            pass

    # 4. Fallback to original XGBoost (Never breaks)
    m = xgb.XGBClassifier()
    m.load_model("wesad_xgboost.json")
    s = joblib.load("wesad_scaler.pkl")
    return m, s, None, "xgboost"

model, scaler, META, MODEL_TYPE = load_models()
USE_EXTENDED = (MODEL_TYPE in ["pytorch", "stacking"])   # legacy 17/22-feature extractor selection
USE_HYBRID   = (MODEL_TYPE == "pytorch_v4_hybrid")       # v4 hybrid needs raw signal + its own hand-crafted feats

# ── DSP helpers ────────────────────────────────────────────────────────────────
def hrv_bands(rr):
    if len(rr) < 10:
        return 0.0, 0.0, 0.0
    t = np.cumsum(rr); t -= t[0]
    f_i = interp1d(t, rr, kind='cubic', fill_value='extrapolate')
    tu  = np.arange(0, t[-1], 0.25)
    rr_u = f_i(tu)
    freqs, psd = welch(rr_u, fs=4.0, nperseg=min(256, len(rr_u)))
    lf = float(np.trapz(psd[(freqs >= 0.04) & (freqs < 0.15)], freqs[(freqs >= 0.04) & (freqs < 0.15)]))
    hf = float(np.trapz(psd[(freqs >= 0.15) & (freqs < 0.40)], freqs[(freqs >= 0.15) & (freqs < 0.40)]))
    return lf, hf, (lf / hf if hf > 0 else 0.0)

def eda_decompose(eda, fs=70):
    if len(eda) < 10:
        return eda, np.zeros_like(eda)
    b, a = butter(1, 0.05 / (0.5 * fs), btype='low')
    tonic = filtfilt(b, a, eda)
    return tonic, eda - tonic

def ppg_band_power(ppg, fs=70):
    freqs, psd = welch(ppg, fs=fs, nperseg=min(512, len(ppg)))
    theta = float(np.trapz(psd[(freqs >= 4) & (freqs < 8)],   freqs[(freqs >= 4) & (freqs < 8)]))
    alpha = float(np.trapz(psd[(freqs >= 8) & (freqs <= 13)], freqs[(freqs >= 8) & (freqs <= 13)]))
    return theta, alpha

# ── v4 HYBRID MODEL — DSP + calibration helpers ───────────────────────────────
# These are separate from the DSP helpers above (which feed the legacy 17/22
# feature extractors). They exist only to serve bio_dl_model_v4_hybrid.pt and
# MUST match the preprocessing used in train.ipynb exactly.
def bandpass_ppg_v4(sig, fs=70):
    b, a = butter(2, [0.5 / (0.5 * fs), 8.0 / (0.5 * fs)], btype='band')
    return filtfilt(b, a, sig)

def lowpass_eda_v4(sig, fs=70, cutoff=3.0):
    b, a = butter(2, cutoff / (0.5 * fs), btype='low')
    return filtfilt(b, a, sig)

def zscore_fixed_v4(x, mean, std):
    return (x - mean) / (std if std > 1e-8 else 1.0)

def calibrate_subject(df_baseline):
    """
    Run ONCE per new wearer, using ~60 s of data captured while they sit still
    and relax. Stores (mean, std) baselines for PPG/ECG, EDA, and ACC into
    session state — required before prepare_raw_tensor_hybrid() can run.
    No firmware/serial format changes needed; this is purely an app-level step.
    """
    ppg = df_baseline['ECG'].values.astype(float)
    eda = df_baseline['EDA'].values.astype(float)
    ax  = df_baseline['ACC_X'].values.astype(float)
    ay  = df_baseline['ACC_Y'].values.astype(float)
    az  = df_baseline['ACC_Z'].values.astype(float)
    acc = np.sqrt(ax**2 + ay**2 + az**2)

    ppg_f = bandpass_ppg_v4(ppg)
    eda_f = lowpass_eda_v4(eda)

    st.session_state['baseline_stats'] = {
        'ppg': (float(np.mean(ppg_f)), float(np.std(ppg_f))),
        'eda': (float(np.mean(eda_f)), float(np.std(eda_f))),
        'acc': (float(np.mean(acc)),   float(np.std(acc))),
    }
    return st.session_state['baseline_stats']

def prepare_raw_tensor_hybrid(df):
    """Requires calibrate_subject() to have run earlier this session. Returns
    None if calibration hasn't happened yet — caller must prompt the user."""
    if st.session_state.get('baseline_stats') is None:
        return None

    stats = st.session_state['baseline_stats']
    ppg = df['ECG'].values.astype(float)
    eda = df['EDA'].values.astype(float)
    ax  = df['ACC_X'].values.astype(float)
    ay  = df['ACC_Y'].values.astype(float)
    az  = df['ACC_Z'].values.astype(float)
    acc = np.sqrt(ax**2 + ay**2 + az**2)

    ppg_f = zscore_fixed_v4(bandpass_ppg_v4(ppg), *stats['ppg'])
    eda_f = zscore_fixed_v4(lowpass_eda_v4(eda),  *stats['eda'])
    acc_f = zscore_fixed_v4(acc,                  *stats['acc'])

    arr = np.stack([ppg_f, eda_f, acc_f], axis=0).astype(np.float32)
    return torch.tensor(arr[np.newaxis], dtype=torch.float32)

def extract_handcrafted_features_v4(df):
    """
    The 12-dim hand-crafted feature vector for the hybrid model's fusion
    branch. MUST STAY IN SYNC with extract_handcrafted_features() in
    train.ipynb — this is a straight port of that function.
    """
    fs = 70
    ppg = bandpass_ppg_v4(df['ECG'].values.astype(float))
    eda = lowpass_eda_v4(df['EDA'].values.astype(float))
    ax  = df['ACC_X'].values.astype(float)
    ay  = df['ACC_Y'].values.astype(float)
    az  = df['ACC_Z'].values.astype(float)
    acc = np.sqrt(ax**2 + ay**2 + az**2)

    feats = []
    try:
        peaks, _ = find_peaks(ppg, distance=int(fs * 0.4))
        if len(peaks) >= 3:
            rr = np.diff(peaks) / fs
            hr_bpm = 60.0 / np.mean(rr)
            sdnn   = np.std(rr) * 1000.0
            rmssd  = np.sqrt(np.mean(np.diff(rr)**2)) * 1000.0
            pnn50  = np.sum(np.abs(np.diff(rr)) > 0.05) / max(len(rr) - 1, 1) * 100.0
        else:
            hr_bpm, sdnn, rmssd, pnn50 = 0.0, 0.0, 0.0, 0.0
    except Exception:
        hr_bpm, sdnn, rmssd, pnn50 = 0.0, 0.0, 0.0, 0.0
    feats += [hr_bpm, sdnn, rmssd, pnn50]

    try:
        eda_tonic  = lowpass_eda_v4(eda, fs=fs, cutoff=0.05)
        eda_phasic = eda - eda_tonic
        scr_peaks, _ = find_peaks(eda_phasic, height=np.std(eda_phasic) * 0.5, distance=int(fs * 1.0))
        feats += [float(np.mean(eda_tonic)), float(np.std(eda_tonic)),
                  float(np.std(eda_phasic)), float(len(scr_peaks))]
    except Exception:
        feats += [0.0, 0.0, 0.0, 0.0]

    feats += [float(np.mean(acc)), float(np.std(acc)), float(np.max(acc)),
              float(np.percentile(acc, 95))]

    return np.array(feats, dtype=np.float32).reshape(1, -1)

# ── Feature extraction — ORIGINAL 17 (unchanged, for XGBoost fallback) ────────
def extract_features(df):
    """Extracts original 17-feature vector. Must remain compatible with wesad_xgboost.json."""
    eda   = df['EDA'].values
    ppg   = df['ECG'].values   # column is named ECG for backward compat; it is PPG
    acc_m = np.sqrt(df['ACC_X']**2 + df['ACC_Y']**2 + df['ACC_Z']**2).values

    peaks, _ = find_peaks(ppg, distance=35)
    rr = np.diff(peaks) / 70.0
    if len(rr) == 0:
        rr = np.array([0.8])

    lf, hf, lf_hf = hrv_bands(rr)
    tonic, phasic  = eda_decompose(eda)
    eda_peaks, _   = find_peaks(phasic, height=np.std(phasic), distance=70)

    rr_diff = np.diff(rr)
    rmssd   = float(np.sqrt(np.mean(rr_diff**2))) if len(rr_diff) > 0 else 0.0
    pnn50   = float((np.sum(np.abs(rr_diff) > 0.05) / len(rr_diff)) * 100) if len(rr_diff) > 0 else 0.0

    feats = np.array([[
        np.mean(eda), np.std(eda), np.mean(np.gradient(eda)),
        float(skew(eda)), float(kurtosis(eda)), np.mean(tonic),
        np.max(phasic), len(eda_peaks),
        np.mean(rr), np.std(rr), rmssd, pnn50,
        lf, hf, lf_hf,
        np.mean(acc_m), np.std(acc_m)
    ]])

    hr_bpm  = int(60 / np.mean(rr))
    acc_std = float(np.std(acc_m))
    return feats, hr_bpm, acc_std, rmssd, pnn50, lf_hf

# ── Feature extraction — EXTENDED 22 (for stacking model) ─────────────────────
def extract_features_extended(df):
    """Extracts 22-feature vector (17 original + 5 new). Used with stacking_model.pkl."""
    eda   = df['EDA'].values
    ppg   = df['ECG'].values
    acc_m = np.sqrt(df['ACC_X']**2 + df['ACC_Y']**2 + df['ACC_Z']**2).values

    peaks, _ = find_peaks(ppg, distance=35)
    rr = np.diff(peaks) / 70.0
    if len(rr) == 0:
        rr = np.array([0.8])

    lf, hf, lf_hf = hrv_bands(rr)
    tonic, phasic  = eda_decompose(eda)
    eda_peaks, _   = find_peaks(phasic, height=np.std(phasic), distance=70)

    rr_diff = np.diff(rr)
    rmssd   = float(np.sqrt(np.mean(rr_diff**2))) if len(rr_diff) > 0 else 0.0
    pnn50   = float((np.sum(np.abs(rr_diff) > 0.05) / len(rr_diff)) * 100) if len(rr_diff) > 0 else 0.0

    # Extended features
    theta_pow, alpha_pow = ppg_band_power(ppg)

    phasic_energy = float(np.sum(phasic**2))
    tonic_energy  = float(np.sum(tonic**2))
    phasic_tonic_ratio = phasic_energy / (tonic_energy + 1e-10)

    if len(peaks) >= 3:
        peak_times = peaks / 70.0
        instant_hr = 60.0 / np.diff(peak_times)
        hr_slope   = float(np.polyfit(np.arange(len(instant_hr)), instant_hr, 1)[0])
    else:
        hr_slope = 0.0

    rr_kurt = float(kurtosis(rr)) if len(rr) >= 4 else 0.0

    feats = np.array([[
        # Original 17
        np.mean(eda), np.std(eda), np.mean(np.gradient(eda)),
        float(skew(eda)), float(kurtosis(eda)), np.mean(tonic),
        np.max(phasic), float(len(eda_peaks)),
        np.mean(rr), np.std(rr), rmssd, pnn50,
        lf, hf, lf_hf,
        np.mean(acc_m), np.std(acc_m),
        # New 5
        theta_pow, alpha_pow, phasic_tonic_ratio, hr_slope, rr_kurt
    ]])

    hr_bpm  = int(60 / np.mean(rr))
    acc_std = float(np.std(acc_m))
    return feats, hr_bpm, acc_std, rmssd, pnn50, lf_hf

def do_extract(df):
    """Select the right feature extractor based on loaded model."""
    if USE_EXTENDED:
        return extract_features_extended(df)
    return extract_features(df)

# ── Prediction helper (unified across all model types) ────────────────────────
def predict_with_proba(df, feats):
    """
    df    : raw window DataFrame (Time, ECG, EDA, ACC_X/Y/Z) — only consumed by
            the v4 hybrid path, which needs the raw signal in addition to feats.
    feats : legacy hand-crafted feature vector from do_extract(df) (17 or 22
            dims, UNscaled) — consumed by the legacy pytorch/stacking/xgboost
            paths exactly as before.
    Returns (pred:int, probs:np.ndarray), or (None, None) if this is the v4
    hybrid model and per-subject calibration hasn't been run yet this session
    — the caller must prompt the user to calibrate before retrying.
    """
    if MODEL_TYPE == "pytorch_v4_hybrid":
        raw_tensor = prepare_raw_tensor_hybrid(df)
        if raw_tensor is None:
            return None, None   # caller must show "please calibrate first"
        feat_raw    = extract_handcrafted_features_v4(df)
        feat_scaled = scaler.transform(feat_raw)          # bio_feat_scaler_v4.pkl
        feat_tensor = torch.tensor(feat_scaled, dtype=torch.float32)
        with torch.no_grad():
            logits = model(raw_tensor, feat_tensor)        # TWO inputs, per v4 contract
            probs  = torch.softmax(logits, dim=1).numpy()[0]
        return int(np.argmax(probs)), probs

    elif MODEL_TYPE == "pytorch":
        feats_scaled = scaler.transform(feats)
        with torch.no_grad():
            # Convert numpy array to PyTorch Tensor
            t = torch.tensor(feats_scaled, dtype=torch.float32)
            logits = model(t)
            # Apply softmax to get probabilities 0.0 -> 1.0
            probs = torch.softmax(logits, dim=1).numpy()[0]
            pred = int(np.argmax(probs))
            return pred, probs
    else:
        # Sklearn / XGBoost logic
        feats_scaled = scaler.transform(feats)
        pred = int(model.predict(feats_scaled)[0])
        try:
            probs = model.predict_proba(feats_scaled)[0]
        except Exception:
            probs = np.zeros(4)
            probs[pred] = 1.0
        return pred, probs

# ── HRV frequency domain for PDF plot ─────────────────────────────────────────
def hrv_psd_arrays(rr):
    """Return (freqs, psd) for plotting the HRV power spectrum."""
    if len(rr) < 10:
        return np.array([0.0, 0.5]), np.array([0.0, 0.0])
    t = np.cumsum(rr); t -= t[0]
    f_i  = interp1d(t, rr, kind='cubic', fill_value='extrapolate')
    tu   = np.arange(0, t[-1], 0.25)
    rr_u = f_i(tu)
    freqs, psd = welch(rr_u, fs=4.0, nperseg=min(256, len(rr_u)))
    return freqs, psd

def clinical_interpretation(hr, rmssd, pnn50, lf_hf, motion, state_label):
    """Generate a clinical interpretation paragraph from metric values."""
    parts = []

    # Heart rate
    if hr > 95:
        parts.append(f"Resting heart rate of {hr} bpm is notably elevated, suggesting sympathetic activation, emotional arousal, or residual physical exertion.")
    elif hr < 52:
        parts.append(f"Heart rate of {hr} bpm reflects strong vagal tone, consistent with athletic adaptation or deep parasympathetic activation.")
    else:
        parts.append(f"Heart rate of {hr} bpm is within the normal resting range.")

    # RMSSD
    if rmssd < 20:
        parts.append(f"RMSSD of {rmssd:.1f} ms is below the healthy norm (20–50 ms), indicating suppressed parasympathetic outflow and reduced autonomic flexibility.")
    elif rmssd > 55:
        parts.append(f"RMSSD of {rmssd:.1f} ms indicates excellent autonomic recovery capacity and robust parasympathetic tone.")
    else:
        parts.append(f"RMSSD of {rmssd:.1f} ms is within the normal range, reflecting adequate autonomic function.")

    # pNN50
    if pnn50 < 3:
        parts.append(f"pNN50 of {pnn50:.1f}% is low, corroborating reduced parasympathetic activity.")
    elif pnn50 > 20:
        parts.append(f"pNN50 of {pnn50:.1f}% indicates frequent large successive RR differences — a hallmark of high vagal tone.")

    # LF/HF
    if lf_hf > 2.5:
        parts.append(f"LF/HF ratio of {lf_hf:.2f} indicates marked sympathetic dominance. HRV indices are collectively consistent with an acute stress response. Resonance or box breathing is recommended.")
    elif lf_hf < 0.5:
        parts.append(f"LF/HF ratio of {lf_hf:.2f} reflects strong parasympathetic dominance, consistent with deep meditation or restorative rest.")
    else:
        parts.append(f"LF/HF ratio of {lf_hf:.2f} indicates balanced sympathovagal tone.")

    # Motion
    if motion > 0.04:
        parts.append(f"Motion artefact (σ = {motion:.3f} G) was detected during the recording; treat waveform-derived metrics with caution.")

    # Overall conclusion
    if "Stressed" in state_label:
        parts.append("The ensemble model classifies this epoch as Stressed (High Load). Immediate recommendation: 5 minutes of box breathing (4-4-4-4) or physiological sigh to restore autonomic balance.")
    elif "Meditation" in state_label:
        parts.append("The model classifies this epoch as Meditation (Deep Rest). This state represents optimal parasympathetic dominance — maintain the current conditions.")
    elif "Amusement" in state_label:
        parts.append("The model classifies this epoch as Amusement (Aroused). Positive valence with moderate arousal; autonomic indices support an engaged, pleasant state.")
    else:
        parts.append("The model classifies this epoch as Baseline (Relaxed). Autonomic tone is balanced and within expected resting norms.")

    return "  ".join(parts)

# ── 4-Page PDF Clinical Report ─────────────────────────────────────────────────
def pdf_report_full(df, state_label, state_idx, hr, motion, rmssd, pnn50, lf_hf, probs, user_name):
    """Generate a 4-page dark-themed clinical PDF using matplotlib PdfPages."""
    BG   = '#0a0e14'
    CARD = '#121826'
    TEXT = '#edf1f7'
    DIM  = '#a8b3c7'
    GRID = '#1e2535'
    state_color = COLORS[state_idx]

    # Recompute RR for PSD plot
    ppg    = df['ECG'].values
    eda    = df['EDA'].values
    peaks, _ = find_peaks(ppg, distance=35)
    rr     = np.diff(peaks) / 70.0 if len(peaks) > 1 else np.array([0.8])
    freqs_hrv, psd_hrv = hrv_psd_arrays(rr)
    tonic, phasic = eda_decompose(eda)

    now_str = pd.Timestamp.now().strftime("%Y-%m-%d  %H:%M:%S")

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:

        # ── PAGE 1: Cover / Summary ────────────────────────────────────────
        fig = plt.figure(figsize=(10, 8))
        fig.patch.set_facecolor(BG)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor(BG)
        ax.axis('off')

        # Header bar
        ax.add_patch(plt.Rectangle((0, .88), 1, .12, transform=ax.transAxes,
                                   color='#0d1625', zorder=1))
        ax.text(.05, .935, "Bio-Rhythm Forecaster", transform=ax.transAxes,
                fontsize=20, fontweight='bold', color='#4ce0d2', va='center')
        ax.text(.05, .895, "Autonomic Nervous System — Clinical Report",
                transform=ax.transAxes, fontsize=11, color=DIM, va='center')
        ax.text(.95, .935, now_str, transform=ax.transAxes,
                fontsize=9, color=DIM, va='center', ha='right')

        # Patient block
        ax.text(.05, .80, f"Patient: {user_name or 'Unknown'}", transform=ax.transAxes,
                fontsize=14, color=TEXT, fontweight='600')
        ax.text(.05, .765, f"Dominant State:", transform=ax.transAxes,
                fontsize=11, color=DIM)
        ax.text(.24, .765, state_label, transform=ax.transAxes,
                fontsize=13, color=state_color, fontweight='bold')

        # Metrics table
        headers  = ["Metric", "Value", "Reference"]
        rows     = [
            ["Heart Rate",    f"{hr} bpm",          "55–90 bpm"],
            ["RMSSD",         f"{rmssd:.1f} ms",     "20–50 ms"],
            ["pNN50",         f"{pnn50:.1f} %",      "> 3 %"],
            ["LF/HF Ratio",   f"{lf_hf:.3f}",        "0.5–2.0"],
            ["Motion (σ)",    f"{motion:.4f} G",     "< 0.04 G"],
        ]
        col_x = [.05, .40, .70]
        row_y = .70
        dy    = .052

        for j, h in enumerate(headers):
            ax.text(col_x[j], row_y + dy, h, transform=ax.transAxes,
                    fontsize=9, color='#4ce0d2', fontweight='bold')
        ax.plot([.04, .96], [row_y + dy - .01] * 2, transform=ax.transAxes,
                   color='#2a3550', linewidth=.8)

        for i, row in enumerate(rows):
            y = row_y - i * dy
            bg_col = '#0e1520' if i % 2 == 0 else '#121826'
            ax.add_patch(plt.Rectangle((.04, y - .014), .92, dy,
                                       transform=ax.transAxes, color=bg_col, zorder=0))
            for j, val in enumerate(row):
                col = TEXT if j != 2 else ('#4caf50' if i < 2 else DIM)
                ax.text(col_x[j], y + .012, val, transform=ax.transAxes,
                        fontsize=10 if j == 0 else 11, color=col,
                        fontfamily='monospace' if j > 0 else 'sans-serif')

        # Confidence bar
        bar_y = .23
        ax.text(.05, bar_y + .04, "Model Confidence", transform=ax.transAxes,
                fontsize=9, color=DIM)
        bar_x = .05
        for k, (lbl, prob, col) in enumerate(zip(LABELS, probs, COLORS)):
            w = prob * .90
            ax.add_patch(plt.Rectangle((bar_x, bar_y), w, .025,
                                       transform=ax.transAxes, color=col, alpha=.85))
            if prob > .06:
                ax.text(bar_x + w / 2, bar_y + .013, f"{prob*100:.0f}%",
                        transform=ax.transAxes, fontsize=7.5,
                        color='#0a0e14', fontweight='bold', ha='center', va='center')
            bar_x += w

        # Legend
        for k, (lbl, col) in enumerate(zip(LABELS, COLORS)):
            ax.add_patch(plt.Rectangle((.05 + k * .235, .175), .015, .01,
                                       transform=ax.transAxes, color=col))
            ax.text(.07 + k * .235, .180, lbl[:18], transform=ax.transAxes,
                    fontsize=7.5, color=DIM)

        # Footer
        ax.text(.5, .03, "Generated by Bio-Rhythm Forecaster  •  For informational purposes only — not a medical diagnosis",
                transform=ax.transAxes, fontsize=8, color='#4a5568', ha='center')

        pdf.savefig(fig, facecolor=BG, bbox_inches='tight')
        plt.close(fig)

        # ── PAGE 2: Waveforms ──────────────────────────────────────────────
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        fig.patch.set_facecolor(BG)
        fig.suptitle("Biophysical Signal Waveforms", color=TEXT,
                     fontsize=14, fontweight='600', y=.97)

        t_ms = df['Time'].values if 'Time' in df.columns else np.arange(len(df)) * (1000 / 70)

        for ax, sig, col, title, ylabel in [
            (ax1, df['ECG'].values, '#ff6b6b', 'PPG (Photoplethysmography)', 'Amplitude (ADC)'),
            (ax2, df['EDA'].values, '#4ce0d2', 'EDA (Electrodermal Activity)', 'Conductance (µS)'),
        ]:
            ax.set_facecolor(CARD)
            ax.plot(t_ms, sig, color=col, linewidth=.7, alpha=.9)
            ax.set_title(title, color=TEXT, fontsize=11, pad=6)
            ax.set_ylabel(ylabel, color=DIM, fontsize=9)
            ax.set_xlabel("Time (ms)", color=DIM, fontsize=9)
            ax.tick_params(colors=DIM, labelsize=8)
            for sp in ax.spines.values():
                sp.set_color(GRID)
            ax.set_xlim(t_ms[0], t_ms[-1])
            ax.grid(True, color=GRID, linewidth=.4, alpha=.5)

        # Overlay tonic EDA
        ax2.plot(t_ms, tonic, color='#7c6ff0', linewidth=1.2, alpha=.85,
                 linestyle='--', label='Tonic')
        ax2.plot(t_ms, df['EDA'].values, color='#4ce0d2', linewidth=.7, alpha=.9, label='EDA')
        ax2.legend(fontsize=8, labelcolor=DIM, facecolor=CARD, edgecolor=GRID)

        fig.tight_layout(rect=[0, 0, 1, .96])
        pdf.savefig(fig, facecolor=BG, bbox_inches='tight')
        plt.close(fig)

        # ── PAGE 3: HRV Spectrum + State Probabilities ─────────────────────
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 6))
        fig.patch.set_facecolor(BG)
        fig.suptitle("HRV Frequency Domain  &  State Probabilities",
                     color=TEXT, fontsize=14, fontweight='600', y=.97)

        # HRV PSD
        ax1.set_facecolor(CARD)
        ax1.fill_between(freqs_hrv, psd_hrv, where=(freqs_hrv >= 0.04) & (freqs_hrv < 0.15),
                         color='#f2b84b', alpha=.55, label='LF (0.04–0.15 Hz)')
        ax1.fill_between(freqs_hrv, psd_hrv, where=(freqs_hrv >= 0.15) & (freqs_hrv < 0.40),
                         color='#4ce0d2', alpha=.55, label='HF (0.15–0.40 Hz)')
        ax1.plot(freqs_hrv, psd_hrv, color=TEXT, linewidth=.9)
        ax1.set_xlim(0, 0.5); ax1.set_ylim(bottom=0)
        ax1.set_xlabel("Frequency (Hz)", color=DIM, fontsize=9)
        ax1.set_ylabel("PSD (s² / Hz)", color=DIM, fontsize=9)
        ax1.set_title("HRV Power Spectral Density", color=TEXT, fontsize=10, pad=6)
        ax1.legend(fontsize=8, labelcolor=DIM, facecolor=CARD, edgecolor=GRID)
        ax1.tick_params(colors=DIM, labelsize=8)
        for sp in ax1.spines.values():
            sp.set_color(GRID)
        ax1.grid(True, color=GRID, linewidth=.4, alpha=.5)
        ax1.text(.98, .95, f"LF/HF = {lf_hf:.3f}", transform=ax1.transAxes,
                 fontsize=9, color='#f2b84b', ha='right', va='top')

        # State probability bar
        ax2.set_facecolor(CARD)
        short_labels = ['Baseline', 'Stressed', 'Amusement', 'Meditation']
        bars = ax2.barh(short_labels, probs * 100, color=COLORS, alpha=.85, height=.55)
        for bar, p in zip(bars, probs):
            ax2.text(bar.get_width() + .5, bar.get_y() + bar.get_height() / 2,
                     f"{p*100:.1f}%", va='center', fontsize=9, color=TEXT)
        ax2.set_xlabel("Confidence (%)", color=DIM, fontsize=9)
        ax2.set_title("Predicted State Probabilities", color=TEXT, fontsize=10, pad=6)
        ax2.set_xlim(0, 105)
        ax2.tick_params(colors=DIM, labelsize=9)
        ax2.invert_yaxis()
        for sp in ax2.spines.values():
            sp.set_color(GRID)
        ax2.grid(True, axis='x', color=GRID, linewidth=.4, alpha=.5)

        # Highlight dominant
        bars[state_idx].set_edgecolor(TEXT)
        bars[state_idx].set_linewidth(1.5)

        fig.tight_layout(rect=[0, 0, 1, .95])
        pdf.savefig(fig, facecolor=BG, bbox_inches='tight')
        plt.close(fig)

        # ── PAGE 4: Clinical Interpretation ───────────────────────────────
        fig = plt.figure(figsize=(10, 8))
        fig.patch.set_facecolor(BG)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor(BG)
        ax.axis('off')

        ax.text(.05, .93, "Clinical Interpretation", transform=ax.transAxes,
                fontsize=16, fontweight='bold', color='#4ce0d2')
        ax.axhline(y=.90, xmin=.04, xmax=.96, color='#2a3550', linewidth=1)

        interp_text = clinical_interpretation(hr, rmssd, pnn50, lf_hf, motion, state_label)
        fig.text(.05, .83, interp_text, ha='left', va='top', wrap=True,
                 fontsize=11, color=TEXT, linespacing=1.8,
                 transform=fig.transFigure,
                 bbox=dict(facecolor='#0e1520', edgecolor='#1e2535',
                           boxstyle='round,pad=0.6', linewidth=.8))

        # Recommendations
        ax.text(.05, .35, "Recommendations", transform=ax.transAxes,
                fontsize=13, fontweight='bold', color='#f2b84b')
        recs = []
        if "Stressed" in state_label or lf_hf > 2.0:
            recs += ["• Box Breathing (4-4-4-4): 5–10 minutes",
                     "• Physiological Sigh: 3–5 repetitions to quickly lower cortisol",
                     "• Reduce screen exposure for 20 minutes"]
        elif "Meditation" in state_label:
            recs += ["• Maintain current conditions — state is highly restorative",
                     "• Body scan meditation for 10 minutes may deepen recovery"]
        elif "Amusement" in state_label:
            recs += ["• 4-7-8 Breathing to sustain positive arousal without over-stimulation",
                     "• Light movement or stretching is beneficial in this state"]
        else:
            recs += ["• Resonance Breathing (5.5 s in / 5.5 s out) to optimise HRV",
                     "• Maintain current cognitive and physical workload"]

        for i, rec in enumerate(recs):
            ax.text(.06, .29 - i * .055, rec, transform=ax.transAxes,
                    fontsize=10, color='#c8d4e8')

        ax.text(.5, .04,
                "This report is generated by an AI biometric system and is not a substitute for professional medical advice.",
                transform=ax.transAxes, fontsize=8, color='#4a5568', ha='center')

        pdf.savefig(fig, facecolor=BG, bbox_inches='tight')
        plt.close(fig)

    buf.seek(0)
    return buf

# ── API helpers ────────────────────────────────────────────────────────────────
def api_login(email, password):
    r = requests.post(f"{BACKEND}/api/auth/login",
                      json={"email": email, "password": password}, timeout=5)
    return r.json(), r.status_code

def api_save_reading(token, payload):
    try:
        requests.post(f"{BACKEND}/api/readings", json=payload,
                      headers={"Authorization": f"Bearer {token}"}, timeout=3)
    except Exception:
        pass

def api_save_session(token, payload):
    try:
        requests.post(f"{BACKEND}/api/readings/sessions", json=payload,
                      headers={"Authorization": f"Bearer {token}"}, timeout=3)
    except Exception:
        pass

def api_get_all_readings(token, limit=500):
    try:
        r = requests.get(f"{BACKEND}/api/readings/all?limit={limit}",
                         headers={"Authorization": f"Bearer {token}"}, timeout=5)
        if r.status_code == 200:
            return r.json().get('readings', [])
    except Exception:
        pass
    return []

def api_get_sessions(token):
    try:
        r = requests.get(f"{BACKEND}/api/readings/sessions",
                         headers={"Authorization": f"Bearer {token}"}, timeout=5)
        if r.status_code == 200:
            return r.json().get('sessions', [])
    except Exception:
        pass
    return []

def api_get_baseline(token):
    try:
        r = requests.get(f"{BACKEND}/api/baselines/me",
                         headers={"Authorization": f"Bearer {token}"}, timeout=5)
        if r.status_code == 200:
            return r.json().get('baseline', None)
    except Exception:
        pass
    return None

def api_save_baseline(token, payload):
    try:
        requests.post(f"{BACKEND}/api/baselines", json=payload,
                      headers={"Authorization": f"Bearer {token}"}, timeout=3)
    except Exception:
        pass

# ── UI helpers ─────────────────────────────────────────────────────────────────
def baseline_dot(value, baseline_val, higher_is_better=True):
    """Return green/amber/red dot HTML based on % deviation from personal baseline."""
    if baseline_val is None or baseline_val == 0:
        return ""
    deviation = (value - baseline_val) / abs(baseline_val)
    if higher_is_better:
        if deviation >= 0.10:
            css, tip = "dot-green", "Above your baseline ↑"
        elif deviation >= -0.10:
            css, tip = "dot-amber", "Near your baseline →"
        else:
            css, tip = "dot-red", "Below your baseline ↓"
    else:
        if deviation <= -0.10:
            css, tip = "dot-green", "Below your baseline (good) ↓"
        elif deviation <= 0.10:
            css, tip = "dot-amber", "Near your baseline →"
        else:
            css, tip = "dot-red", "Above your baseline ↑"
    return f'<div class="indicator-row"><span class="{css}"></span><span class="indicator-label">{tip}</span></div>'

def confidence_bar_html(probs):
    """Render a horizontal stacked confidence bar from a 4-element probs array."""
    segments = ""
    for prob, col, lbl in zip(probs, COLORS, ['BL', 'ST', 'AM', 'MD']):
        w = max(prob * 100, 0)
        pct_text = f"{w:.0f}%" if w > 6 else ""
        segments += (f'<div style="width:{w:.1f}%;background:{col};'
                     f'min-width:0;overflow:hidden">{pct_text}</div>')
    return (
        '<div class="conf-bar-wrap">'
        '<div class="cb-label">State Confidence (last 10 s)</div>'
        f'<div class="conf-bar">{segments}</div>'
        '</div>'
    )

# Metric card placeholders (module-level, set up after login)
alert_ph = state_ph = hr_ph = motion_ph = rmssd_ph = conf_ph = progress_ph = intervention_ph = chart_ph = None

def render_metrics(state_txt, state_idx, hr, motion, rmssd,
                   probs=None, baseline=None, initializing=False):
    color = COLORS[state_idx] if not initializing else '#a8b3c7'
    val   = state_txt if not initializing else 'Waiting…'

    bl = baseline or {}
    bl_rmssd = float(bl.get('avg_rmssd', 0) or 0)
    bl_lf_hf = float(bl.get('avg_lf_hf', 0) or 0)

    state_ph.markdown(
        f'<div class="bf-card"><div class="label">Cognitive State</div>'
        f'<div class="value" style="font-size:1rem;color:{color};margin-top:6px">{val}</div></div>',
        unsafe_allow_html=True)

    rmssd_dot = "" if initializing else baseline_dot(rmssd, bl_rmssd, higher_is_better=True)
    hr_ph.markdown(
        f'<div class="bf-card"><div class="label">Heart Rate</div>'
        f'<div class="value" style="color:#edf1f7">{"—" if initializing else hr}</div>'
        f'<div class="unit">bpm</div></div>',
        unsafe_allow_html=True)
    motion_ph.markdown(
        f'<div class="bf-card"><div class="label">Motion</div>'
        f'<div class="value" style="color:#edf1f7">{"—" if initializing else f"{motion:.3f}"}</div>'
        f'<div class="unit">G-force</div></div>',
        unsafe_allow_html=True)
    rmssd_ph.markdown(
        f'<div class="bf-card"><div class="label">RMSSD</div>'
        f'<div class="value" style="color:#edf1f7">{"—" if initializing else f"{rmssd:.1f}"}</div>'
        f'<div class="unit">ms</div>{rmssd_dot}</div>',
        unsafe_allow_html=True)

    if conf_ph is not None and probs is not None and not initializing:
        conf_ph.markdown(confidence_bar_html(probs), unsafe_allow_html=True)

# ── Breathing Animations (full HTML with JS animation + Web Speech API) ────────
def breathing_component_html(technique_key):
    """
    Returns a self-contained HTML string for the given breathing technique.
    technique_key: "box" | "478" | "physio" | "resonance"
    """
    configs = {
        "box": {
            "title": "Box Breathing (4-4-4-4)",
            "subtitle": "Exhale fully, then follow the circle. Each phase is exactly 4 seconds.",
            "color1": "#ff6b6b",
            "color2": "#7c0000",
            "phases": [
                {"name": "INHALE",  "duration": 4,   "start_r": 40, "end_r": 90, "easing": "ease", "speech": "Inhale"},
                {"name": "HOLD",    "duration": 4,   "start_r": 90, "end_r": 90, "easing": "linear","speech": "Hold"},
                {"name": "EXHALE",  "duration": 4,   "start_r": 90, "end_r": 40, "easing": "ease", "speech": "Exhale"},
                {"name": "HOLD",    "duration": 4,   "start_r": 40, "end_r": 40, "easing": "linear","speech": "Hold"},
            ],
            "science": (
                "Box breathing activates the parasympathetic nervous system by extending both the "
                "exhale and the post-exhale hold. The 4-second hold phases temporarily raise CO₂, "
                "triggering the Bohr effect — improved oxygen delivery to tissues — while dramatically "
                "reducing cortisol and increasing HRV within 5 minutes of practice."
            ),
        },
        "478": {
            "title": "4-7-8 Breathing",
            "subtitle": "Inhale through nose (4 s), hold (7 s), exhale through mouth (8 s).",
            "color1": "#4ce0d2",
            "color2": "#003330",
            "phases": [
                {"name": "INHALE",  "duration": 4,   "start_r": 40, "end_r": 90, "easing": "ease", "speech": "Inhale"},
                {"name": "HOLD",    "duration": 7,   "start_r": 90, "end_r": 90, "easing": "linear","speech": "Hold"},
                {"name": "EXHALE",  "duration": 8,   "start_r": 90, "end_r": 40, "easing": "ease", "speech": "Exhale"},
            ],
            "science": (
                "Developed by Dr Andrew Weil, the 4-7-8 pattern is a potent anxiolytic. The extended "
                "hold increases intrathoracic pressure and stimulates the vagus nerve, while the 8-second "
                "exhale strongly activates the braking reflex of the parasympathetic system. Regular "
                "practice raises basal HRV and reduces systolic blood pressure by ~8 mmHg over 6 weeks."
            ),
        },
        "physio": {
            "title": "Physiological Sigh",
            "subtitle": "Double-inhale through nose, then one long exhale through the mouth.",
            "color1": "#f2b84b",
            "color2": "#3d2200",
            "phases": [
                {"name": "INHALE ①","duration": 2.0, "start_r": 40, "end_r": 70, "easing": "ease", "speech": "Inhale"},
                {"name": "INHALE ②","duration": 1.0, "start_r": 70, "end_r": 92, "easing": "ease", "speech": "Again"},
                {"name": "EXHALE",  "duration": 6.0, "start_r": 92, "end_r": 35, "easing": "ease", "speech": "Exhale slowly"},
            ],
            "science": (
                "The physiological sigh is the fastest known method to lower acute stress. The double "
                "inhale re-inflates collapsed alveoli, maximising oxygen uptake. The long exhale slows "
                "heart rate via the respiratory sinus arrhythmia mechanism and rapidly lowers CO₂ to "
                "calm the amygdala. Stanford research (Balban et al., 2023) showed it outperforms "
                "mindfulness meditation for real-time stress reduction."
            ),
        },
        "resonance": {
            "title": "Resonance Breathing (5.5 / 5.5)",
            "subtitle": "Breathe at exactly 5.5 breaths per minute — the resonance frequency of the heart.",
            "color1": "#7c6ff0",
            "color2": "#1a0070",
            "phases": [
                {"name": "INHALE",  "duration": 5.5, "start_r": 40, "end_r": 90, "easing": "ease", "speech": "Inhale"},
                {"name": "EXHALE",  "duration": 5.5, "start_r": 90, "end_r": 40, "easing": "ease", "speech": "Exhale"},
            ],
            "science": (
                "Breathing at ~5.5 breaths per minute synchronises the respiratory rhythm with the "
                "Mayer wave oscillations in blood pressure, producing resonance in the cardiovascular "
                "system. This maximises HRV amplitude and baroreflex sensitivity. Clinical studies "
                "show 20 minutes of daily resonance breathing increases RMSSD by 25–35% over 8 weeks, "
                "reduces anxiety scores, and improves cardiac vagal tone in patients with hypertension."
            ),
        },
    }

    cfg          = configs.get(technique_key, configs["box"])
    phases_json  = json.dumps(cfg["phases"])
    color1       = cfg["color1"]
    color2       = cfg["color2"]
    title        = cfg["title"]
    subtitle     = cfg["subtitle"]
    science      = cfg["science"]
    total_cycle  = sum(p["duration"] for p in cfg["phases"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  *{{margin:0;padding:0;box-sizing:border-box}}
  body{{
    background:#0a0e14;color:#edf1f7;
    font-family:'Segoe UI','Space Grotesk',sans-serif;
    display:flex;flex-direction:column;align-items:center;
    padding:18px 12px 24px;min-height:100%;gap:0;
  }}
  h3{{font-size:17px;font-weight:600;margin-bottom:5px;text-align:center}}
  .sub{{color:#a8b3c7;font-size:12px;text-align:center;margin-bottom:18px;line-height:1.5;max-width:360px}}
  .canvas-wrap{{position:relative;width:220px;height:220px}}
  svg{{width:100%;height:100%}}
  .info-row{{display:flex;flex-direction:column;align-items:center;margin-top:14px;gap:3px}}
  .phase-lbl{{font-size:17px;font-weight:700;letter-spacing:.14em;color:{color1}}}
  .timer-lbl{{font-size:34px;font-weight:500;font-family:'Courier New',monospace;color:#edf1f7}}
  .dots{{display:flex;gap:8px;margin-top:10px}}
  .dot{{width:9px;height:9px;border-radius:50%;background:rgba(255,255,255,.18);transition:background .3s}}
  .dot.active{{background:{color1}}}
  .controls{{margin-top:16px;display:flex;gap:10px}}
  button{{
    background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.18);
    color:#edf1f7;padding:7px 22px;border-radius:18px;
    font-size:13px;cursor:pointer;transition:background .2s;
  }}
  button:hover{{background:rgba(255,255,255,.18)}}
  .science-box{{
    margin-top:20px;background:#0d1625;border:1px solid rgba(255,255,255,.07);
    border-radius:10px;padding:14px 16px;max-width:400px;
  }}
  .science-box .sci-title{{font-size:10px;text-transform:uppercase;letter-spacing:.1em;color:{color1};margin-bottom:8px}}
  .science-box p{{font-size:12px;color:#a8b3c7;line-height:1.7;margin:0}}
</style>
</head>
<body>
<h3 style="color:{color1}">{title}</h3>
<p class="sub">{subtitle}</p>

<div class="canvas-wrap">
  <svg viewBox="0 0 220 220" id="bsvg">
    <defs>
      <radialGradient id="rg{technique_key}" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="{color1}" stop-opacity="0.92"/>
        <stop offset="100%" stop-color="{color2}" stop-opacity="0.25"/>
      </radialGradient>
      <filter id="glow{technique_key}" x="-50%" y="-50%" width="200%" height="200%">
        <feGaussianBlur stdDeviation="5" result="blur"/>
        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>
    </defs>
    <!-- static guide ring -->
    <circle cx="110" cy="110" r="102" fill="none"
            stroke="rgba(255,255,255,0.05)" stroke-width="1.5"/>
    <!-- outer pulse ring (animated separately) -->
    <circle id="pulseRing" cx="110" cy="110" r="45"
            fill="none" stroke="{color1}" stroke-width="1.5" opacity="0.25"/>
    <!-- main breathing circle -->
    <circle id="mainC" cx="110" cy="110" r="45"
            fill="url(#rg{technique_key})"
            filter="url(#glow{technique_key})" opacity="0.88"/>
    <!-- inner glow -->
    <circle id="innerC" cx="110" cy="110" r="18"
            fill="{color1}" opacity="0.18"/>
  </svg>
</div>

<div class="info-row">
  <div class="phase-lbl" id="phaseLbl">READY</div>
  <div class="timer-lbl" id="timerLbl">—</div>
</div>

<div class="dots" id="dotsRow"></div>

<div class="controls">
  <button id="toggleBtn" onclick="toggleRunning()">▶ Start</button>
  <button onclick="toggleSpeech()">🔊 Voice</button>
</div>

<div class="science-box">
  <div class="sci-title">Physiological Mechanism</div>
  <p>{science}</p>
</div>

<script>
const phases      = {phases_json};
const COLOR1      = "{color1}";
const totalCycle  = {total_cycle};

const mainC    = document.getElementById('mainC');
const innerC   = document.getElementById('innerC');
const pulseRing= document.getElementById('pulseRing');
const phaseLbl = document.getElementById('phaseLbl');
const timerLbl = document.getElementById('timerLbl');
const dotsRow  = document.getElementById('dotsRow');

// Build phase dots
phases.forEach((p, i) => {{
  const d = document.createElement('div');
  d.className = 'dot' + (i === 0 ? ' active' : '');
  d.id = 'dot' + i;
  dotsRow.appendChild(d);
}});

let running      = false;
let speechOn     = true;
let currentPhase = 0;
let phaseStart   = 0;
let animFrame    = null;
let started      = false;

function easeInOutSine(t) {{
  return -(Math.cos(Math.PI * t) - 1) / 2;
}}
function lerp(a, b, t) {{ return a + (b - a) * t; }}

function speak(text) {{
  if (!speechOn || !('speechSynthesis' in window)) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.rate = 0.82; u.volume = 0.9; u.pitch = 1.0;
  window.speechSynthesis.speak(u);
}}

function toggleRunning() {{
  if (!running) {{
    running = true;
    document.getElementById('toggleBtn').textContent = '⏸ Pause';
    if (!started) {{
      started = true;
      currentPhase = 0;
      phaseStart = performance.now();
      phaseLbl.textContent = phases[0].name;
      speak(phases[0].speech);
    }} else {{
      phaseStart = performance.now() - (phaseStart < 0 ? 0 : 0);
    }}
    animFrame = requestAnimationFrame(animate);
  }} else {{
    running = false;
    document.getElementById('toggleBtn').textContent = '▶ Resume';
    if (animFrame) cancelAnimationFrame(animFrame);
    window.speechSynthesis.cancel();
  }}
}}

function toggleSpeech() {{
  speechOn = !speechOn;
  const btn = event.target;
  btn.textContent = speechOn ? '🔊 Voice' : '🔇 Mute';
  if (!speechOn) window.speechSynthesis.cancel();
}}

function setActiveDot(idx) {{
  for (let i = 0; i < phases.length; i++) {{
    const d = document.getElementById('dot' + i);
    if (d) d.className = 'dot' + (i === idx ? ' active' : '');
  }}
}}

function animate() {{
  if (!running) return;
  const now     = performance.now();
  const elapsed = (now - phaseStart) / 1000;
  const phase   = phases[currentPhase];
  const t       = Math.min(elapsed / phase.duration, 1.0);

  const easedT = (phase.easing === 'ease') ? easeInOutSine(t) : t;
  const r      = lerp(phase.start_r, phase.end_r, easedT);
  const opacity= 0.6 + (r / 95) * 0.32;

  mainC.setAttribute('r',       r.toFixed(1));
  innerC.setAttribute('r',      (r * 0.38).toFixed(1));
  innerC.setAttribute('opacity',(0.12 + (r/95)*0.18).toFixed(2));
  mainC.setAttribute('opacity', opacity.toFixed(2));

  // Pulse ring
  const pulseFactor = 1 + 0.06 * Math.sin(now / 600);
  pulseRing.setAttribute('r', (r * pulseFactor).toFixed(1));
  pulseRing.setAttribute('opacity', (0.15 + (r/95)*0.15).toFixed(2));

  // Countdown
  const remaining = Math.ceil(Math.max(phase.duration - elapsed, 0));
  timerLbl.textContent = remaining + 's';

  if (t >= 1.0) {{
    // Advance to next phase
    currentPhase = (currentPhase + 1) % phases.length;
    phaseStart = now;
    phaseLbl.textContent = phases[currentPhase].name;
    setActiveDot(currentPhase);
    speak(phases[currentPhase].speech);
  }}

  animFrame = requestAnimationFrame(animate);
}}
</script>
</body>
</html>"""


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INIT
# ══════════════════════════════════════════════════════════════════════════════
def _init_state():
    defaults = {
        'logged_in':      False,
        'token':          None,
        'user_name':      "",
        'user_email':     "",
        'page':           "🖥  Live Monitor",
        'last_pdf':       None,
        'last_pdf_time':  None,
        'last_pdf_state': None,
        'last_scan':      None,
        'baseline':       None,
        'auto_technique': None,
        'last_probs':     None,
        'baseline_stats': None,   # v4 hybrid: per-wearer raw-signal calibration (PPG/EDA/ACC mean,std)
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ══════════════════════════════════════════════════════════════════════════════
# LOGIN SCREEN
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.logged_in:
    st.markdown("""
    <div style="text-align:center;margin-top:60px;margin-bottom:8px">
      <svg width="44" height="44" viewBox="0 0 24 24" fill="none"
           style="background:linear-gradient(135deg,#4ce0d2,#7c6ff0);border-radius:11px;padding:8px">
        <path d="M2 12h4l2-7 4 14 3-9 2 5h5" stroke="#0a0e14" stroke-width="2"
              stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <h2 style="margin:10px 0 4px;color:#edf1f7">Bio-Rhythm Forecaster</h2>
      <p style="color:#a8b3c7;font-size:13px;margin:0">Sign in to start your session</p>
    </div>
    """, unsafe_allow_html=True)

    col_l, col_c, col_r = st.columns([1, 1.2, 1])
    with col_c:
        email    = st.text_input("Email", placeholder="you@example.com")
        password = st.text_input("Password", type="password", placeholder="••••••••")
        if st.button("Sign in", use_container_width=True, type="primary"):
            if not email or not password:
                st.error("Enter your email and password.")
            else:
                try:
                    data, status = api_login(email, password)
                    if status == 200:
                        st.session_state.logged_in  = True
                        st.session_state.token      = data['token']
                        st.session_state.user_name  = data['user']['fullName']
                        st.session_state.user_email = data['user']['email']
                        # Load baseline on sign-in
                        bl = api_get_baseline(data['token'])
                        st.session_state.baseline = bl
                        st.rerun()
                    else:
                        st.error(data.get('message', 'Login failed.'))
                except requests.exceptions.ConnectionError:
                    st.error("Cannot reach the backend. Make sure `npm start` is running in the backend folder.")
        st.markdown(
            "<p style='text-align:center;font-size:13px;color:#a8b3c7;margin-top:16px'>"
            "No account? <a href='http://localhost:5000/signup.html' target='_blank' "
            "style='color:#4ce0d2'>Create one</a> in the web dashboard.</p>",
            unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP — post-login
# ══════════════════════════════════════════════════════════════════════════════

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    cfg = load_config()

    # User info
    if USE_HYBRID:
        model_tag = "Hybrid CNN-Transformer v4"
    elif USE_EXTENDED:
        model_tag = "Stacking Ensemble v2"
    elif MODEL_TYPE == "pytorch":
        model_tag = "Deep Learning v3 (legacy)"
    else:
        model_tag = "XGBoost v1"
    st.markdown(f"""
    <div style="padding:16px 0 8px">
      <div style="font-size:11px;color:#a8b3c7;text-transform:uppercase;letter-spacing:.08em">Signed in as</div>
      <div style="font-weight:600;color:#edf1f7;margin-top:4px">{st.session_state.user_name}</div>
      <div style="font-size:12px;color:#a8b3c7">{st.session_state.user_email}</div>
      <div style="font-size:10px;color:#4ce0d2;margin-top:4px">Model: {model_tag}</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Sign out", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

    st.markdown("---")

    # Navigation
    PAGE_OPTIONS = [
        "🖥  Live Monitor",
        "📊  My History",
        "🫁  Interventions",
        "📄  Clinical Report",
        "⚙️  Settings",
    ]
    page = st.radio("Navigate", PAGE_OPTIONS, index=PAGE_OPTIONS.index(st.session_state.get('page', PAGE_OPTIONS[0])))
    st.session_state.page = page

    # Live Monitor controls — only shown on that page
    if "Live Monitor" in page:
        st.markdown("---")
        st.subheader("Device")
        saved_com = cfg.get("com_port", "COM5")
        com_port  = st.text_input("USB COM Port", saved_com)

        # v4 hybrid model requires a one-time per-wearer calibration before
        # any prediction can run. Gate the Start button on it.
        needs_calibration = USE_HYBRID and st.session_state.get('baseline_stats') is None
        calibrate_btn = False
        if USE_HYBRID:
            st.markdown("---")
            st.subheader("🧭 Subject Calibration")
            if needs_calibration:
                st.warning(
                    "Required for this model. Sit still and relax, then run a "
                    "one-time 60 s calibration for this wearer before starting a session."
                )
                calibrate_btn = st.button("🎯 Run 60 s calibration", use_container_width=True)
            else:
                st.success("✅ Calibrated for this session.")
                calibrate_btn = st.button("🔄 Re-calibrate", use_container_width=True)

        st.markdown("---")
        st.subheader("Mode")
        mode = st.radio("Session type", [
            "♾  Continuous live tracking",
            "🩺  2-Minute Clinical Scan",
            "📄  60-Second PDF Snapshot",
        ])
        deep_scan    = "Clinical" in mode
        pdf_snapshot = "PDF" in mode

        if deep_scan:
            st.info("Runs for exactly **2 minutes** (12 × 10 s), then shows your intervention.")
        elif pdf_snapshot:
            st.info("Records 60 seconds and generates a 4-page downloadable PDF.")
        else:
            st.info("Streams live until you stop it.")

        st.markdown("---")
        start = st.button(
            "▶ Start session", use_container_width=True, type="primary",
            disabled=needs_calibration,
            help="Run calibration above first." if needs_calibration else None,
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LIVE MONITOR
# ══════════════════════════════════════════════════════════════════════════════
if "Live Monitor" in st.session_state.page:
    st.markdown("""
    <div class="page-header">
      <svg width="32" height="32" viewBox="0 0 24 24" fill="none"
           style="background:linear-gradient(135deg,#4ce0d2,#7c6ff0);border-radius:8px;padding:5px;flex-shrink:0">
        <path d="M2 12h4l2-7 4 14 3-9 2 5h5" stroke="#0a0e14" stroke-width="2"
              stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <div>
        <h2 style="margin:0;font-size:20px">Autonomic Nervous System Monitor</h2>
        <p style="margin:0;color:#a8b3c7;font-size:12px">Live biometric tracking via ESP32</p>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    alert_ph    = st.empty()
    progress_ph = st.empty()
    conf_ph     = st.empty()

    c1, c2, c3, c4 = st.columns(4)
    with c1: state_ph  = st.empty()
    with c2: hr_ph     = st.empty()
    with c3: motion_ph = st.empty()
    with c4: rmssd_ph  = st.empty()

    st.markdown("##### Live feed")
    chart_ph        = st.empty()
    st.markdown("---")
    intervention_ph = st.empty()

    render_metrics("", 0, 0, 0, 0, initializing=True)

    # ── v4 hybrid: one-time per-wearer calibration (sit still ~60 s) ────────
    if USE_HYBRID and calibrate_btn:
        try:
            ser = serial.Serial(com_port, 115200, timeout=1)
        except Exception as e:
            st.error(f"Could not open {com_port}: {e}")
            st.stop()

        for _ in range(15):
            ser.readline()  # flush startup garbage

        calib_rows = []
        calib_progress = st.progress(0, text="Calibrating — please sit still and relax…")
        while len(calib_rows) < WINDOW:  # WINDOW = 4200 samples = 60 s @ 70 Hz
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if not line:
                continue
            try:
                vals = [float(x) for x in line.split(',')]
            except ValueError:
                continue
            if len(vals) != 6:
                continue
            calib_rows.append(vals)
            calib_progress.progress(
                len(calib_rows) / WINDOW,
                text=f"Calibrating: {len(calib_rows)}/{WINDOW} samples ({len(calib_rows)/70:.0f}s / 60s)"
            )
        ser.close()

        df_baseline = pd.DataFrame(calib_rows, columns=['Time', 'ECG', 'EDA', 'ACC_X', 'ACC_Y', 'ACC_Z'])
        stats = calibrate_subject(df_baseline)
        calib_progress.empty()
        st.success(
            f"✅ Calibration complete for this wearer — "
            f"PPG μ={stats['ppg'][0]:.3f}, EDA μ={stats['eda'][0]:.3f}, ACC μ={stats['acc'][0]:.3f}. "
            f"You can now start a session."
        )
        st.rerun()

    if start:
        try:
            ser = serial.Serial(com_port, 115200, timeout=1)
        except Exception as e:
            st.error(f"Could not open {com_port}: {e}")
            st.stop()

        buffer          = deque(maxlen=WINDOW)
        pred_history    = deque(maxlen=SCAN_INTERVALS)
        hr_history      = []
        rmssd_history   = []
        lf_hf_history   = []
        rows_since_pred = 0
        intervals_done  = 0
        last_probs      = np.zeros(4)

        for _ in range(15):
            ser.readline()   # flush startup garbage

        while True:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if not line:
                continue
            try:
                vals = [float(x) for x in line.split(',')]
            except ValueError:
                continue
            if len(vals) != 6:
                continue

            buffer.append(vals)
            rows_since_pred += 1

                        # ── PDF snapshot ────────────────────────────────────────────────
            SNAP_N = WINDOW if USE_HYBRID else 700   # v4 needs the full 60 s window

            if pdf_snapshot and len(buffer) < SNAP_N and rows_since_pred % 70 == 0:
                progress_ph.progress(len(buffer) / SNAP_N,
                                     text=f"Recording snapshot: {len(buffer)/70:.0f}s / {SNAP_N/70:.0f}s")

            if pdf_snapshot and len(buffer) >= SNAP_N:
                progress_ph.empty()
                df = pd.DataFrame(list(buffer)[-SNAP_N:],
                                  columns=['Time', 'ECG', 'EDA', 'ACC_X', 'ACC_Y', 'ACC_Z'])
                feats, hr_val, acc_std, rmssd_v, pnn50_v, lf_hf_v = do_extract(df)
                pred, probs = predict_with_proba(df, feats)
                if pred is None:
                    ser.close()
                    st.error("⚠️ This model needs a one-time subject calibration before it can predict. "
                              "Run **Subject Calibration** in the sidebar, then start the snapshot again.")
                    st.stop()
                state_t = LABELS[pred] if acc_std < 0.04 else "Moving (Paused)"

                pdf_buf = pdf_report_full(
                    df, state_t, pred, hr_val, acc_std, rmssd_v,
                    pnn50_v, lf_hf_v, probs,
                    cfg.get("pdf_name", st.session_state.user_name)
                )
                ser.close()

                # Store for Clinical Report page
                st.session_state.last_pdf       = pdf_buf.getvalue()
                st.session_state.last_pdf_time  = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
                st.session_state.last_pdf_state = state_t

                st.success("✅ 60-second snapshot complete!")
                st.download_button(
                    "📥 Download 4-Page Clinical Report",
                    data=pdf_buf,
                    file_name="BioRhythm_Clinical.pdf",
                    mime="application/pdf"
                )
                api_save_reading(st.session_state.token, {
                    "stateLabel": state_t, "stateIndex": pred,
                    "hrBpm": hr_val, "motionG": round(acc_std, 4),
                    "rmssdMs": round(rmssd_v, 4), "pnn50": round(pnn50_v, 2),
                    "lfHfRatio": round(lf_hf_v, 4),
                    "stateProbabilities": {LABELS[i]: round(float(p), 4) for i, p in enumerate(probs)}
                })
                st.stop()

            # ── Every second: update chart + motion check ───────────────────
            if rows_since_pred % 70 == 0 and len(buffer) > 70:
                df_plot = pd.DataFrame(list(buffer),
                                       columns=['Time', 'ECG', 'EDA', 'ACC_X', 'ACC_Y', 'ACC_Z'])
                tail = df_plot[['ECG', 'EDA']].tail(210).copy()
                mn, mx = tail.min(), tail.max()
                rng = mx - mn; rng[rng == 0] = 1
                tail = (tail - mn) / rng
                chart_ph.line_chart(tail, height=200, use_container_width=True)

                acc_m   = np.sqrt(df_plot['ACC_X']**2 + df_plot['ACC_Y']**2 + df_plot['ACC_Z']**2)
                cur_std = float(np.std(acc_m.tail(70)))
                if cur_std >= 0.04:
                    alert_ph.markdown(
                        '<div class="motion-alert">🚨 MOVEMENT DETECTED — Prediction paused to prevent artifact bias</div>',
                        unsafe_allow_html=True)
                else:
                    alert_ph.empty()

            # ── Every 10 seconds: AI prediction ────────────────────────────
            if len(buffer) == WINDOW and rows_since_pred >= SLIDE:
                rows_since_pred = 0
                df = pd.DataFrame(list(buffer),
                                  columns=['Time', 'ECG', 'EDA', 'ACC_X', 'ACC_Y', 'ACC_Z'])
                feats, hr_val, acc_std, rmssd_v, pnn50_v, lf_hf_v = do_extract(df)

                if acc_std >= 0.04:
                    render_metrics("Moving 🚶", 0, hr_val, acc_std, rmssd_v,
                                   probs=last_probs, baseline=st.session_state.baseline)
                    continue

                pred, probs = predict_with_proba(df, feats)
                if pred is None:
                    ser.close()
                    st.error("⚠️ This model needs a one-time subject calibration before it can predict. "
                              "Run **Subject Calibration** in the sidebar, then start your session again.")
                    st.stop()
                last_probs = probs
                state_t = LABELS[pred]

                render_metrics(state_t, pred, hr_val, acc_std, rmssd_v,
                               probs=probs, baseline=st.session_state.baseline)

                api_save_reading(st.session_state.token, {
                    "stateLabel": state_t, "stateIndex": pred,
                    "hrBpm": hr_val, "motionG": round(acc_std, 4),
                    "rmssdMs": round(rmssd_v, 4), "pnn50": round(pnn50_v, 2),
                    "lfHfRatio": round(lf_hf_v, 4),
                    "stateProbabilities": {LABELS[i]: round(float(p), 4) for i, p in enumerate(probs)}
                })

                # ── 2-Minute Clinical Scan logic ────────────────────────────
                if deep_scan:
                    intervals_done += 1
                    pred_history.append(pred)
                    hr_history.append(hr_val)
                    rmssd_history.append(rmssd_v)
                    lf_hf_history.append(lf_hf_v)

                    progress_ph.progress(
                        intervals_done / SCAN_INTERVALS,
                        text=f"Clinical scan: {intervals_done}/{SCAN_INTERVALS} windows ({intervals_done*10}s / 120s)"
                    )

                    if intervals_done >= SCAN_INTERVALS:
                        dominant_idx   = Counter(pred_history).most_common(1)[0][0]
                        dominant_label = LABELS[dominant_idx]
                        avg_hr         = round(float(np.mean(hr_history)), 1)
                        avg_rmssd      = round(float(np.mean(rmssd_history)), 4)
                        avg_lf_hf      = round(float(np.mean(lf_hf_history)), 4)
                        avg_probs      = (np.mean([
                            [1 if j == p else 0 for j in range(4)]
                            for p in pred_history
                        ], axis=0)).tolist()

                        api_save_session(st.session_state.token, {
                            "durationS": 120,
                            "dominantState": dominant_label,
                            "avgHrBpm": avg_hr,
                            "avgRmssd": avg_rmssd,
                            "avgLfHf": avg_lf_hf,
                            "readingCount": SCAN_INTERVALS,
                            "stateProbabilities": {LABELS[i]: round(float(p), 4)
                                                   for i, p in enumerate(avg_probs)}
                        })

                        # Update personal baseline
                        sessions = api_get_sessions(st.session_state.token)
                        if len(sessions) >= 5:
                            all_r = api_get_all_readings(st.session_state.token, limit=200)
                            if all_r:
                                rmssd_vals = [r['rmssd_ms'] for r in all_r if r.get('rmssd_ms')]
                                lf_vals    = [r['lf_hf_ratio'] for r in all_r if r.get('lf_hf_ratio')]
                                hr_vals    = [r['hr_bpm'] for r in all_r if r.get('hr_bpm')]
                                if rmssd_vals:
                                    bl_payload = {
                                        "avgRmssd":    round(float(np.mean(rmssd_vals)), 4),
                                        "avgLfHf":     round(float(np.mean(lf_vals)), 4) if lf_vals else None,
                                        "avgHrBpm":    round(float(np.mean(hr_vals)), 1) if hr_vals else None,
                                        "sessionCount": len(sessions)
                                    }
                                    api_save_baseline(st.session_state.token, bl_payload)
                                    st.session_state.baseline = bl_payload

                        # Store scan result
                        st.session_state.last_scan = {
                            "dominant_label": dominant_label,
                            "avg_hr": avg_hr,
                            "avg_rmssd": avg_rmssd,
                            "avg_lf_hf": avg_lf_hf,
                        }

                        progress_ph.empty()
                        st.success(f"✅ 2-Minute scan complete — Dominant state: **{dominant_label}**")

                        col_a, col_b, col_c = st.columns(3)
                        col_a.metric("Avg HR",    f"{avg_hr} bpm")
                        col_b.metric("Avg RMSSD", f"{avg_rmssd:.1f} ms")
                        col_c.metric("Avg LF/HF", f"{avg_lf_hf:.2f}")

                        # Auto-launch box breathing for stress
                        if "Stressed" in dominant_label:
                            st.session_state.auto_technique = "box"

                        # Show inline breathing animation for result
                        technique_map = {
                            'Stressed':   'box',
                            'Baseline':   '478',
                            'Amusement':  'resonance',
                            'Meditation': 'resonance',
                        }
                        for k, v in technique_map.items():
                            if k in dominant_label:
                                tkey = v; break
                        else:
                            tkey = 'box'

                        intervention_ph.empty()
                        components.html(
                            breathing_component_html(tkey),
                            height=640, scrolling=False
                        )
                        ser.close()
                        st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MY HISTORY
# ══════════════════════════════════════════════════════════════════════════════
elif "History" in st.session_state.page:
    st.markdown("<h2 style='margin-bottom:4px'>📊 My History</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#a8b3c7;font-size:13px;margin-bottom:20px'>All biometric readings and clinical sessions</p>", unsafe_allow_html=True)

    with st.spinner("Loading your data…"):
        readings = api_get_all_readings(st.session_state.token, limit=1000)
        sessions = api_get_sessions(st.session_state.token)

    if not readings:
        st.info("No readings found yet. Complete your first session to see history.")
    else:
        df_r = pd.DataFrame(readings)
        df_r['recorded_at'] = pd.to_datetime(df_r['recorded_at'])
        df_r['hr_bpm']      = pd.to_numeric(df_r['hr_bpm'],    errors='coerce')
        df_r['rmssd_ms']    = pd.to_numeric(df_r['rmssd_ms'],  errors='coerce')
        df_r['lf_hf_ratio'] = pd.to_numeric(df_r['lf_hf_ratio'], errors='coerce')

        # ── Summary KPIs ──────────────────────────────────────────────────
        total_readings  = len(df_r)
        stress_pct      = (df_r['state_label'].str.contains('Stress').sum() / total_readings) * 100
        avg_rmssd_all   = df_r['rmssd_ms'].dropna().mean()
        total_sessions  = len(sessions)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Readings",  total_readings)
        k2.metric("Total Sessions",  total_sessions)
        k3.metric("Avg RMSSD",       f"{avg_rmssd_all:.1f} ms" if not np.isnan(avg_rmssd_all) else "—")
        k4.metric("Stress Rate",     f"{stress_pct:.0f}%")

        st.markdown("---")

        # ── Auto-generated insights ────────────────────────────────────────
        st.markdown("### 🔍 Personalised Insights")
        insights = []

        # Time-of-day stress pattern
        if len(df_r) >= 10:
            df_r['hour'] = df_r['recorded_at'].dt.hour
            stressed     = df_r[df_r['state_label'].str.contains('Stress')]
            if len(stressed) >= 5:
                hour_counts = stressed['hour'].value_counts()
                peak_hour   = int(hour_counts.idxmax())
                tod_pct     = (len(stressed) / len(df_r)) * 100
                ampm        = "AM" if peak_hour < 12 else "PM"
                hr12        = peak_hour % 12 or 12
                insights.append(
                    f"Stress was detected **{tod_pct:.0f}%** of the time across your sessions. "
                    f"Your peak stress hour is typically around **{hr12}:00 {ampm}** — "
                    f"consider scheduling a breathing break or mindfulness pause during this window."
                )

        # RMSSD trend (last 7 days vs previous 7 days)
        if len(df_r) >= 20:
            now_ts  = df_r['recorded_at'].max()
            last7   = df_r[df_r['recorded_at'] > (now_ts - pd.Timedelta(days=7))]['rmssd_ms'].dropna()
            prev7   = df_r[
                (df_r['recorded_at'] <= (now_ts - pd.Timedelta(days=7))) &
                (df_r['recorded_at'] >  (now_ts - pd.Timedelta(days=14)))
            ]['rmssd_ms'].dropna()
            if len(last7) >= 5 and len(prev7) >= 5:
                chg = (last7.mean() - prev7.mean()) / (prev7.mean() + 1e-9) * 100
                if chg > 5:
                    insights.append(
                        f"Your RMSSD has **improved by {chg:.0f}%** over the past 7 days "
                        f"compared to the prior week ({prev7.mean():.1f} ms → {last7.mean():.1f} ms), "
                        f"indicating better autonomic recovery and reduced physiological load."
                    )
                elif chg < -5:
                    insights.append(
                        f"Your RMSSD has **declined by {abs(chg):.0f}%** this week "
                        f"({prev7.mean():.1f} ms → {last7.mean():.1f} ms). "
                        f"This may reflect accumulated fatigue or increased stress. "
                        f"Prioritise sleep and resonance breathing today."
                    )

        # Dominant state overall
        dom_state = df_r['state_label'].mode().iloc[0] if len(df_r) > 0 else "Unknown"
        dom_pct   = (df_r['state_label'] == dom_state).sum() / len(df_r) * 100
        insights.append(
            f"Your most frequent detected state is **{dom_state}** ({dom_pct:.0f}% of readings). "
            + (
                "Consistent relaxed baseline is ideal for long-term health."
                if "Baseline" in dom_state else
                "Regular breathing exercises can help shift this pattern toward more parasympathetic dominance."
            )
        )

        # Best time of day for baseline
        if len(df_r) >= 15:
            df_r['tod_label'] = pd.cut(df_r['hour'],
                                        bins=[0, 6, 12, 17, 21, 24],
                                        labels=['Night', 'Morning', 'Afternoon', 'Evening', 'Late Night'],
                                        right=False)
            grp = df_r[df_r['state_label'].str.contains('Baseline')].groupby('tod_label', observed=True)
            if len(grp) > 0:
                best_tod = grp['rmssd_ms'].mean().idxmax()
                insights.append(
                    f"Your autonomic nervous system shows its best recovery during the **{best_tod}** — "
                    f"this is your optimal window for deep work, creative tasks, or mindfulness practice."
                )

        if not insights:
            insights.append("Collect more sessions to unlock personalised insights — aim for at least 5 sessions.")

        for insight in insights:
            st.markdown(f'<div class="insight-card"><p>💡 {insight}</p></div>', unsafe_allow_html=True)

        st.markdown("---")

        # ── Charts ─────────────────────────────────────────────────────────
        tab1, tab2, tab3 = st.tabs(["State Distribution", "HR Trend", "RMSSD Trend"])

        with tab1:
            st.markdown("##### State Distribution (all time)")
            state_counts = df_r['state_label'].value_counts()
            fig, ax = plt.subplots(figsize=(6, 4))
            fig.patch.set_facecolor('#0a0e14')
            ax.set_facecolor('#121826')
            wedges, texts, autotexts = ax.pie(
                state_counts.values,
                labels=None,
                autopct=lambda p: f'{p:.1f}%' if p > 3 else '',
                colors=[COLORS[i] for i, l in enumerate(LABELS) if l in state_counts.index]
                       + ['#555'],
                startangle=140, pctdistance=0.75,
                wedgeprops=dict(linewidth=1.5, edgecolor='#0a0e14')
            )
            for at in autotexts:
                at.set_color('#0a0e14'); at.set_fontsize(9); at.set_fontweight('bold')
            ax.legend(state_counts.index, loc='lower center', fontsize=8,
                      labelcolor='#a8b3c7', facecolor='#121826', edgecolor='#2a3550',
                      ncol=2, bbox_to_anchor=(0.5, -0.18))
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with tab2:
            st.markdown("##### Heart Rate Over Time")
            hr_series = df_r.dropna(subset=['hr_bpm']).set_index('recorded_at')['hr_bpm'].sort_index()
            fig, ax = plt.subplots(figsize=(9, 3.5))
            fig.patch.set_facecolor('#0a0e14')
            ax.set_facecolor('#121826')
            ax.plot(hr_series.index, hr_series.values, color='#ff6b6b', linewidth=1.1, alpha=.9)
            ax.fill_between(hr_series.index, hr_series.values, alpha=.15, color='#ff6b6b')
            ax.axhline(hr_series.mean(), color='#f2b84b', linewidth=1, linestyle='--', alpha=.7)
            ax.set_ylabel("HR (bpm)", color='#a8b3c7', fontsize=9)
            ax.tick_params(colors='#a8b3c7', labelsize=8)
            for sp in ax.spines.values(): sp.set_color('#1e2535')
            ax.grid(True, color='#1e2535', linewidth=.4, alpha=.6)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with tab3:
            st.markdown("##### RMSSD Over Time")
            rm_series = df_r.dropna(subset=['rmssd_ms']).set_index('recorded_at')['rmssd_ms'].sort_index()
            fig, ax = plt.subplots(figsize=(9, 3.5))
            fig.patch.set_facecolor('#0a0e14')
            ax.set_facecolor('#121826')
            ax.plot(rm_series.index, rm_series.values, color='#4ce0d2', linewidth=1.1, alpha=.9)
            ax.fill_between(rm_series.index, rm_series.values, alpha=.15, color='#4ce0d2')
            ax.axhline(rm_series.mean(), color='#7c6ff0', linewidth=1, linestyle='--', alpha=.7)
            ax.axhspan(20, 50, alpha=.07, color='#4ce0d2', label='Healthy range (20–50 ms)')
            ax.set_ylabel("RMSSD (ms)", color='#a8b3c7', fontsize=9)
            ax.tick_params(colors='#a8b3c7', labelsize=8)
            for sp in ax.spines.values(): sp.set_color('#1e2535')
            ax.grid(True, color='#1e2535', linewidth=.4, alpha=.6)
            ax.legend(fontsize=8, labelcolor='#a8b3c7', facecolor='#121826', edgecolor='#1e2535')
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.markdown("---")

        # ── Full readings table ────────────────────────────────────────────
        st.markdown("### 📋 All Readings")
        display_df = df_r[['recorded_at', 'state_label', 'hr_bpm', 'rmssd_ms',
                            'lf_hf_ratio', 'motion_g']].copy()
        display_df.columns = ['Timestamp', 'State', 'HR (bpm)', 'RMSSD (ms)', 'LF/HF', 'Motion (G)']
        display_df['Timestamp'] = display_df['Timestamp'].dt.strftime("%Y-%m-%d %H:%M")
        st.dataframe(display_df, use_container_width=True, height=300)

        csv_buf = io.StringIO()
        display_df.to_csv(csv_buf, index=False)
        st.download_button(
            "📥 Download Full History as CSV",
            data=csv_buf.getvalue().encode(),
            file_name="biorhythm_history.csv",
            mime="text/csv"
        )

        # ── Clinical sessions cards ────────────────────────────────────────
        if sessions:
            st.markdown("---")
            st.markdown("### 🩺 Clinical Scan Sessions")
            for sess in sessions[:30]:
                started = pd.to_datetime(sess.get('started_at', '')).strftime("%b %d %Y, %H:%M") \
                          if sess.get('started_at') else "Unknown"
                dom   = sess.get('dominant_state', '—')
                col   = COLORS[LABELS.index(dom)] if dom in LABELS else '#a8b3c7'
                with st.expander(f"📅 {started}  —  {dom}", expanded=False):
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Avg HR",    f"{float(sess.get('avg_hr_bpm') or 0):.1f} bpm")
                    c2.metric("Avg RMSSD", f"{float(sess.get('avg_rmssd') or 0):.1f} ms")
                    c3.metric("Avg LF/HF", f"{float(sess.get('avg_lf_hf') or 0):.3f}")
                    st.markdown(
                        f'<span style="color:{col};font-weight:600;font-size:13px">'
                        f'Dominant: {dom}</span>  ·  '
                        f'<span style="color:#a8b3c7;font-size:12px">'
                        f'{int(sess.get("reading_count", 0))} windows × 10 s</span>',
                        unsafe_allow_html=True
                    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: INTERVENTIONS
# ══════════════════════════════════════════════════════════════════════════════
elif "Interventions" in st.session_state.page:
    st.markdown("<h2 style='margin-bottom:4px'>🫁 Breathing Interventions</h2>", unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#a8b3c7;font-size:13px;margin-bottom:20px'>"
        "Clinically grounded breathing techniques with real-time animation and voice guidance. "
        "Each technique activates the parasympathetic nervous system via different mechanisms.</p>",
        unsafe_allow_html=True
    )

    TECHNIQUE_OPTIONS = {
        "📦 Box Breathing (4-4-4-4)":        "box",
        "🌬️ 4-7-8 Breathing":               "478",
        "😮‍💨 Physiological Sigh":            "physio",
        "〰️ Resonance Breathing (5.5 / 5.5)": "resonance",
    }

    # Auto-select box breathing if coming from a stressed clinical scan
    auto_key = st.session_state.get('auto_technique')
    if auto_key:
        default_label = next((k for k, v in TECHNIQUE_OPTIONS.items() if v == auto_key),
                             list(TECHNIQUE_OPTIONS.keys())[0])
        st.info("🚨 High stress was detected in your last scan. Box Breathing has been auto-selected.")
        st.session_state.auto_technique = None  # clear after showing
    else:
        default_label = list(TECHNIQUE_OPTIONS.keys())[0]

    cfg_saved      = load_config()
    saved_pref     = cfg_saved.get("preferred_technique", default_label)
    options_list   = list(TECHNIQUE_OPTIONS.keys())
    default_idx    = options_list.index(saved_pref) if saved_pref in options_list else 0

    chosen_label = st.radio(
        "Choose technique:",
        options_list,
        index=default_idx,
        horizontal=True
    )
    technique_key = TECHNIQUE_OPTIONS[chosen_label]

    st.markdown("---")

    # Render the breathing component (full interactive HTML with JS + speech)
    components.html(
        breathing_component_html(technique_key),
        height=660,
        scrolling=False
    )

    st.markdown(
        "<p style='color:#4a5568;font-size:11px;text-align:center;margin-top:8px'>"
        "Enable browser audio permissions for voice guidance. "
        "Click ▶ Start inside the component to begin.</p>",
        unsafe_allow_html=True
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CLINICAL REPORT
# ══════════════════════════════════════════════════════════════════════════════
elif "Clinical Report" in st.session_state.page:
    st.markdown("<h2 style='margin-bottom:4px'>📄 Clinical Report</h2>", unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#a8b3c7;font-size:13px;margin-bottom:20px'>"
        "Download your 4-page clinical PDF generated from the most recent PDF Snapshot session.</p>",
        unsafe_allow_html=True
    )

    last_pdf   = st.session_state.get('last_pdf')
    last_time  = st.session_state.get('last_pdf_time')
    last_state = st.session_state.get('last_pdf_state')

    if last_pdf:
        st.success(f"✅ Report ready — generated at **{last_time}**")
        st.markdown(f"""
        <div class="session-card">
          <div style="font-size:12px;color:#a8b3c7;margin-bottom:8px">LAST SNAPSHOT REPORT</div>
          <div style="font-size:15px;font-weight:600;color:#edf1f7">{last_state or '—'}</div>
          <div style="font-size:12px;color:#a8b3c7;margin-top:4px">{last_time}</div>
        </div>
        """, unsafe_allow_html=True)

        st.download_button(
            label="📥 Download 4-Page Clinical PDF",
            data=last_pdf,
            file_name=f"BioRhythm_Report_{(last_time or 'snapshot').replace(' ', '_').replace(':', '-')}.pdf",
            mime="application/pdf",
            use_container_width=True,
            type="primary"
        )
    else:
        st.info(
            "No PDF report has been generated in this session yet.\n\n"
            "**To generate one:** Go to **Live Monitor → 📄 10-Second PDF Snapshot** and click **Start session**. "
            "After 10 seconds the report will be generated and available here."
        )

    # Show past sessions summary
    st.markdown("---")
    st.markdown("### 🩺 Session History Summary")

    with st.spinner("Loading sessions…"):
        sessions = api_get_sessions(st.session_state.token)

    if not sessions:
        st.info("No clinical scan sessions completed yet.")
    else:
        for i, sess in enumerate(sessions[:20]):
            started = pd.to_datetime(sess.get('started_at', '')).strftime("%b %d %Y, %H:%M") \
                      if sess.get('started_at') else "—"
            dom = sess.get('dominant_state', '—')
            col = COLORS[LABELS.index(dom)] if dom in LABELS else '#a8b3c7'
            st.markdown(f"""
            <div class="session-card">
              <div style="display:flex;justify-content:space-between;align-items:flex-start">
                <div>
                  <div style="font-size:11px;color:#a8b3c7">SESSION {i+1}  ·  {started}</div>
                  <div style="font-size:15px;font-weight:600;color:{col};margin-top:4px">{dom}</div>
                </div>
                <div style="text-align:right;font-size:12px;color:#a8b3c7;font-family:'JetBrains Mono',monospace">
                  HR: {float(sess.get('avg_hr_bpm') or 0):.0f} bpm<br>
                  RMSSD: {float(sess.get('avg_rmssd') or 0):.1f} ms<br>
                  LF/HF: {float(sess.get('avg_lf_hf') or 0):.3f}
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SETTINGS
# ══════════════════════════════════════════════════════════════════════════════
elif "Settings" in st.session_state.page:
    st.markdown("<h2 style='margin-bottom:4px'>⚙️ Settings</h2>", unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#a8b3c7;font-size:13px;margin-bottom:20px'>"
        "Preferences are saved to <code>user_config.json</code> in the app directory.</p>",
        unsafe_allow_html=True
    )

    cfg_now = load_config()

    with st.form("settings_form"):
        st.markdown("#### Device")
        com_port_val = st.text_input(
            "USB COM Port",
            value=cfg_now.get("com_port", "COM5"),
            help="The serial port your ESP32 is connected to (e.g. COM5, /dev/ttyUSB0)"
        )

        st.markdown("#### Breathing")
        technique_opts = [
            "📦 Box Breathing (4-4-4-4)",
            "🌬️ 4-7-8 Breathing",
            "😮‍💨 Physiological Sigh",
            "〰️ Resonance Breathing (5.5 / 5.5)",
        ]
        current_tech = cfg_now.get("preferred_technique", technique_opts[0])
        tech_idx = technique_opts.index(current_tech) if current_tech in technique_opts else 0
        preferred_tech = st.selectbox(
            "Default breathing technique (shown on Interventions page)",
            technique_opts,
            index=tech_idx
        )

        st.markdown("#### PDF Reports")
        pdf_name_val = st.text_input(
            "Name to print on PDF reports",
            value=cfg_now.get("pdf_name", st.session_state.user_name),
            help="Appears in the 'Patient' field of clinical PDF reports"
        )

        st.markdown("#### Personal Baseline")
        bl = st.session_state.get('baseline')
        if bl and isinstance(bl, dict):
            bl_rmssd = float(bl.get('avg_rmssd') or 0)
            bl_lf_hf = float(bl.get('avg_lf_hf') or 0)
            bl_hr    = float(bl.get('avg_hr_bpm') or 0)
            bl_n     = int(bl.get('session_count') or 0)
            st.info(
                f"**Personal baseline** computed from {bl_n} sessions:\n\n"
                f"- Avg RMSSD: **{bl_rmssd:.1f} ms**\n"
                f"- Avg LF/HF: **{bl_lf_hf:.3f}**\n"
                f"- Avg HR: **{bl_hr:.0f} bpm**\n\n"
                f"Green/amber/red indicators on the Live Monitor are relative to these values. "
                f"Baseline updates automatically after each session once you have ≥ 5 sessions."
            )
        else:
            st.info(
                "Personal baseline not yet established. "
                "Complete **5 or more clinical scans** to unlock personalised HRV indicators."
            )

        submitted = st.form_submit_button("💾 Save Settings", use_container_width=True, type="primary")
        if submitted:
            new_cfg = {
                "com_port":            com_port_val,
                "preferred_technique": preferred_tech,
                "pdf_name":            pdf_name_val,
            }
            save_config(new_cfg)
            st.success("✅ Settings saved successfully!")
            st.rerun()

    st.markdown("---")
    st.markdown("#### About")
    if USE_HYBRID:
        model_desc = "Hybrid CNN-Transformer v4 (raw signal + hand-crafted fusion, subject-calibrated)"
        feat_desc  = "raw 3-channel (1,3,4200) + 12 hand-crafted, subject-adversarial trained"
    elif MODEL_TYPE == "pytorch":
        model_desc = "Deep Learning v3 (legacy, raw-only)"
        feat_desc  = "22 (extended)" if USE_EXTENDED else "17 (original)"
    elif USE_EXTENDED:
        model_desc = "Stacking Ensemble (RF + LightGBM + SVM → LR)"
        feat_desc  = "22 (extended)"
    else:
        model_desc = "XGBoost v1 (fallback)"
        feat_desc  = "17 (original)"

    calib_line = ""
    if USE_HYBRID:
        calib_status = "✅ Calibrated this session" if st.session_state.get('baseline_stats') is not None else "⚠️ Not calibrated yet"
        calib_line = f"Calibration: <b style='color:#edf1f7'>{calib_status}</b><br>"

    st.markdown(f"""
    <div class="session-card">
      <div style="font-size:13px;color:#a8b3c7;line-height:1.8">
        <b style="color:#4ce0d2">Bio-Rhythm Forecaster</b> v2.0<br>
        Model: <b style="color:#edf1f7">{model_desc}</b><br>
        Feature dimensions: <b style="color:#edf1f7">{feat_desc}</b><br>
        {calib_line}
        Signal source: <b style="color:#edf1f7">ESP32 @ 115200 baud, 70 Hz</b><br>
        Backend: <b style="color:#edf1f7">Node.js + PostgreSQL @ {BACKEND}</b>
      </div>
    </div>
    """, unsafe_allow_html=True)