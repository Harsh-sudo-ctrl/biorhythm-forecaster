#!/usr/bin/env python3
"""
Bio-Rhythm Forecaster — Stacking Ensemble Training Script
==========================================================
Trains on the WESAD dataset with an extended 22-feature set and saves
the stacking ensemble + scaler so the Streamlit app can load them.

Usage:
  python train_model.py --wesad_path /path/to/WESAD

Outputs:
  stacking_model.pkl      — sklearn StackingClassifier (RF + LightGBM + SVM → LR)
  wesad_scaler_v2.pkl     — StandardScaler fitted on all training subjects

WESAD dataset structure expected:
  <wesad_path>/S2/S2.pkl
  <wesad_path>/S3/S3.pkl
  ... (S12 excluded due to known data issues)

Labels in WESAD:
  0 = not defined  →  excluded
  1 = Baseline     →  class 0
  2 = Stress       →  class 1
  3 = Amusement    →  class 2
  4 = Meditation   →  class 3
"""

import argparse
import os
import pickle
import warnings
import numpy as np
import joblib
from collections import Counter
from scipy.interpolate import interp1d
from scipy.signal import welch, butter, filtfilt, find_peaks, decimate
from scipy.stats import skew, kurtosis as sp_kurtosis
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb

warnings.filterwarnings('ignore')

# ── Configuration ──────────────────────────────────────────────────────────────
SUBJECTS      = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
FS_ORIG       = 700    # WESAD chest signal sampling rate (Hz)
FS_TARGET     = 70     # Target sampling rate matching the ESP32 device
DOWNSAMPLE_Q  = FS_ORIG // FS_TARGET   # = 10
WINDOW        = FS_TARGET * 60         # 4200 samples = 60 seconds
SLIDE         = FS_TARGET * 10         # 700 samples  = 10 seconds
LABEL_NAMES   = ['Baseline', 'Stress', 'Amusement', 'Meditation']

# ── DSP Helpers ───────────────────────────────────────────────────────────────

def downsample_signal(sig, q=DOWNSAMPLE_Q):
    """Anti-aliased downsampling via scipy.signal.decimate."""
    return decimate(sig.astype(float), q=q, ftype='iir', zero_phase=True)


def hrv_bands(rr):
    """Return (lf, hf, lf_hf) from an RR interval array (seconds)."""
    if len(rr) < 10:
        return 0.0, 0.0, 0.0
    t = np.cumsum(rr); t -= t[0]
    f_interp = interp1d(t, rr, kind='cubic', fill_value='extrapolate')
    tu = np.arange(0, t[-1], 0.25)
    rr_u = f_interp(tu)
    freqs, psd = welch(rr_u, fs=4.0, nperseg=min(256, len(rr_u)))
    lf = float(np.trapz(psd[(freqs >= 0.04) & (freqs < 0.15)],
                        freqs[(freqs >= 0.04) & (freqs < 0.15)]))
    hf = float(np.trapz(psd[(freqs >= 0.15) & (freqs < 0.40)],
                        freqs[(freqs >= 0.15) & (freqs < 0.40)]))
    return lf, hf, (lf / hf if hf > 0 else 0.0)


def eda_decompose(eda, fs=FS_TARGET):
    """Split EDA into tonic and phasic components."""
    if len(eda) < 10:
        return eda, np.zeros_like(eda)
    b, a = butter(1, 0.05 / (0.5 * fs), btype='low')
    tonic = filtfilt(b, a, eda)
    return tonic, eda - tonic


def ppg_band_power(ppg, fs=FS_TARGET):
    """
    Compute theta (4-8 Hz) and alpha (8-13 Hz) band power from the PPG
    frequency spectrum.  At 70 Hz these bands capture 3rd-5th cardiac
    harmonics, which track autonomic state (relaxation / drowsiness).
    """
    freqs, psd = welch(ppg, fs=fs, nperseg=min(512, len(ppg)))
    theta = float(np.trapz(psd[(freqs >= 4) & (freqs < 8)],
                           freqs[(freqs >= 4) & (freqs < 8)]))
    alpha = float(np.trapz(psd[(freqs >= 8) & (freqs <= 13)],
                           freqs[(freqs >= 8) & (freqs <= 13)]))
    return theta, alpha


# ── Feature Extraction ────────────────────────────────────────────────────────

def extract_features_extended(ppg, eda, acc):
    """
    Extract 22 features from one 60-second window:

    Original 17 features (compatible with wesad_xgboost.json):
      [0]  EDA mean
      [1]  EDA std
      [2]  EDA mean gradient
      [3]  EDA skewness
      [4]  EDA kurtosis
      [5]  EDA tonic mean
      [6]  EDA phasic max
      [7]  EDA SCR peak count
      [8]  RR mean (seconds)
      [9]  RR std
      [10] RMSSD (ms equivalent, computed in seconds)
      [11] pNN50
      [12] HRV LF power
      [13] HRV HF power
      [14] LF/HF ratio
      [15] Motion (acc magnitude mean)
      [16] Motion std

    New 5 features (stacking model only):
      [17] PPG theta band power  (4–8 Hz)
      [18] PPG alpha band power  (8–13 Hz)
      [19] Phasic/tonic EDA energy ratio
      [20] HR slope over window  (bpm/min — sign indicates rising vs falling)
      [21] RR interval kurtosis
    """
    acc_m = np.sqrt(acc[:, 0]**2 + acc[:, 1]**2 + acc[:, 2]**2)

    # ── PPG → RR intervals ─────────────────────────────────────────────────
    peaks, _ = find_peaks(ppg, distance=35)   # min 0.5 s between peaks at 70 Hz
    rr = np.diff(peaks) / FS_TARGET           # seconds
    if len(rr) == 0:
        rr = np.array([0.8])

    lf, hf, lf_hf = hrv_bands(rr)
    tonic, phasic  = eda_decompose(eda)
    eda_peaks, _   = find_peaks(phasic, height=np.std(phasic), distance=70)

    rr_diff = np.diff(rr)
    rmssd   = float(np.sqrt(np.mean(rr_diff**2))) if len(rr_diff) > 0 else 0.0
    pnn50   = float((np.sum(np.abs(rr_diff) > 0.05) / len(rr_diff)) * 100) \
              if len(rr_diff) > 0 else 0.0

    # ── Extended features ──────────────────────────────────────────────────
    theta_pow, alpha_pow = ppg_band_power(ppg)

    phasic_energy = float(np.sum(phasic**2))
    tonic_energy  = float(np.sum(tonic**2))
    phasic_tonic_ratio = phasic_energy / (tonic_energy + 1e-10)

    # HR slope: fit a line to instantaneous HR across the window
    if len(peaks) >= 3:
        peak_times   = peaks / FS_TARGET                        # seconds
        instant_hr   = 60.0 / np.diff(peak_times)              # bpm
        time_axis    = (peak_times[:-1] + peak_times[1:]) / 2  # midpoint times
        hr_slope     = float(np.polyfit(time_axis, instant_hr, 1)[0])  # bpm/s
    else:
        hr_slope = 0.0

    rr_kurt = float(sp_kurtosis(rr)) if len(rr) >= 4 else 0.0

    feats = np.array([[
        # Original 17
        np.mean(eda), np.std(eda), np.mean(np.gradient(eda)),
        float(skew(eda)), float(sp_kurtosis(eda)), np.mean(tonic),
        np.max(phasic), float(len(eda_peaks)),
        np.mean(rr), np.std(rr), rmssd, pnn50,
        lf, hf, lf_hf,
        np.mean(acc_m), np.std(acc_m),
        # New 5
        theta_pow, alpha_pow, phasic_tonic_ratio, hr_slope, rr_kurt
    ]])

    return feats


# ── WESAD Data Loading ────────────────────────────────────────────────────────

def load_subject(wesad_path, subj_id):
    """
    Load one WESAD subject, downsample chest signals to 70 Hz, and
    return arrays: ppg, eda, acc (N×3), labels.
    """
    pkl_path = os.path.join(wesad_path, f'S{subj_id}', f'S{subj_id}.pkl')
    print(f"  Loading S{subj_id} from {pkl_path} …")

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    # Chest signals at 700 Hz — ECG used as PPG proxy (matches device convention)
    ecg = data['signal']['chest']['ECG'].flatten()
    eda = data['signal']['chest']['EDA'].flatten()
    acc = data['signal']['chest']['ACC']        # shape (N, 3)
    lbl = data['label'].flatten()               # at 700 Hz

    # Downsample to 70 Hz (anti-aliased)
    min_len = min(len(ecg), len(eda), acc.shape[0], len(lbl))
    ecg = ecg[:min_len]
    eda = eda[:min_len]
    acc = acc[:min_len]
    lbl = lbl[:min_len]

    ecg_d = downsample_signal(ecg)
    eda_d = downsample_signal(eda)
    ax_d  = downsample_signal(acc[:, 0])
    ay_d  = downsample_signal(acc[:, 1])
    az_d  = downsample_signal(acc[:, 2])
    lbl_d = lbl[::DOWNSAMPLE_Q]               # simple decimation for labels

    # Trim to same length after decimation
    min_d = min(len(ecg_d), len(eda_d), len(ax_d), len(ay_d), len(az_d), len(lbl_d))
    ecg_d = ecg_d[:min_d]
    eda_d = eda_d[:min_d]
    acc_d = np.stack([ax_d[:min_d], ay_d[:min_d], az_d[:min_d]], axis=1)
    lbl_d = lbl_d[:min_d]

    return ecg_d, eda_d, acc_d, lbl_d


def extract_subject_features(ecg, eda, acc, labels):
    """
    Slide a 60-second window every 10 seconds over one subject's signals.
    Returns X (n_windows × 22) and y (n_windows,).
    """
    X_list, y_list = [], []

    for start in range(0, len(ecg) - WINDOW, SLIDE):
        w_ecg  = ecg[start:start + WINDOW]
        w_eda  = eda[start:start + WINDOW]
        w_acc  = acc[start:start + WINDOW]
        w_lbl  = labels[start:start + WINDOW]

        # Majority label in window; skip if not in target classes (1-4)
        lbl_count = Counter(w_lbl)
        majority_raw = lbl_count.most_common(1)[0][0]
        if majority_raw not in (1, 2, 3, 4):
            continue

        majority = int(majority_raw) - 1   # map 1→0, 2→1, 3→2, 4→3

        try:
            feats = extract_features_extended(w_ecg, w_eda, w_acc)
            X_list.append(feats[0])
            y_list.append(majority)
        except Exception as e:
            pass   # skip bad windows silently

    if not X_list:
        return np.empty((0, 22)), np.array([])

    return np.array(X_list), np.array(y_list)


# ── Build the Stacking Classifier ─────────────────────────────────────────────

def make_stacking_clf():
    """Return a fresh StackingClassifier with RF + LightGBM + SVM(RBF) base learners."""
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    )
    lgbm = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42,
        verbose=-1
    )
    svm = SVC(
        kernel='rbf',
        C=10.0,
        gamma='scale',
        probability=True,
        class_weight='balanced',
        random_state=42
    )
    meta = LogisticRegression(
        max_iter=2000,
        C=1.0,
        class_weight='balanced',
        random_state=42
    )
    return StackingClassifier(
        estimators=[('rf', rf), ('lgbm', lgbm), ('svm', svm)],
        final_estimator=meta,
        cv=5,
        stack_method='predict_proba',
        n_jobs=-1,
        passthrough=False
    )


# ── LOSO Cross-Validation ─────────────────────────────────────────────────────

def run_loso(subject_X, subject_y, subjects):
    """
    Leave-One-Subject-Out evaluation with per-fold Z-score normalisation.
    Returns (all_true, all_pred) for the full dataset.
    """
    all_true, all_pred = [], []

    for i, test_subj in enumerate(subjects):
        train_subjects = [s for j, s in enumerate(subjects) if j != i]

        X_train = np.vstack([subject_X[s] for s in train_subjects if len(subject_X[s]) > 0])
        y_train = np.concatenate([subject_y[s] for s in train_subjects if len(subject_y[s]) > 0])

        if len(subject_X[test_subj]) == 0:
            print(f"  S{test_subj}: no valid windows, skipping.")
            continue

        X_test  = subject_X[test_subj]
        y_test  = subject_y[test_subj]

        # Per-subject Z-score normalization
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s  = scaler.transform(X_test)

        # Sample weights (balanced)
        sw = compute_sample_weight('balanced', y_train)

        clf = make_stacking_clf()
        clf.fit(X_train_s, y_train, **{
            'rf__sample_weight': sw,
            'lgbm__sample_weight': sw,
            'svm__sample_weight': sw
        })

        preds = clf.predict(X_test_s)
        all_true.extend(y_test)
        all_pred.extend(preds)

        fold_acc = accuracy_score(y_test, preds)
        print(f"  S{test_subj} held-out accuracy: {fold_acc:.3f}  (n={len(y_test)})")

    return all_true, all_pred


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Train Bio-Rhythm Forecaster stacking ensemble')
    parser.add_argument('--wesad_path', required=True,
                        help='Path to WESAD dataset root directory (contains S2/, S3/, … folders)')
    parser.add_argument('--output_dir', default='.',
                        help='Directory to save stacking_model.pkl and wesad_scaler_v2.pkl (default: .)')
    args = parser.parse_args()

    print("=" * 60)
    print("Bio-Rhythm Forecaster — Stacking Ensemble Training")
    print("=" * 60)
    print(f"WESAD path : {args.wesad_path}")
    print(f"Output dir : {args.output_dir}")
    print(f"Subjects   : {SUBJECTS}")
    print(f"Features   : 22 (17 original + 5 extended)")
    print()

    # ── Step 1: Load all subjects ──────────────────────────────────────────
    print("[1/4] Loading WESAD data and extracting features …")
    subject_X = {}
    subject_y = {}

    for subj_id in SUBJECTS:
        try:
            ecg, eda, acc, labels = load_subject(args.wesad_path, subj_id)
            X, y = extract_subject_features(ecg, eda, acc, labels)
            subject_X[subj_id] = X
            subject_y[subj_id] = y
            print(f"    S{subj_id}: {len(y)} windows, "
                  f"class dist: {dict(sorted(Counter(y).items()))}")
        except FileNotFoundError:
            print(f"    S{subj_id}: file not found, skipping.")
            subject_X[subj_id] = np.empty((0, 22))
            subject_y[subj_id] = np.array([])

    valid_subjects = [s for s in SUBJECTS if len(subject_X[s]) > 0]
    print(f"\n    Valid subjects: {valid_subjects}")

    # ── Step 2: LOSO Cross-Validation (evaluation only) ───────────────────
    print("\n[2/4] Running LOSO cross-validation …")
    all_true, all_pred = run_loso(subject_X, subject_y, valid_subjects)

    print("\n── LOSO Evaluation Results ──────────────────────────────────")
    print(classification_report(
        all_true, all_pred,
        target_names=LABEL_NAMES,
        digits=4
    ))
    overall_acc = accuracy_score(all_true, all_pred)
    amu_f1      = f1_score(all_true, all_pred, labels=[2], average='macro')
    print(f"Overall Accuracy  : {overall_acc:.4f}  ({overall_acc*100:.2f}%)")
    print(f"Amusement F1      : {amu_f1:.4f}")
    print("─" * 60)

    # ── Step 3: Train final model on ALL subjects ──────────────────────────
    print("\n[3/4] Training final model on all subjects …")
    X_all = np.vstack([subject_X[s] for s in valid_subjects])
    y_all = np.concatenate([subject_y[s] for s in valid_subjects])

    sw_all = compute_sample_weight('balanced', y_all)

    final_scaler = StandardScaler()
    X_all_scaled = final_scaler.fit_transform(X_all)

    final_clf = make_stacking_clf()
    final_clf.fit(X_all_scaled, y_all, **{
        'rf__sample_weight': sw_all,
        'lgbm__sample_weight': sw_all,
        'svm__sample_weight': sw_all
    })
    print("    Final model training complete.")

    # ── Step 4: Save model and scaler ─────────────────────────────────────
    print("\n[4/4] Saving model and scaler …")
    os.makedirs(args.output_dir, exist_ok=True)

    model_path  = os.path.join(args.output_dir, 'stacking_model.pkl')
    scaler_path = os.path.join(args.output_dir, 'wesad_scaler_v2.pkl')

    joblib.dump(final_clf,    model_path,  compress=3)
    joblib.dump(final_scaler, scaler_path, compress=3)

    print(f"    Saved: {model_path}")
    print(f"    Saved: {scaler_path}")
    print()
    print("=" * 60)
    print("Training complete!  To use the new model, ensure both files")
    print("are in the same directory as app.py and restart Streamlit.")
    print("The app will automatically prefer stacking_model.pkl over")
    print("wesad_xgboost.json when both model files are present.")
    print("=" * 60)


if __name__ == '__main__':
    main()
