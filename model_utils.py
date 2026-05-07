"""
model_utils.py — ML Model Training & Prediction Utilities
==========================================================
Trains and exposes:
  1. Random Forest  (sklearn)
  2. XGBoost        (xgboost)
  3. SVM / SVR      (sklearn)
  4. LSTM           (PyTorch — sequence-based, see lstm_model.py)

The LSTM operates on temporal sequences; the other three models receive
the single-session feature vector extracted by data_parser.py.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import shap
import torch
import torch.nn as nn
import torch.optim as optim

# ── Import the dedicated LSTM module ────────────────────────────────────────
from lstm_model import train_lstm_model, predict_with_lstm, generate_lstm_recommendations

# ── ML feature columns (shared by RF / XGB / SVM) ───────────────────────────
ML_FEATURE_COLS = [
    'total_screen_time',
    'productive_time',
    'distracting_time',
    'neutral_time',
    'app_switches_proxy',
    'focus_ratio',
    'distraction_ratio',
    'productive_app_count',
    'distracting_app_count',
    'longest_focus_session_proxy',
    'interruption_rate',
]


# ══════════════════════════════════════════════════════════════════════════════
# Synthetic Training Data Generator (for RF / XGB / SVM)
# ══════════════════════════════════════════════════════════════════════════════
def generate_synthetic_data(n_samples: int = 1000):
    np.random.seed(42)

    total_screen_time = np.random.uniform(60, 600, n_samples)
    focus_ratio       = np.random.beta(2, 5, n_samples)          # skewed lower
    distraction_ratio = np.random.uniform(0, 1 - focus_ratio)
    neutral_ratio     = 1 - focus_ratio - distraction_ratio

    productive_time   = total_screen_time * focus_ratio
    distracting_time  = total_screen_time * distraction_ratio
    neutral_time      = total_screen_time * neutral_ratio

    app_switches_proxy       = np.random.poisson(lam=distracting_time / 10 + 5)
    productive_app_count     = np.random.poisson(lam=3, size=n_samples) + 1
    distracting_app_count    = np.random.poisson(lam=5, size=n_samples) + 1
    longest_focus_session_proxy = np.where(
        productive_app_count > 0, productive_time / productive_app_count, 0
    )
    interruption_rate = np.where(
        total_screen_time > 0, app_switches_proxy / total_screen_time, 0
    )

    X = pd.DataFrame({
        'total_screen_time':          total_screen_time,
        'productive_time':            productive_time,
        'distracting_time':           distracting_time,
        'neutral_time':               neutral_time,
        'app_switches_proxy':         app_switches_proxy,
        'focus_ratio':                focus_ratio,
        'distraction_ratio':          distraction_ratio,
        'productive_app_count':       productive_app_count,
        'distracting_app_count':      distracting_app_count,
        'longest_focus_session_proxy': longest_focus_session_proxy,
        'interruption_rate':          interruption_rate,
    })

    # Productivity score 0-100
    score = (
        (focus_ratio * 100)
        - (distraction_ratio * 50)
        - (app_switches_proxy * 0.5)
        + (longest_focus_session_proxy * 0.2)
        + np.random.normal(0, 5, n_samples)
    )
    score = np.clip(score + 30, 0, 100)
    return X, score


# ══════════════════════════════════════════════════════════════════════════════
# Model Training Entry Point
# ══════════════════════════════════════════════════════════════════════════════
def train_models():
    """
    Trains all four models and returns a unified models bundle.
    The LSTM is trained separately via lstm_model.train_lstm_model().
    """
    X, y = generate_synthetic_data()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

    # ── 1. Random Forest ─────────────────────────────────────────────────────
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X, y)

    # ── 2. XGBoost ───────────────────────────────────────────────────────────
    xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    xgb.fit(X, y)

    # ── 3. SVM ───────────────────────────────────────────────────────────────
    svm = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
    svm.fit(X_scaled_df, y)

    # ── 4. LSTM (sequence-based, separate training pipeline) ─────────────────
    # Reduced epochs and sessions for significantly faster loading time
    lstm_model, lstm_scaler, lstm_history, lstm_prep_info = train_lstm_model(
        n_sessions=1010,
        seq_len=10,
        epochs=5,
        batch_size=32,
        lr=1e-3,
    )

    return rf, xgb, svm, lstm_model, scaler, X, lstm_scaler, lstm_history, lstm_prep_info


# ══════════════════════════════════════════════════════════════════════════════
# Prediction Entry Point
# ══════════════════════════════════════════════════════════════════════════════
def predict_productivity(models, features: dict):
    """
    Runs all four models on the given feature dict.

    Parameters
    ----------
    models   : tuple returned by train_models()
    features : dict from data_parser.process_stayfree_excel()

    Returns
    -------
    predictions : dict  — numeric score per model (0-100)
    lstm_result : dict  — full LSTM classification output
    shap_values : array — SHAP values for XGBoost
    df_features : DataFrame
    explainer   : shap.TreeExplainer
    """
    rf, xgb, svm, lstm_model, scaler, X_train, lstm_scaler, lstm_history, lstm_prep_info = models

    # Build single-row DataFrame aligned to training columns
    df_features = pd.DataFrame([features])
    df_features = df_features.reindex(columns=X_train.columns, fill_value=0.0)

    # ── ML models ────────────────────────────────────────────────────────────
    rf_pred  = float(rf.predict(df_features)[0])
    xgb_pred = float(xgb.predict(df_features)[0])

    df_scaled = scaler.transform(df_features)
    svm_pred  = float(svm.predict(df_scaled)[0])

    # ── LSTM (sequence-based classification → score) ─────────────────────────
    lstm_result = predict_with_lstm(lstm_model, lstm_scaler, features)
    lstm_score  = lstm_result["score"]   # weighted 0-100

    # ── Ensemble ─────────────────────────────────────────────────────────────
    ensemble = (rf_pred + xgb_pred + svm_pred + lstm_score) / 4

    predictions = {
        'Random Forest': round(rf_pred,  1),
        'XGBoost':       round(xgb_pred, 1),
        'SVM':           round(svm_pred, 1),
        'LSTM':          round(lstm_score, 1),
        'Ensemble (Avg)': round(ensemble, 1),
    }

    # ── SHAP for XGBoost ─────────────────────────────────────────────────────
    explainer   = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(df_features)

    return predictions, lstm_result, shap_values, df_features, explainer
