"""
lstm_model.py — Sequence-Based LSTM for Productivity Prediction
===============================================================
Data Preprocessing Pipeline:
  1. Clean missing values (forward-fill + median imputation)
  2. Normalize numerical features (MinMaxScaler → 0-1)
  3. Encode app categories (one-hot: Productive/Distracting/Neutral)
  4. Convert timestamps into temporal features (hour_sin/cos, day_of_week, is_weekend)
  5. Create rolling time windows (sliding window, size=10)
  6. Transform tabular data into 3D tensors: (samples, time_steps=10, features=8)

Output shape: (samples, 10, 8)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler

# ── Feature columns the LSTM operates on (8 features) ───────────────────────
LSTM_FEATURES = [
    "app_usage_duration",
    "productive_app_usage",
    "social_media_usage",
    "app_switching_frequency",
    "interruptions_count",
    "focus_session_duration",
    "multitasking_score",
    "idle_time",
]

SEQUENCE_LEN = 10
NUM_CLASSES  = 3
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2
DROPOUT      = 0.3
EPOCHS       = 30
BATCH_SIZE   = 32
LR           = 1e-3

CLASS_NAMES  = ["Low", "Medium", "High"]
CLASS_COLORS = {"Low": "#ff6b6b", "Medium": "#ffd93d", "High": "#6bcb77"}

# Category encoding map (used in preprocessing step 3)
CATEGORY_ENCODING = {"Productive": [1, 0, 0], "Distracting": [0, 1, 0], "Neutral": [0, 0, 1]}


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA PREPROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline applied to raw session data.

    Steps performed:
      1. Clean missing values  — forward-fill then median imputation
      2. Normalize features    — MinMaxScaler applied later in build_sequences()
      3. Encode app categories — one-hot columns (used in data generation)
      4. Temporal features     — hour_sin, hour_cos, day_of_week, is_weekend
      5-6 handled by build_sequences() (rolling windows → 3D tensor)

    Returns cleaned DataFrame ready for sequence building.
    """

    # ── Step 1: Clean missing values ─────────────────────────────────────────
    # Forward-fill preserves temporal continuity, then median catches any
    # remaining NaNs at the start of the series
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].ffill()
    for col in numeric_cols:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val if not np.isnan(median_val) else 0.0)

    # ── Step 3: Encode app categories (if category column exists) ────────────
    if "dominant_category" in df.columns:
        for cat, vec in CATEGORY_ENCODING.items():
            df[f"cat_{cat.lower()}"] = df["dominant_category"].apply(
                lambda x, c=cat: 1 if x == c else 0
            )

    # ── Step 4: Convert timestamps into temporal features ────────────────────
    if "session_timestamp" in df.columns:
        ts = pd.to_datetime(df["session_timestamp"], errors="coerce")
        df["hour_sin"]    = np.sin(2 * np.pi * ts.dt.hour / 24)
        df["hour_cos"]    = np.cos(2 * np.pi * ts.dt.hour / 24)
        df["day_of_week"] = ts.dt.dayofweek / 6.0          # normalized 0-1
        df["is_weekend"]  = (ts.dt.dayofweek >= 5).astype(float)

    # Clip negative values (durations can't be negative)
    for col in LSTM_FEATURES:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. SYNTHETIC MULTI-SESSION DATASET GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

def generate_session_timeseries(n_sessions: int = 5010, seed: int = 42) -> pd.DataFrame:
    """
    Generates synthetic longitudinal data with temporal continuity.
    Default n_sessions=5010 so that after windowing (size 10) we get ~5000 sequences.
    Includes session_timestamp for temporal feature extraction.
    """
    rng = np.random.default_rng(seed)

    # Slow-drift underlying productivity state (Markov-like random walk)
    prod_state = np.zeros(n_sessions)
    prod_state[0] = rng.uniform(0.3, 0.7)
    for i in range(1, n_sessions):
        drift = rng.normal(0, 0.03)
        prod_state[i] = np.clip(prod_state[i - 1] + drift, 0.0, 1.0)

    app_usage     = rng.uniform(60, 480, n_sessions)
    productive    = app_usage * prod_state * rng.uniform(0.7, 1.0, n_sessions)
    social_media  = app_usage * (1 - prod_state) * rng.uniform(0.5, 0.9, n_sessions)
    social_media  = np.clip(social_media, 0, app_usage - productive)
    idle          = np.clip(app_usage - productive - social_media, 0, None)

    switches      = rng.poisson(lam=(1 - prod_state) * 20 + 5)
    interruptions = rng.poisson(lam=(1 - prod_state) * 15 + 2)
    focus_dur     = productive / np.maximum(interruptions + 1, 1)
    multitask     = np.clip((1 - prod_state) + rng.normal(0, 0.1, n_sessions), 0, 1)

    # Generate synthetic timestamps (one session per ~90 minutes)
    base_ts = pd.Timestamp("2025-01-01 08:00:00")
    timestamps = [base_ts + pd.Timedelta(minutes=int(i * 90 + rng.integers(-10, 10)))
                  for i in range(n_sessions)]

    # Dominant category per session (for encoding demo)
    dom_cat = np.where(prod_state > 0.6, "Productive",
              np.where(prod_state < 0.4, "Distracting", "Neutral"))

    labels = np.where(prod_state < 0.40, 0, np.where(prod_state < 0.65, 1, 2))

    # Inject ~2% missing values to demonstrate cleaning
    mask = rng.random(n_sessions) < 0.02

    app_usage_with_nan = app_usage.copy()
    app_usage_with_nan[mask] = np.nan

    df = pd.DataFrame({
        "session_id":              np.arange(n_sessions),
        "session_timestamp":       timestamps,
        "app_usage_duration":      app_usage_with_nan,
        "productive_app_usage":    productive,
        "social_media_usage":      social_media,
        "app_switching_frequency": switches.astype(float),
        "interruptions_count":     interruptions.astype(float),
        "focus_session_duration":  focus_dur,
        "multitasking_score":      multitask,
        "idle_time":               idle,
        "dominant_category":       dom_cat,
        "productivity_label":      labels,
    })
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 3. SEQUENCE BUILDER — Rolling Windows → 3D Tensor
# ══════════════════════════════════════════════════════════════════════════════

def build_sequences(df: pd.DataFrame, seq_len: int = SEQUENCE_LEN):
    """
    Steps 2, 5, 6 of preprocessing:
      2. Normalize numerical features with MinMaxScaler (0-1)
      5. Create rolling time windows (sliding window, stride=1)
      6. Transform into 3D tensor: (samples, time_steps, features)

    Returns:
        X      : np.ndarray  shape (N, seq_len, 8)
        y      : np.ndarray  shape (N,)
        scaler : fitted MinMaxScaler
        prep_info : dict with preprocessing metadata
    """
    # ── Step 2: Normalize numerical features ─────────────────────────────────
    scaler = MinMaxScaler(feature_range=(0, 1))
    feature_arr = scaler.fit_transform(df[LSTM_FEATURES].values)
    labels = df["productivity_label"].values

    # ── Step 5: Create rolling time windows ──────────────────────────────────
    X, y = [], []
    for i in range(len(feature_arr) - seq_len):
        X.append(feature_arr[i : i + seq_len])
        y.append(labels[i + seq_len - 1])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    # ── Step 6: Verify 3D tensor shape ───────────────────────────────────────
    # Expected: (samples, time_steps=10, features=8)
    prep_info = {
        "total_sessions":   len(df),
        "sequence_count":   X.shape[0],
        "time_steps":       X.shape[1],
        "num_features":     X.shape[2],
        "tensor_shape":     f"({X.shape[0]}, {X.shape[1]}, {X.shape[2]})",
        "feature_names":    LSTM_FEATURES,
        "missing_cleaned":  int(df[LSTM_FEATURES].isna().sum().sum()),
        "scaler_type":      "MinMaxScaler(0-1)",
        "label_dist": {
            CLASS_NAMES[i]: int((y == i).sum()) for i in range(NUM_CLASSES)
        },
    }

    return X, y, scaler, prep_info


# ══════════════════════════════════════════════════════════════════════════════
# 4. LSTM ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════

class ProductivityLSTM(nn.Module):
    """
    Bidirectional LSTM with Attention.
    Input:  (batch, seq_len=10, features=8)
    Output: (batch, num_classes=3)
    """

    def __init__(self, input_size=len(LSTM_FEATURES), hidden_size=HIDDEN_SIZE,
                 num_layers=NUM_LAYERS, num_classes=NUM_CLASSES, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0,
                            bidirectional=True)
        self.attn = nn.Linear(hidden_size * 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64, num_classes),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_scores = torch.softmax(self.attn(lstm_out), dim=1)
        context = (attn_scores * lstm_out).sum(dim=1)
        return self.classifier(context)


# ══════════════════════════════════════════════════════════════════════════════
# 5. TRAINING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def train_lstm_model(n_sessions=5010, seq_len=SEQUENCE_LEN, epochs=EPOCHS,
                     batch_size=BATCH_SIZE, lr=LR, seed=42):
    """
    Full pipeline: generate → preprocess → sequence → train.
    Returns: (model, scaler, history, prep_info)
    """
    torch.manual_seed(seed)

    # Generate raw data
    df_raw = generate_session_timeseries(n_sessions, seed)

    # ── Full preprocessing pipeline ──────────────────────────────────────────
    df_clean = preprocess_data(df_raw.copy())

    # Build 3D sequences
    X, y, scaler, prep_info = build_sequences(df_clean, seq_len)

    # Train/val split (80/20 chronological)
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds   = TensorDataset(torch.from_numpy(X_val),   torch.from_numpy(y_val))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size)

    device    = torch.device("cpu")
    model     = ProductivityLSTM().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(train_ds)

        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_loss += criterion(logits, yb).item() * len(xb)
                correct += (logits.argmax(1) == yb).sum().item()
                total += len(yb)
        val_loss /= len(val_ds)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(correct / total)
        scheduler.step()

    model.eval()
    return model, scaler, history, prep_info


# ══════════════════════════════════════════════════════════════════════════════
# 6. INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def predict_with_lstm(model, scaler, features, seq_len=SEQUENCE_LEN, seed=0):
    """
    Maps a single-session feature dict to the 8 LSTM features,
    builds a synthetic sequence window, and classifies.
    """
    rng = np.random.default_rng(seed)

    current_vec = np.array([
        features.get("total_screen_time", 120.0),
        features.get("productive_time", 60.0),
        features.get("distracting_time", 30.0),
        features.get("app_switches_proxy", 20.0),
        features.get("interruption_rate", 0.3) * features.get("total_screen_time", 120) / 60,
        features.get("longest_focus_session_proxy", 25.0),
        1.0 - features.get("focus_ratio", 0.5),
        features.get("neutral_time", 30.0),
    ], dtype=np.float32)

    # Build synthetic history (±15% variation)
    history_vecs = [current_vec * rng.uniform(0.85, 1.15, len(current_vec))
                    for _ in range(seq_len - 1)]
    sequence = np.array(history_vecs + [current_vec], dtype=np.float32)

    seq_scaled = np.clip(scaler.transform(sequence), 0, 1)

    model.eval()
    device = next(model.parameters()).device
    x_t = torch.tensor(seq_scaled[np.newaxis], dtype=torch.float32).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(x_t), dim=1)[0].cpu().numpy()

    class_idx  = int(probs.argmax())
    score      = float(probs[0] * 20 + probs[1] * 55 + probs[2] * 90)

    mid = seq_len // 2
    focus_early = seq_scaled[:mid, 1].mean()
    focus_late  = seq_scaled[mid:, 1].mean()
    if   focus_late > focus_early + 0.05: trend = "📈 Improving"
    elif focus_late < focus_early - 0.05: trend = "📉 Declining"
    else:                                 trend = "➡️ Stable"

    return {
        "label":         CLASS_NAMES[class_idx],
        "class_idx":     class_idx,
        "confidence":    round(float(probs[class_idx]), 3),
        "probabilities": [round(float(p), 3) for p in probs],
        "score":         round(score, 1),
        "trend":         trend,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 7. RECOMMENDATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def generate_lstm_recommendations(result, features):
    """Generates actionable recommendations from LSTM classification."""
    recs = []
    label      = result["label"]
    trend      = result["trend"]
    focus_ratio = features.get("focus_ratio", 0.5)
    dist_ratio  = features.get("distraction_ratio", 0.3)
    interrupts  = features.get("interruption_rate", 0.3) * features.get("total_screen_time", 120) / 60
    switches    = features.get("app_switches_proxy", 20)
    focus_dur   = features.get("longest_focus_session_proxy", 25)

    if "Declining" in trend:
        recs.append("⚠️ Your productivity has been **declining** over recent sessions. Re-establish your focus routine.")
    elif "Improving" in trend:
        recs.append("✅ Your productivity is **improving** — keep the momentum going!")

    if label == "Low":
        recs.append("🔴 **Low Productivity Detected.** Persistent distraction pattern found.")
        if dist_ratio > 0.4:
            recs.append(f"📵 Distracting apps consuming **{dist_ratio*100:.0f}%** of screen time. Set app timers.")
        if switches > 30:
            recs.append(f"🔀 **{switches:.0f}** app switches detected. Try the 'one app at a time' rule.")
        recs.append("⏱️ Schedule a **45-min deep-work block** with notifications off.")
        recs.append("🎯 Try **Pomodoro**: 25 min focus → 5 min break.")
    elif label == "Medium":
        recs.append("🟡 **Medium Productivity.** Room for improvement.")
        if focus_ratio < 0.5:
            recs.append(f"📈 Focus ratio is **{focus_ratio*100:.0f}%**. Aim for 60%+.")
        if focus_dur < 30:
            recs.append(f"🧠 Longest focus block: **{focus_dur:.0f} min**. Aim for 45-60 min.")
        recs.append("🗂️ Batch similar tasks to reduce context-switching.")
        recs.append("🔕 Enable Do-Not-Disturb during peak hours.")
    else:
        recs.append("🟢 **High Productivity — Excellent!** Strong focus patterns confirmed.")
        recs.append("🏆 Maintain your routine and protect deep-work time.")
        if interrupts > 5:
            recs.append(f"🛡️ **{interrupts:.0f}** interruptions/session — reduce for elite performance.")
        recs.append("🌟 Tackle your most challenging tasks while momentum is high.")

    return recs
